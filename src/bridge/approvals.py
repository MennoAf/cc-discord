"""ApprovalRouter — bridges PreToolUse hook calls to Discord reaction round-trips.

Holds an in-memory dict[request_id -> Future]. The HTTP handler in server.py registers
a Future, posts the approval prompt in Discord, and awaits the Future with a 600s timeout.
The bot's reaction handler resolves Futures by request_id (looked up via the message_id
the bot just posted).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Any

import aiosqlite

from bridge import state
from bridge import weft
from bridge.bot import Bot

logger = logging.getLogger(__name__)


DEFAULT_APPROVAL_TIMEOUT = 600.0  # seconds

TUI_DEFAULT_TIMEOUT = 600.0

# How long a first-promotion-gate prompt waits for the human's one-time OK before
# it lapses (no promotion; can re-prompt later). Off the approval path, so this
# never blocks a tool call.
PROMOTION_GATE_TIMEOUT = 600.0

# After a declined/lapsed first-promotion gate, suppress re-prompting the same
# action for this long so a stream of approvals doesn't spam the gate prompt.
PROMOTION_GATE_COOLDOWN = 3600.0

# Emoji the human reacts with to revoke an auto-allow after the fact (post-hoc
# veto). The auto-allow notice is seeded with it for one-tap revoke.
_VETO_EMOJI = "🛑"
_GOSLING_VETO_COMMAND_ENV = "GOSLING_VETO_COMMAND"
_GOSLING_VETO_TIMEOUT_ENV = "GOSLING_VETO_TIMEOUT_S"
_DEFAULT_GOSLING_VETO_COMMAND = "gosling-veto"
_DEFAULT_GOSLING_VETO_TIMEOUT_S = 5.0


def _env_autonomy_ttl_days() -> float:
    """Read BRIDGE_WEFT_AUTONOMY_TTL_DAYS (days an auto-allow promotion lives
    before it must be re-earned). Defaults to weft.DEFAULT_AUTONOMY_TTL_DAYS (7);
    <=0 disables expiry. Unparseable values fall back to the default."""
    raw = os.environ.get("BRIDGE_WEFT_AUTONOMY_TTL_DAYS", "")
    if not raw:
        return weft.DEFAULT_AUTONOMY_TTL_DAYS
    try:
        return float(raw)
    except ValueError:
        logger.warning(
            "BRIDGE_WEFT_AUTONOMY_TTL_DAYS=%r is not a number — using default %s",
            raw, weft.DEFAULT_AUTONOMY_TTL_DAYS,
        )
        return weft.DEFAULT_AUTONOMY_TTL_DAYS


_NUMERIC_REACTIONS = {
    "1️⃣": 0,
    "2️⃣": 1,
    "3️⃣": 2,
    "4️⃣": 3,
}

_PLAN_REACTIONS = {
    "✅": "1",
    "❌": "2",
}

# Reaction emoji -> decision
_REACTION_DECISIONS = {
    "✅": ("allow", "approved via reaction"),
    "❌": ("deny", "denied via reaction"),
}

# Native Polytoken plan emoji -> canonical handoff decision. The same exact
# strings are rendered in the Discord prompt and accepted by both reaction and
# typed-reply paths.
_PLAN_DECISIONS_BY_EMOJI = {
    "1️⃣": "implement_new_context",
    "2️⃣": "implement_current_context",
    "3️⃣": "cancel",
}


@dataclass
class _PendingApproval:
    request_id: str
    task_id: str
    tool_name: str
    tool_input: dict[str, Any]
    thread_id: int
    created_at: int
    future: asyncio.Future  # resolves to (decision: str, reason: str)
    message_id: int | None = None  # Discord message id; set after we post the prompt
    resolved_via_reply: bool = False  # True when a text reply (Discuss) resolved it, not a bare reaction


@dataclass
class _PendingPromotionGate:
    """A pending first-promotion-gate prompt: the one-time human OK before an
    action's first earned->always crossing. Resolves to True (grant) / False
    (decline)."""
    action_category: str
    thread_id: int
    future: asyncio.Future  # resolves to bool (granted)
    message_id: int | None = None
    reason: str | None = None


@dataclass
class _AutoAllowNotice:
    """Tracks an auto-allow notice message so the human can react to revoke the
    trust that produced it (post-hoc veto)."""
    category: str
    description: str
    tool_name: str
    tool_input: dict[str, Any]
    thread_id: int
    # Identity of the auto-allow this notice is for, so a veto can be written to
    # approval_log (audit trail + the regret-rate tripwire) tied back to it.
    request_id: str
    task_id: str
    auto_allow_judgment_id: int | None = None


@dataclass
class _PendingTuiAnswer:
    request_id: str
    task_id: str
    thread_id: int
    pane_id: str
    kind: str  # "ask_question" | "multi_select" | "exit_plan" | "free_text"
    options: list[str]  # [] for free_text/exit_plan; option labels for ask_question/multi_select
    # Future resolves to (answer, source). `answer` is `str` for ask_question /
    # exit_plan / free_text, and `list[int]` (0-based selected indices) for
    # multi_select. `source` is one of "reaction" | "reply" | "cancelled" |
    # "timeout" | "post_failed".
    future: asyncio.Future
    message_id: int | None = None
    created_at: float = field(default_factory=time.time)


@dataclass
class _PendingPlanHandoff:
    """Native Polytoken plan interaction; never enters the TUI registries."""

    interrogative_id: str
    task_id: str
    thread_id: int
    title: str
    display_path: str
    target_facet: str
    plan_text: str
    action_labels: dict[str, str]
    future: asyncio.Future
    message_id: int | None = None
    created_at: float = field(default_factory=time.time)


def _gosling_veto_timeout() -> float:
    """Return the bounded timeout for the optional Gosling veto subprocess."""
    raw = os.environ.get(_GOSLING_VETO_TIMEOUT_ENV, "")
    if not raw:
        return _DEFAULT_GOSLING_VETO_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not a number — using default %.1fs",
            _GOSLING_VETO_TIMEOUT_ENV,
            raw,
            _DEFAULT_GOSLING_VETO_TIMEOUT_S,
        )
        return _DEFAULT_GOSLING_VETO_TIMEOUT_S
    if value <= 0:
        logger.warning(
            "%s=%r must be positive — using default %.1fs",
            _GOSLING_VETO_TIMEOUT_ENV,
            raw,
            _DEFAULT_GOSLING_VETO_TIMEOUT_S,
        )
        return _DEFAULT_GOSLING_VETO_TIMEOUT_S
    return value


async def _invoke_gosling_veto(notice: _AutoAllowNotice) -> bool:
    """Invoke Gosling's exact-correlation veto seam for an auto-allow notice.

    The bridge keeps its existing local demotion path for compatibility while
    Gosling becomes the canonical recorder of correlated veto regret. A missing
    command, malformed command setting, timeout, or non-zero exit is observable
    in the bridge logs and never escapes into the approval loop.
    """
    raw_command = os.environ.get(
        _GOSLING_VETO_COMMAND_ENV,
        _DEFAULT_GOSLING_VETO_COMMAND,
    ).strip()
    try:
        argv = shlex.split(raw_command)
    except ValueError:
        logger.exception("invalid %s=%r", _GOSLING_VETO_COMMAND_ENV, raw_command)
        return False
    if not argv:
        logger.error("%s is empty; Gosling veto was not invoked", _GOSLING_VETO_COMMAND_ENV)
        return False

    payload: dict[str, Any] = {
        "tool_name": notice.tool_name,
        "tool_input": notice.tool_input,
    }
    if notice.auto_allow_judgment_id is not None:
        payload["auto_allow_judgment_id"] = notice.auto_allow_judgment_id
    encoded = json.dumps(payload, default=str).encode()
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(encoded),
                timeout=_gosling_veto_timeout(),
            )
        except asyncio.TimeoutError:
            proc.kill()
            try:
                await proc.wait()
            except ProcessLookupError:
                pass
            logger.error("Gosling veto timed out after %.1fs", _gosling_veto_timeout())
            return False
    except OSError:
        logger.exception("failed to start Gosling veto command %r", argv)
        return False

    if proc.returncode != 0:
        logger.error(
            "Gosling veto exited %s: %s",
            proc.returncode,
            stderr.decode("utf-8", errors="replace").strip()[:500],
        )
        return False
    logger.info(
        "Gosling veto invoked for %s (output=%s)",
        notice.category,
        stdout.decode("utf-8", errors="replace").strip()[:200],
    )
    return True


class ApprovalRouter:
    def __init__(
        self,
        bot: Bot | None,
        conn: aiosqlite.Connection,
        *,
        timeout: float = DEFAULT_APPROVAL_TIMEOUT,
        tui_timeout: float = TUI_DEFAULT_TIMEOUT,
        weft_client: "weft.WeftCalibrationClient | None" = None,
        autonomy_enabled: bool | None = None,
        autonomy_ttl_days: float | None = None,
        promotion_gate_timeout: float = PROMOTION_GATE_TIMEOUT,
    ) -> None:
        # `bot` may be None at construction time (server.serve constructs the
        # router before the Bot exists, then calls `bind_bot` once it does)
        # — this avoids a chicken-and-egg between Bot's reaction callback and
        # the router that callback dispatches to.
        self._bot = bot
        self._conn = conn
        self._timeout = timeout
        self._tui_timeout = tui_timeout
        # Best-effort tee of approval decisions into Weft's calibration dial.
        # None → tee disabled (Weft unconfigured); the approval path is unaffected.
        self._weft = weft_client
        # The v0 auto-allow loop-closer: when enabled, high-tier tools skip the
        # Discord round-trip (auto-allow) and never-tier tools auto-deny. OFF by
        # default — this changes the safety posture (an agent runs tools without a
        # human ✅), so the spike opts in explicitly via BRIDGE_WEFT_AUTONOMY=1.
        if autonomy_enabled is None:
            autonomy_enabled = os.environ.get("BRIDGE_WEFT_AUTONOMY", "") == "1"
        self._autonomy_enabled = autonomy_enabled
        # Days an auto-allow promotion lives before it must be re-earned (bridge-
        # enforced; Weft has no TTL). <=0 disables expiry.
        if autonomy_ttl_days is None:
            autonomy_ttl_days = _env_autonomy_ttl_days()
        self._autonomy_ttl_days = autonomy_ttl_days
        self._promotion_gate_timeout = promotion_gate_timeout
        self._by_request_id: dict[str, _PendingApproval] = {}
        self._by_message_id: dict[int, _PendingApproval] = {}
        # First-promotion gate prompts awaiting a ✅/❌, keyed by their message id.
        self._promo_gate_by_message_id: dict[int, _PendingPromotionGate] = {}
        # Per-category suppression window after a declined/lapsed gate (epoch secs).
        self._promo_gate_cooldown: dict[str, float] = {}
        # Auto-allow notice messages eligible for a post-hoc veto, keyed by msg id.
        self._auto_notice_by_message_id: dict[int, _AutoAllowNotice] = {}
        # Strong refs to fire-and-forget tee/apply tasks so they aren't GC'd
        # mid-flight (a gate prompt can keep one alive for minutes).
        self._bg_tasks: set[asyncio.Task] = set()
        self._tui_pending: dict[str, _PendingTuiAnswer] = {}
        self._tui_by_message_id: dict[int, _PendingTuiAnswer] = {}
        self._tui_by_thread_id: dict[int, list[_PendingTuiAnswer]] = {}
        # Native Polytoken plan handoffs use a separate registry and typed result.
        self._plan_pending: dict[tuple[str, str], _PendingPlanHandoff] = {}
        self._plan_by_message_id: dict[int, _PendingPlanHandoff] = {}
        self._plan_by_thread_id: dict[int, list[_PendingPlanHandoff]] = {}
        self._recently_cancelled_plan_tasks: dict[str, float] = {}
        self._recently_cancelled_threads: dict[int, float] = {}  # thread_id -> cancel_timestamp
        self._lock = asyncio.Lock()

    def bind_bot(self, bot: Bot) -> None:
        """Attach the Bot instance after construction. Called once by
        `server.serve` after the Bot is created."""
        self._bot = bot

    async def request_permission(
        self,
        *,
        request_id: str,
        task_id: str,
        thread_id: int,
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> tuple[str, str]:
        """Post the approval prompt to Discord, wait for resolution.

        Returns (decision, reason). Always returns — never raises (timeout → ('deny', '...')).
        """
        # Loop-closer: if Weft autonomy gating is on, a tool the dial has come to
        # trust (tier=always) skips the phone entirely, and a never-tier tool is
        # auto-denied. Everything ambiguous still asks the human. Returns early
        # without teeing — auto-decisions are the payoff, not training signal.
        auto = await self._autonomy_precheck(tool_name, tool_input)
        if auto is not None:
            return await self._finalize_auto_decision(
                auto, tool_name=tool_name, tool_input=tool_input,
                request_id=request_id, task_id=task_id, thread_id=thread_id,
            )

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        created_at = int(time.time())
        pending = _PendingApproval(
            request_id=request_id,
            task_id=task_id,
            tool_name=tool_name,
            tool_input=tool_input,
            thread_id=thread_id,
            created_at=created_at,
            future=fut,
        )
        async with self._lock:
            self._by_request_id[request_id] = pending

        body = self._format_prompt(tool_name, tool_input)
        try:
            message_ids = await self._bot.post(body, thread_id=thread_id)
            if not message_ids:
                # Empty response - fail closed
                await self._cleanup(request_id)
                return ("deny", "could not post approval prompt to Discord")
            primary_msg_id = message_ids[0]
            pending.message_id = primary_msg_id
            async with self._lock:
                self._by_message_id[primary_msg_id] = pending
            # Add reactions to the FIRST chunk only (the one users react on).
            try:
                await self._bot.add_reactions(primary_msg_id, thread_id, ["✅", "❌"])
            except Exception:
                logger.exception("failed to add approval reactions")
                await self._cleanup(request_id)
                return ("deny", "failed to add approval reactions (check bot permissions)")
        except Exception:
            logger.exception("failed to post approval prompt")
            await self._cleanup(request_id)
            return ("deny", "failed to post approval prompt")

        timed_out = False
        try:
            decision, reason = await asyncio.wait_for(fut, timeout=self._timeout)
        except asyncio.TimeoutError:
            timed_out = True
            decision, reason = ("deny", "approval timed out")
            try:
                await self._bot.post("🛡 ❌ Denied (timeout)", thread_id=thread_id)
            except Exception:
                logger.exception("failed to post timeout notice")
        finally:
            await self._cleanup(request_id)

        # Persist to approval_log
        try:
            await state.log_approval(
                self._conn,
                request_id=request_id,
                task_id=task_id,
                tool_name=tool_name,
                tool_input_json=json.dumps(tool_input, default=str),
                decision=decision,
                decision_reason=reason,
            )
        except Exception:
            logger.exception("failed to log approval decision")

        # Tee the judgment into Weft's calibration dial (best-effort, fire-and-forget).
        # A timeout also resolves to decision='deny' but is the user's ABSENCE, not a
        # judgment — teeing it would train the dial to distrust a tool the user never
        # actually rejected. So timeouts are skipped explicitly (not via the deny path).
        # A deny resolved via a text REPLY is the 'Discuss' affordance → 'modified'.
        self._tee_to_weft(
            tool_name, tool_input, decision, request_id, task_id,
            thread_id=thread_id,
            timed_out=timed_out, discussed=pending.resolved_via_reply, reason=reason,
        )

        return (decision, reason)

    async def _autonomy_precheck(
        self, tool_name: str, tool_input: dict[str, Any]
    ) -> tuple[str, str] | None:
        """Consult Weft's autonomy tier for a tool. Returns a short-circuit
        (decision, reason) for trusted/forbidden tools, or None to ask the human.

        Bash is gated on its DERIVED sub-class (`Bash:read`/`write`/`net`/...),
        the same key the tee trains on — so trust is per-command-class, never on
        "Bash" wholesale. Crucially, a `never`/blocked policy on the parent `Bash`
        still blocks every sub-class: sub-classing must not open a hole around a
        blanket Bash block.

        Fail-SAFE, never fail-OPEN: if gating is off, Weft is unreachable, or the
        tier is anything other than an explicit always/never, we return None so the
        normal Discord approval round-trip runs. We only auto-allow on an explicit
        permitted always-tier, and only auto-deny on an explicit never/blocked.
        """
        if not self._autonomy_enabled or self._weft is None:
            return None
        category = weft.derive_category(tool_name, tool_input)
        # If sub-classed (category != tool_name, i.e. a Bash:* key), a never/blocked
        # policy on the PARENT tool must still hard-deny — check it first.
        if category != tool_name:
            parent = await self._weft.autonomy_check(tool_name)
            if parent is not None and (parent.get("blocked") or parent.get("tier") == "never"):
                return ("deny", f"auto-denied: Weft autonomy policy = never ({tool_name})")
        info = await self._weft.autonomy_check(category)
        if info is None:
            return None  # couldn't decide → ask the human
        tier = info.get("tier")
        if info.get("blocked") or tier == "never":
            return ("deny", f"auto-denied: Weft autonomy policy = never ({category})")
        if tier == "always" and info.get("permitted") and not info.get("requires_approval", True):
            # TTL: an always-tier promotion older than the configured lifetime (or
            # one the bridge has no record of granting) is stale. Pull it back to
            # 'earned' and ask the human, so trust must be re-earned. Weft has no
            # native TTL — this is the bridge's job.
            promoted_at = await state.get_promoted_at(self._conn, category)
            if weft.is_promotion_expired(promoted_at, int(time.time()), self._autonomy_ttl_days):
                await self._weft.force_demote(
                    category, reason=f"TTL expired (>{self._autonomy_ttl_days:g}d) — re-earn"
                )
                await state.clear_promotion(self._conn, category)
                logger.info("Weft autonomy: %s promotion expired (TTL) → ask", category)
                return None  # ask the human; trust must be re-earned
            return ("allow", f"auto-approved: Weft autonomy tier = always ({category})")
        return None  # 'earned' / ambiguous → ask the human

    async def _finalize_auto_decision(
        self,
        auto: tuple[str, str],
        *,
        tool_name: str,
        tool_input: dict[str, Any],
        request_id: str,
        task_id: str,
        thread_id: int,
    ) -> tuple[str, str]:
        """Persist an auto-decision for audit and notify Discord (non-blocking).

        The decision is logged to approval_log so the spike can compute the
        manual-fraction tripwire (manual decisions / total — auto ones carry an
        'auto-…' reason). It is deliberately NOT teed to Weft calibration: an
        auto-decision is the dial's output, not a fresh human judgment.
        """
        decision, reason = auto
        try:
            await state.log_approval(
                self._conn,
                request_id=request_id,
                task_id=task_id,
                tool_name=tool_name,
                tool_input_json=json.dumps(tool_input, default=str),
                decision=decision,
                decision_reason=reason,
            )
        except Exception:
            logger.exception("failed to log auto-decision")
        # Transparency: show the user the loop closing, without blocking on it.
        # An auto-ALLOW notice is also the post-hoc veto surface: the human can
        # react 🛑 to revoke the trust that produced it (see _maybe_handle_veto).
        if self._bot is not None:
            icon = "✅" if decision == "allow" else "🛑"
            body = f"{icon} auto-{decision} `{tool_name}` — {reason}"
            if decision == "allow":
                body += f"\n(react {_VETO_EMOJI} to revoke — pulls `{tool_name}` back to ask)"
            try:
                message_ids = await self._bot.post(body, thread_id=thread_id)
            except Exception:
                logger.exception("failed to post auto-decision notice")
                message_ids = []
            if decision == "allow" and message_ids:
                notice_msg_id = message_ids[0]
                category = weft.derive_category(tool_name, tool_input)
                async with self._lock:
                    self._register_auto_notice(
                        notice_msg_id,
                        _AutoAllowNotice(
                            category=category,
                            description=weft.summarize_tool_input(tool_name, tool_input),
                            tool_name=tool_name,
                            tool_input=dict(tool_input),
                            thread_id=thread_id,
                            request_id=request_id,
                            task_id=task_id,
                        ),
                    )
                try:
                    await self._bot.add_reactions(notice_msg_id, thread_id, [_VETO_EMOJI])
                except Exception:
                    logger.exception("failed to seed veto reaction")
        return (decision, reason)

    def _register_auto_notice(self, message_id: int, notice: _AutoAllowNotice) -> None:
        """Track an auto-allow notice for veto, bounding the registry so it can't
        grow without limit (drops the oldest entry past the cap). Caller holds the
        lock."""
        self._auto_notice_by_message_id[message_id] = notice
        _CAP = 256
        while len(self._auto_notice_by_message_id) > _CAP:
            oldest = next(iter(self._auto_notice_by_message_id))
            self._auto_notice_by_message_id.pop(oldest, None)

    def _tee_to_weft(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        decision: str,
        request_id: str,
        task_id: str,
        *,
        thread_id: int,
        timed_out: bool = False,
        discussed: bool = False,
        reason: str = "",
    ) -> None:
        """Fire-and-forget a calibration event to Weft. Never blocks or raises."""
        if self._weft is None or timed_out:
            return
        outcome = weft.outcome_for(decision, discussed=discussed)
        if outcome is None:
            return
        description = weft.summarize_tool_input(tool_name, tool_input)
        context = {"request_id": request_id, "task_id": task_id, "source": "discord-bridge"}
        # A 'modified' outcome carries the user's course-correction — keep it on the
        # record so the dial (and later review) can see WHAT the user steered toward.
        if outcome == "modified" and reason:
            context["user_feedback"] = reason
        # create_task keeps the HTTP round-trip off the approval path. We don't
        # await it; the reference is intentionally dropped (best-effort tee).
        # Bash is sub-classed (read/write/net/vcs/other) so the dial trains per
        # command-class, not on "Bash" as a whole. This is the SAME key the
        # precheck gates on — train and gate must agree or the loop never closes.
        action_category = weft.derive_category(tool_name, tool_input)
        task = asyncio.create_task(
            self._tee_and_apply(
                action_category=action_category,
                description=description,
                outcome=outcome,
                context=context,
                thread_id=thread_id,
            )
        )
        # Keep a strong ref until done — the first-promotion gate can keep this
        # task alive for minutes, and a dropped reference risks mid-flight GC.
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _tee_and_apply(
        self,
        *,
        action_category: str,
        description: str,
        outcome: str,
        context: dict[str, Any],
        thread_id: int,
    ) -> None:
        """Record one calibration event, then — only when the loop-closer is
        enabled — apply any promote/demote recommendation so the persisted tier
        actually moves.

        weft_calibrate only *recommends* a tier change; nothing in Weft applies
        it. This is the step that closes the loop. Gated behind the same
        BRIDGE_WEFT_AUTONOMY flag as the auto-allow precheck: with it OFF the tee
        is pure data collection (no autonomy-state mutation); only with it ON do
        approvals actually promote tools toward auto-allow. Best-effort end to
        end — the whole method runs off the approval path and never raises.
        """
        if self._weft is None:
            return
        payload = await self._weft.calibrate(
            action_category=action_category,
            action_description=description,
            outcome=outcome,
            context=context,
        )
        if payload is None or not self._autonomy_enabled:
            return
        # Demote-on-single-deny: a flat rejection pulls an auto-allowed tool back
        # NOW, ahead of Weft's 3-record/50%-rejection threshold. A 'modified'
        # (Discuss) outcome is a steer, not a rejection, so it does NOT demote.
        if outcome == "rejected":
            demoted = await self._weft.force_demote(
                action_category, reason="single-deny demote (one regret revokes auto-allow)"
            )
            if demoted:
                await state.clear_promotion(self._conn, action_category)
        evaluation = payload.get("tier_evaluation") or {}
        recommendation = evaluation.get("recommendation")
        if recommendation == "demote":
            await self._weft.apply_recommendation(
                action_category, "demote", reason=evaluation.get("reason")
            )
            await state.clear_promotion(self._conn, action_category)
        elif recommendation == "promote":
            await self._maybe_promote(
                action_category,
                description=description,
                thread_id=thread_id,
                reason=evaluation.get("reason"),
            )

    async def _maybe_promote(
        self, action_category: str, *, description: str, thread_id: int, reason: str | None
    ) -> None:
        """Apply a promote recommendation — but the FIRST earned->always crossing
        per action needs a one-time human OK (the first-promotion gate). Once that
        gate has been cleared, later re-promotions are automatic.
        """
        if await state.has_cleared_promotion_gate(self._conn, action_category):
            applied = await self._weft.apply_recommendation(
                action_category, "promote", reason=reason
            )
            if applied:
                await state.mark_promoted(self._conn, action_category, now=int(time.time()))
            return
        # Gate not yet cleared. Respect a cooldown from a recent decline/lapse so a
        # run of approvals doesn't re-prompt every time.
        now = time.time()
        if now < self._promo_gate_cooldown.get(action_category, 0.0):
            return
        # Don't stack a second prompt while one is already pending for this action.
        async with self._lock:
            already_pending = any(
                g.action_category == action_category and not g.future.done()
                for g in self._promo_gate_by_message_id.values()
            )
        if already_pending:
            return
        await self._prompt_first_promotion(
            action_category, description=description, thread_id=thread_id, reason=reason
        )

    async def _prompt_first_promotion(
        self, action_category: str, *, description: str, thread_id: int, reason: str | None
    ) -> None:
        """Post the one-time first-promotion gate prompt and await ✅/❌. On grant,
        apply the promotion and record it (clears the gate for good). On decline or
        timeout, leave the action at 'earned' and start a cooldown. Fail-safe: if
        we can't ask (no bot), we do NOT promote."""
        if self._bot is None:
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        gate = _PendingPromotionGate(
            action_category=action_category, thread_id=thread_id, future=fut, reason=reason
        )
        body = (
            f"🔓 `{action_category}` has earned auto-allow"
            + (f" — {reason}" if reason else "")
            + ".\nGrant **standing** auto-allow (skip the prompt for it from now on)? React ✅ / ❌"
        )
        try:
            message_ids = await self._bot.post(body, thread_id=thread_id)
            if not message_ids:
                return
            msg_id = message_ids[0]
            gate.message_id = msg_id
            async with self._lock:
                self._promo_gate_by_message_id[msg_id] = gate
            await self._bot.add_reactions(msg_id, thread_id, ["✅", "❌"])
        except Exception:
            logger.exception("failed to post first-promotion gate prompt")
            async with self._lock:
                if gate.message_id is not None:
                    self._promo_gate_by_message_id.pop(gate.message_id, None)
            return

        try:
            granted = await asyncio.wait_for(fut, timeout=self._promotion_gate_timeout)
        except asyncio.TimeoutError:
            granted = False  # no answer → don't promote; allow a later re-prompt
        finally:
            async with self._lock:
                if gate.message_id is not None:
                    self._promo_gate_by_message_id.pop(gate.message_id, None)

        if not granted:
            # Declined or lapsed: stay at 'earned' and cool down re-prompting.
            self._promo_gate_cooldown[action_category] = time.time() + PROMOTION_GATE_COOLDOWN
            return
        applied = await self._weft.apply_recommendation(
            action_category, "promote", reason=reason
        )
        if applied:
            await state.mark_promoted(self._conn, action_category, now=int(time.time()))
        if self._bot is not None:
            ttl = self._autonomy_ttl_days
            suffix = f" (expires in {ttl:g}d; re-earn to renew)" if ttl > 0 else ""
            try:
                await self._bot.post(
                    f"✅ `{action_category}` promoted to auto-allow{suffix}.",
                    thread_id=thread_id,
                )
            except Exception:
                logger.exception("failed to post promotion confirmation")

    async def _maybe_resolve_promo_gate(self, message_id: int, emoji: str) -> bool:
        """Resolve a first-promotion gate prompt from a ✅/❌ reaction. Returns
        True if this message was a gate prompt (handled), else False."""
        async with self._lock:
            gate = self._promo_gate_by_message_id.get(message_id)
        if gate is None:
            return False
        if gate.future.done():
            return True  # already resolved — but it WAS a gate message; swallow
        gate.future.set_result(emoji == "✅")
        return True

    async def _maybe_handle_veto(self, message_id: int) -> bool:
        """Handle a post-hoc veto: the human reacted to an auto-allow notice to
        revoke the trust that produced it. Force-demotes the action to 'earned'
        immediately, clears the bridge promotion record, and tees a 'rejected' so
        calibration history reflects the regret. Gosling also receives the
        original tool payload so it can record exact correlated regret. One-shot
        per notice. Returns True if this message was a vetoable auto-allow notice,
        else False."""
        async with self._lock:
            notice = self._auto_notice_by_message_id.pop(message_id, None)
        if notice is None:
            return False
        category = notice.category
        await _invoke_gosling_veto(notice)
        # Record the veto in approval_log (audit trail + the regret-rate tripwire:
        # vetoes / auto-allows). A synthetic request_id keeps the PK unique while
        # tying back to the auto-allow it revokes; tool_name carries the category so
        # the metrics re-derive the same grain. Best-effort — must not break the veto.
        try:
            await state.log_approval(
                self._conn,
                request_id=f"veto-{notice.request_id}",
                task_id=notice.task_id,
                tool_name=category,
                tool_input_json="{}",
                decision="deny",
                decision_reason=f"veto: revoked auto-allow ({category})",
            )
        except Exception:
            logger.exception("failed to log veto to approval_log")
        if self._weft is not None:
            await self._weft.force_demote(
                category, reason="post-hoc veto (human revoked an auto-allowed call)"
            )
            # Tee the regret as a rejection (best-effort, off-path) so the dial learns.
            vt = asyncio.create_task(
                self._weft.calibrate(
                    action_category=category,
                    action_description=notice.description,
                    outcome="rejected",
                    context={"source": "discord-bridge", "veto": True},
                )
            )
            self._bg_tasks.add(vt)
            vt.add_done_callback(self._bg_tasks.discard)
        await state.clear_promotion(self._conn, category)
        logger.info("Weft autonomy: %s revoked by post-hoc veto → earned", category)
        if self._bot is not None:
            try:
                await self._bot.post(
                    f"🛑 revoked auto-allow for `{category}` — back to ask (re-earn to restore).",
                    thread_id=notice.thread_id,
                )
            except Exception:
                logger.exception("failed to post veto confirmation")
        return True

    async def resolve_by_reaction(self, message_id: int, emoji: str, user_is_self_bot: bool) -> bool:
        """Called by the bot on reaction-add. Returns True if a Future was resolved.

        Filters out reactions added by the bridge's own bot user (user_is_self_bot=True).
        Reactions from other bots in the channel ARE processed.

        This is the single entry point for ALL reaction-add events, so it also
        routes two autonomy affordances that live on non-approval messages: the
        post-hoc veto (🛑/❌ on an auto-allow notice) and the first-promotion gate
        (✅/❌ on a gate prompt). Those are checked before normal approval routing.
        """
        if user_is_self_bot:
            return False
        # Post-hoc veto: 🛑 (or ❌) on an auto-allow notice revokes that trust.
        if emoji in (_VETO_EMOJI, "❌"):
            if await self._maybe_handle_veto(message_id):
                return True
        # First-promotion gate: ✅/❌ on a gate prompt grants/declines standing trust.
        if emoji in _REACTION_DECISIONS:
            if await self._maybe_resolve_promo_gate(message_id, emoji):
                return True
        if emoji not in _REACTION_DECISIONS:
            return False
        async with self._lock:
            pending = self._by_message_id.get(message_id)
            if pending is None:
                return False
        if pending.future.done():
            return False
        decision, reason = _REACTION_DECISIONS[emoji]
        pending.future.set_result((decision, reason))
        return True

    async def resolve_plan_by_text(
        self,
        thread_id: int,
        text: str,
        author_is_bot: bool,
        reply_to_message_id: int | None = None,
    ) -> bool:
        """Resolve a native plan by direct reply target, or an unambiguous thread fallback."""
        if author_is_bot or not text.strip():
            return False
        async with self._lock:
            if reply_to_message_id is not None:
                pending = self._plan_by_message_id.get(reply_to_message_id)
                if pending is None or pending.thread_id != thread_id:
                    return False
            else:
                candidates = [
                    item for item in self._plan_by_thread_id.get(thread_id, [])
                    if not item.future.done()
                ]
                if len(candidates) != 1:
                    return False
                pending = candidates[0]
        normalized_text = text.strip()
        decision = _PLAN_DECISIONS_BY_EMOJI.get(normalized_text)
        async with self._lock:
            if pending.future.done():
                return False
            if decision is not None:
                pending.future.set_result(decision)
            else:
                pending.future.set_result({"refuse": {"feedback": normalized_text}})
        return True

    async def resolve_plan_by_reaction(
        self, message_id: int, emoji: str, user_is_self_bot: bool
    ) -> bool:
        """Resolve native plan reactions using canonical daemon decisions."""
        if user_is_self_bot:
            return False
        decision = _PLAN_DECISIONS_BY_EMOJI.get(emoji)
        if decision is None:
            return False
        async with self._lock:
            pending = self._plan_by_message_id.get(message_id)
        if pending is None:
            return False
        async with self._lock:
            if pending.future.done():
                return False
            pending.future.set_result(decision)
        return True

    async def request_plan_handoff(
        self,
        *,
        interrogative_id: str,
        task_id: str,
        thread_id: int,
        title: str,
        display_path: str,
        target_facet: str,
        plan_text: str,
        action_labels: dict[str, str],
        timeout: float | None = None,
    ) -> tuple[str | dict[str, dict[str, str]], str]:
        """Post and await a native plan review without using any TUI registry."""
        if timeout is None:
            timeout = self._tui_timeout
        if self._bot is None:
            return "cancel", "post_failed"
        loop = asyncio.get_running_loop()
        pending = _PendingPlanHandoff(
            interrogative_id=interrogative_id,
            task_id=task_id,
            thread_id=thread_id,
            title=title[:300],
            display_path=display_path[:500],
            target_facet=target_facet[:200],
            plan_text=plan_text,
            action_labels={key: value[:300] for key, value in action_labels.items()},
            future=loop.create_future(),
        )
        # Keep the protocol body bounded before it reaches Discord. Labels are
        # rendered separately below, so a large plan can never displace them.
        pending.plan_text = pending.plan_text[:12000]
        async with self._lock:
            key = (task_id, interrogative_id)
            existing = self._plan_pending.get(key)
            if existing is not None:
                pending = existing
            else:
                self._plan_pending[key] = pending
                self._plan_by_thread_id.setdefault(thread_id, []).append(pending)
                cancelled_at = self._recently_cancelled_plan_tasks.get(task_id)
                if cancelled_at is not None and time.time() - cancelled_at < 5.0:
                    pending.future.set_result("cancel")
        if pending.message_id is None and not pending.future.done():
            labels = pending.action_labels
            body = (
                f"📋 **{pending.title}**\n"
                f"Path: `{pending.display_path}`\n"
                f"Facet: `{pending.target_facet}`\n\n"
                f"{pending.plan_text}\n\n"
                f"1️⃣ {labels['implement_new_context']}\n"
                f"2️⃣ {labels['implement_current_context']}\n"
                f"3️⃣ {labels['cancel']}"
            )
            try:
                message_ids = await self._bot.post(body, thread_id=thread_id)
                if not message_ids:
                    raise RuntimeError("Discord returned no plan prompt message")
                pending.message_id = message_ids[0]
                async with self._lock:
                    self._plan_by_message_id[pending.message_id] = pending
                await self._bot.add_reactions(
                    pending.message_id, thread_id, list(_PLAN_DECISIONS_BY_EMOJI)
                )
            except Exception:
                logger.exception("failed to post native Polytoken plan prompt")
                if not pending.future.done():
                    pending.future.set_result("cancel")
        try:
            result = await asyncio.wait_for(pending.future, timeout=timeout)
            source = "reaction" if isinstance(result, str) else "reply"
        except asyncio.TimeoutError:
            result, source = "cancel", "timeout"
        except asyncio.CancelledError:
            result, source = "cancel", "cancelled"
        finally:
            await self._cleanup_plan(task_id, interrogative_id)
        return result, source

    async def cancel_native_plan(
        self, interrogative_id: str, task_id: str | None = None
    ) -> bool:
        async with self._lock:
            candidates = [
                item for (owner_task_id, owner_id), item in self._plan_pending.items()
                if owner_id == interrogative_id
                and (task_id is None or owner_task_id == task_id)
            ]
        if len(candidates) != 1:
            return False
        pending = candidates[0]
        if pending.future.done():
            return False
        pending.future.set_result("cancel")
        return True

    async def cancel_native_interactions(self, task_id: str) -> int:
        async with self._lock:
            now = time.time()
            self._recently_cancelled_plan_tasks = {
                owner_task_id: cancelled_at
                for owner_task_id, cancelled_at in self._recently_cancelled_plan_tasks.items()
                if now - cancelled_at < 5.0
            }
            self._recently_cancelled_plan_tasks[task_id] = now
            pendings = [
                item for item in self._plan_pending.values()
                if item.task_id == task_id and not item.future.done()
            ]
        for pending in pendings:
            pending.future.set_result("cancel")
        return len(pendings)

    async def _cleanup_plan(self, task_id: str, interrogative_id: str) -> None:
        async with self._lock:
            key = (task_id, interrogative_id)
            pending = self._plan_pending.pop(key, None)
            if pending is None:
                return
            if pending.message_id is not None:
                self._plan_by_message_id.pop(pending.message_id, None)
            items = self._plan_by_thread_id.get(pending.thread_id, [])
            items[:] = [item for item in items if item.interrogative_id != interrogative_id]
            if not items:
                self._plan_by_thread_id.pop(pending.thread_id, None)

    async def resolve_by_text(self, thread_id: int, text: str, author_is_bot: bool,
                              reply_to_message_id: int | None = None) -> bool:
        """Called by the bot on a thread message. Resolves any pending approval for this thread
        as deny-with-reason only if the message contains non-whitespace text.

        Empty or whitespace-only messages (e.g., image-only posts) do NOT resolve the approval;
        they fall through to task routing or the listener.

        At most one pending approval per thread at a time is the common case — the design
        implies sequential approvals. When multiple exist, the most recently created one is
        selected.

        Free-text reply order: if the user reacts AND types text, the first to land wins
        (the loser's resolution attempt is dropped because the future is already done).
        """
        if author_is_bot:
            return False
        # Only resolve if the message contains non-whitespace text
        stripped = text.strip()
        if not stripped:
            return False
        async with self._lock:
            if reply_to_message_id is not None:
                pending = self._by_message_id.get(reply_to_message_id)
                if pending is None or pending.thread_id != thread_id:
                    return False
                candidates = [pending] if not pending.future.done() else []
            else:
                # Find all pending approvals for this thread
                candidates = [
                    p for p in self._by_request_id.values()
                    if p.thread_id == thread_id and not p.future.done()
                ]
        if not candidates:
            return False
        # Most-recent-first only applies to unreferenced legacy approval replies.
        pending = max(candidates, key=lambda p: p.created_at)
        # Mark this as the 'Discuss' path: the user replied with a course-correction
        # rather than a bare ❌. The decision is still 'deny' (the tool doesn't run as
        # proposed) but the tee records it as 'modified', and the reply is the steer.
        pending.resolved_via_reply = True
        pending.future.set_result(("deny", stripped))
        return True

    def _format_prompt(self, tool_name: str, tool_input: dict[str, Any]) -> str:
        """🛡 Approve `<tool>`? followed by compact tool input dump."""
        body = f"🛡 Approve `{tool_name}`?\n```json\n"
        # Truncate huge tool_input
        s = json.dumps(tool_input, indent=2, default=str)
        if len(s) > 1500:
            s = s[:1500] + "\n  ...(truncated)..."
        body += s + "\n```"
        return body

    async def request_tui_answer(
        self,
        *,
        request_id: str,
        task_id: str,
        thread_id: int,
        pane_id: str,
        kind: str,
        prompt_body: str,
        options: list[str] | None = None,
        timeout: float | None = None,
    ) -> tuple[str, str]:
        """Post the prompt, await user response, return (answer_text_to_inject, source).

        Returns ("", "cancelled") if the user answered in zellij (UserPromptSubmit fired).
        """
        if timeout is None:
            timeout = self._tui_timeout
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        pending = _PendingTuiAnswer(
            request_id=request_id,
            task_id=task_id,
            thread_id=thread_id,
            pane_id=pane_id,
            kind=kind,
            options=options or [],
            future=fut,
        )

        async with self._lock:
            self._tui_pending[request_id] = pending
            self._tui_by_thread_id.setdefault(thread_id, []).append(pending)

            # Check if this thread was recently cancelled (race condition)
            # If cancel_thread_tui ran before we registered, resolve immediately.
            recent_cancel_time = self._recently_cancelled_threads.get(thread_id)
            cancelled_early = (
                recent_cancel_time is not None
                and recent_cancel_time > pending.created_at - 1.0
            )

        if cancelled_early:
            pending.future.set_result(("", "cancelled"))
            await self._cleanup_tui(request_id)
            return ("", "cancelled")

        try:
            message_ids = await self._bot.post(prompt_body, thread_id=thread_id)
            if message_ids:
                pending.message_id = message_ids[0]
                async with self._lock:
                    self._tui_by_message_id[pending.message_id] = pending
                if kind == "ask_question" and options:
                    n = min(len(options), 4)
                    emojis = list(_NUMERIC_REACTIONS.keys())[:n]
                    await self._bot.add_reactions(pending.message_id, thread_id, emojis)
                elif kind == "multi_select" and options:
                    n = min(len(options), 4)
                    emojis = list(_NUMERIC_REACTIONS.keys())[:n] + ["✅"]
                    await self._bot.add_reactions(pending.message_id, thread_id, emojis)
                elif kind == "exit_plan":
                    # Two reactions only. Users who want to leave feedback type a thread
                    # reply directly — text replies always resolve via `resolve_tui_by_text`.
                    await self._bot.add_reactions(pending.message_id, thread_id, ["✅", "❌"])
                # free_text: no reactions
        except Exception:
            logger.exception("failed to post tui prompt")
            await self._cleanup_tui(request_id)
            return ("", "post_failed")

        try:
            answer, source = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            answer, source = ("", "timeout")
            try:
                await self._bot.post("⏱ TUI prompt timed out", thread_id=thread_id)
            except Exception:
                logger.exception("failed to post timeout notice")
        finally:
            await self._cleanup_tui(request_id)

        # Post notice if cancelled (answered in zellij)
        if source == "cancelled":
            try:
                await self._bot.post("(Answered in zellij)", thread_id=thread_id)
            except Exception:
                logger.exception("failed to post cancel notice")

        return (answer, source)

    async def resolve_tui_by_reaction(self, message_id: int, emoji: str, user_is_bot: bool) -> bool:
        if user_is_bot:
            return False
        async with self._lock:
            pending = self._tui_by_message_id.get(message_id)
            if pending is None:
                return False
        if pending.future.done():
            return False

        if pending.kind == "ask_question":
            if emoji not in _NUMERIC_REACTIONS:
                return False
            idx = _NUMERIC_REACTIONS[emoji]
            if idx >= len(pending.options):
                return False
            # Resolve with the option's 1-indexed number — Claude's
            # AskUserQuestion TUI selects on numeric hot-key.
            pending.future.set_result((str(idx + 1), "reaction"))
            return True

        if pending.kind == "exit_plan":
            if emoji not in _PLAN_REACTIONS:
                return False
            answer = _PLAN_REACTIONS[emoji]
            # ExitPlanMode in TUI is resolved via choosing "Yes, proceed" (1) or "No, go back" (2).
            # _PLAN_REACTIONS maps ✅→1 and ❌→2.
            pending.future.set_result((answer, "reaction"))
            return True

        if pending.kind == "multi_select":
            # Numeric reactions toggle freely; we only resolve on the ✅
            # confirm. At submit time we re-fetch the message and read the
            # current set of non-bot reactions to determine what's selected.
            if emoji != "✅":
                return False
            try:
                indices = await self._fetch_selected_indices(pending)
            except Exception:
                logger.exception("failed to fetch multi-select reactions")
                indices = []
            pending.future.set_result((indices, "reaction"))
            return True
        return False

    async def _fetch_selected_indices(self, pending: "_PendingTuiAnswer") -> list[int]:
        """Re-fetch the prompt message and return option indices (0-based)
        that have at least one non-bot reaction. Used by multi_select on ✅.
        """
        if not self._bot or pending.message_id is None:
            return []
        bot_user = self._bot.client.user if self._bot.client else None
        bot_user_id = bot_user.id if bot_user else None
        target = await self._bot.fetch_messageable(pending.thread_id)
        msg = await target.fetch_message(pending.message_id)
        selected: set[int] = set()
        for r in msg.reactions:
            emoji = str(r.emoji)
            idx = _NUMERIC_REACTIONS.get(emoji)
            if idx is None or idx >= len(pending.options):
                continue
            async for user in r.users():
                if user.id != bot_user_id:
                    selected.add(idx)
                    break
        return sorted(selected)

    async def resolve_tui_by_text(
        self,
        thread_id: int,
        text: str,
        author_is_bot: bool,
        reply_to_message_id: int | None = None,
    ) -> bool:
        if author_is_bot:
            return False
        async with self._lock:
            if reply_to_message_id is not None:
                targeted = self._tui_by_message_id.get(reply_to_message_id)
                if targeted is None or targeted.thread_id != thread_id:
                    return False
                candidates = [targeted] if not targeted.future.done() else []
            else:
                pendings = self._tui_by_thread_id.get(thread_id, [])
                candidates = [p for p in pendings if not p.future.done()]
        if not candidates:
            return False
        # Most recently created wins
        pending = max(candidates, key=lambda p: p.created_at)

        # multi_select expects list[int] selected indices. Parse comma- /
        # space- / newline-separated digits from the text. If none parse,
        # we still resolve (with an empty list) so the user can type "skip"
        # or similar to advance with no selections — preferable to silently
        # black-holing the message.
        if pending.kind == "multi_select":
            indices: list[int] = []
            for token in re.split(r"[\s,]+", text.strip()):
                if not token:
                    continue
                try:
                    n = int(token)
                except ValueError:
                    continue
                idx = n - 1  # users type 1-based numbers
                if 0 <= idx < len(pending.options) and idx not in indices:
                    indices.append(idx)
            pending.future.set_result((sorted(indices), "reply"))
            return True

        # For exit_plan we always treat text as the comment body.
        # For ask_question we treat text as the typed answer (could be a number or a free-form
        # answer; inject literally — Claude's TUI parses).
        # For free_text we just inject the text.
        pending.future.set_result((text.strip(), "reply"))
        return True

    async def cancel_thread_tui(self, thread_id: int) -> int:
        """Cancel all pending TUI prompts in this thread (used when zellij UserPromptSubmit
        fires while a Discord prompt is still pending). Returns count cancelled.

        Uses sentinel approach: resolves with ("", "cancelled") instead of calling .cancel(),
        so request_tui_answer doesn't raise CancelledError.

        Records the thread_id and timestamp to handle race where cancel_thread_tui is called
        before request_tui_answer registers the pending.
        """
        async with self._lock:
            pendings = self._tui_by_thread_id.get(thread_id, [])
            to_cancel = [p for p in pendings if not p.future.done()]
            now = time.time()
            # Record this cancellation for late-arriving requests, and reap
            # stale entries inline so the dict can't grow without bound when
            # nothing else triggers _cleanup_tui's reaper.
            self._recently_cancelled_threads = {
                tid: ts
                for tid, ts in self._recently_cancelled_threads.items()
                if now - ts < 5.0
            }
            self._recently_cancelled_threads[thread_id] = now
        for p in to_cancel:
            if not p.future.done():
                p.future.set_result(("", "cancelled"))
        return len(to_cancel)

    async def _cleanup_tui(self, request_id: str) -> None:
        async with self._lock:
            pending = self._tui_pending.pop(request_id, None)
            if pending is None:
                return
            if pending.message_id is not None:
                self._tui_by_message_id.pop(pending.message_id, None)
            tlist = self._tui_by_thread_id.get(pending.thread_id, [])
            tlist[:] = [p for p in tlist if p.request_id != request_id]
            if not tlist:
                self._tui_by_thread_id.pop(pending.thread_id, None)

            # Garbage-collect _recently_cancelled_threads entries older than 5s
            now = time.time()
            self._recently_cancelled_threads = {
                tid: ts
                for tid, ts in self._recently_cancelled_threads.items()
                if now - ts < 5.0
            }

    async def _cleanup(self, request_id: str) -> None:
        async with self._lock:
            pending = self._by_request_id.pop(request_id, None)
            if pending is not None and pending.message_id is not None:
                self._by_message_id.pop(pending.message_id, None)

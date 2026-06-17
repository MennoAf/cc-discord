"""Autonomy tripwire metrics — the falsifiable readout for the trust-compression spike.

The spike's thesis is a single falsifiable claim: *as the dial learns a human's
approve/deny judgments, the human stops being asked for the tools they consistently
allow.* That only becomes a yes/no if we can measure it. Every approval decision —
manual ✅/❌, the Discuss steer, an auto-allow/deny, and a post-hoc veto — is already
persisted to the `approval_log` table (auto rows carry an ``auto-…`` reason; vetoes a
``veto…`` one). This module turns that raw log into the three §9 tripwire numbers:

- **manual-fraction** — of all front-line approval decisions, the share that still
  needed a human. The thesis is that this *trends down*; if it doesn't, the dial
  isn't earning trust.
- **regret-rate** — auto-allowed calls the human revoked after the fact (🛑 veto),
  over total auto-allows. The thesis only holds if this stays low — trust the dial
  earns must be trust it deserved.
- **modified-fraction** — of human judgments, the share that were Discuss *steers*
  rather than flat approve/reject (a softer signal than a reject).

Everything here is pure (rows in, dataclass out) so it is trivially testable on a
seeded log. The category breakdown re-derives each row's calibration category via
``weft.derive_category`` — the SAME grain the dial trains and gates on — so a Bash
row reads as ``Bash:read`` etc., matching what auto-allow actually keys on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from bridge import weft
from bridge.state import ApprovalLogRow

# --- decision classification -------------------------------------------------
#
# Every row's (decision, decision_reason) maps to exactly one class. The reason
# strings are written by ApprovalRouter; we classify on stable prefixes / exact
# matches rather than parsing free text:
#   - "auto-approved …" / "auto-denied …"  → the dial decided (no human)
#   - "veto…"                              → a post-hoc revoke of an auto-allow
#   - "approval timed out"                 → absence, NOT a judgment (excluded)
#   - "approved via reaction"              → manual ✅
#   - "denied via reaction"                → manual ❌ (flat reject)
#   - any other deny reason                → manual Discuss steer (free-text reply)

AUTO_ALLOW = "auto_allow"
AUTO_DENY = "auto_deny"
VETO = "veto"
TIMEOUT = "timeout"
MANUAL_APPROVE = "manual_approve"
MANUAL_REJECT = "manual_reject"
MANUAL_MODIFIED = "manual_modified"

# Front-line approval decisions: the denominator for manual-fraction. A timeout is
# the user's absence (not a judgment) and a veto is a post-hoc revoke (not a
# front-line ask), so both are excluded from the front-line population.
_FRONT_LINE = frozenset(
    {AUTO_ALLOW, AUTO_DENY, MANUAL_APPROVE, MANUAL_REJECT, MANUAL_MODIFIED}
)
_AUTO = frozenset({AUTO_ALLOW, AUTO_DENY})
_MANUAL = frozenset({MANUAL_APPROVE, MANUAL_REJECT, MANUAL_MODIFIED})


def classify(decision: str, reason: str) -> str:
    """Classify one approval_log row into a decision class (see module docstring)."""
    r = (reason or "").strip()
    if r.startswith("auto-approved"):
        return AUTO_ALLOW
    if r.startswith("auto-denied"):
        return AUTO_DENY
    if r.startswith("veto"):
        return VETO
    if r == "approval timed out":
        return TIMEOUT
    if r == "approved via reaction":
        return MANUAL_APPROVE
    if r == "denied via reaction":
        return MANUAL_REJECT
    # Any other deny reason is a Discuss steer (the user typed a course-correction
    # instead of a bare ❌). An allow with an unrecognized reason is still a manual
    # approve (fail toward "a human was involved" rather than miscounting as auto).
    if decision == "deny":
        return MANUAL_MODIFIED
    return MANUAL_APPROVE


def _category_of(row: ApprovalLogRow) -> str:
    """Re-derive the calibration category for a row, matching the dial's grain.

    For a normal row the category comes from (tool_name, tool_input) — so a Bash
    call resolves to ``Bash:read`` etc. A synthetic veto row stores the category
    itself as ``tool_name`` (with empty input), and ``derive_category`` returns it
    unchanged because it is not the bare ``Bash`` tool — so both paths agree.
    """
    try:
        tool_input = json.loads(row.tool_input_json) if row.tool_input_json else {}
    except (ValueError, TypeError):
        tool_input = {}
    if not isinstance(tool_input, dict):
        tool_input = {}
    return weft.derive_category(row.tool_name, tool_input)


def _fraction(numer: int, denom: int) -> float:
    """numer/denom, or 0.0 when denom is 0 (no decisions → nothing to report)."""
    return numer / denom if denom else 0.0


@dataclass(frozen=True)
class CategoryMetrics:
    """Per-category front-line counts and the manual-fraction for that category."""

    category: str
    auto: int
    manual: int

    @property
    def total(self) -> int:
        return self.auto + self.manual

    @property
    def manual_fraction(self) -> float:
        return _fraction(self.manual, self.total)


@dataclass(frozen=True)
class AutonomyMetrics:
    """The full tripwire readout computed from a set of approval_log rows."""

    # Raw class tallies.
    auto_allow: int = 0
    auto_deny: int = 0
    manual_approve: int = 0
    manual_reject: int = 0
    manual_modified: int = 0
    timeouts: int = 0
    vetoes: int = 0
    # Trend: manual-fraction over the first vs second half of front-line decisions
    # (split by count, chronological). None when a half has no front-line rows.
    first_half_manual_fraction: float | None = None
    second_half_manual_fraction: float | None = None
    # Time span of the rows considered (epoch secs), for context.
    first_decided_at: int | None = None
    last_decided_at: int | None = None
    per_category: tuple[CategoryMetrics, ...] = field(default_factory=tuple)

    # --- headline derived metrics -------------------------------------------
    @property
    def auto(self) -> int:
        return self.auto_allow + self.auto_deny

    @property
    def manual_judgments(self) -> int:
        return self.manual_approve + self.manual_reject + self.manual_modified

    @property
    def front_line(self) -> int:
        """Auto + manual judgments — excludes timeouts and post-hoc vetoes."""
        return self.auto + self.manual_judgments

    @property
    def manual_fraction(self) -> float:
        """The headline thesis metric: share of front-line decisions needing a human."""
        return _fraction(self.manual_judgments, self.front_line)

    @property
    def regret_rate(self) -> float:
        """Auto-allows the human revoked after the fact, over total auto-allows."""
        return _fraction(self.vetoes, self.auto_allow)

    @property
    def modified_fraction(self) -> float:
        """Of human judgments, the share that were Discuss steers vs flat decisions."""
        return _fraction(self.manual_modified, self.manual_judgments)

    @property
    def trend_delta(self) -> float | None:
        """second-half minus first-half manual-fraction. Negative = trending down
        (the thesis). None when either half lacks front-line data."""
        if self.first_half_manual_fraction is None or self.second_half_manual_fraction is None:
            return None
        return self.second_half_manual_fraction - self.first_half_manual_fraction


def compute_metrics(rows: list[ApprovalLogRow]) -> AutonomyMetrics:
    """Compute the tripwire readout from approval_log rows. Pure; order-independent
    except for the chronological trend split (rows are sorted internally)."""
    counts: dict[str, int] = {}
    cat_auto: dict[str, int] = {}
    cat_manual: dict[str, int] = {}
    front_line_rows: list[tuple[int, bool]] = []  # (decided_at, is_manual) for front-line only

    for row in rows:
        cls = classify(row.decision, row.decision_reason)
        counts[cls] = counts.get(cls, 0) + 1
        if cls in _FRONT_LINE:
            category = _category_of(row)
            if cls in _AUTO:
                cat_auto[category] = cat_auto.get(category, 0) + 1
            else:
                cat_manual[category] = cat_manual.get(category, 0) + 1
            front_line_rows.append((row.decided_at, cls in _MANUAL))

    # Trend: split front-line decisions chronologically into two halves by count.
    first_half = second_half = None
    if front_line_rows:
        ordered = sorted(front_line_rows, key=lambda t: t[0])
        mid = len(ordered) // 2
        lo, hi = ordered[:mid], ordered[mid:]
        if lo:
            first_half = _fraction(sum(1 for _, m in lo if m), len(lo))
        if hi:
            second_half = _fraction(sum(1 for _, m in hi if m), len(hi))

    all_ts = [row.decided_at for row in rows]
    per_category = tuple(
        sorted(
            (
                CategoryMetrics(
                    category=cat,
                    auto=cat_auto.get(cat, 0),
                    manual=cat_manual.get(cat, 0),
                )
                for cat in set(cat_auto) | set(cat_manual)
            ),
            key=lambda c: (-c.total, c.category),
        )
    )

    return AutonomyMetrics(
        auto_allow=counts.get(AUTO_ALLOW, 0),
        auto_deny=counts.get(AUTO_DENY, 0),
        manual_approve=counts.get(MANUAL_APPROVE, 0),
        manual_reject=counts.get(MANUAL_REJECT, 0),
        manual_modified=counts.get(MANUAL_MODIFIED, 0),
        timeouts=counts.get(TIMEOUT, 0),
        vetoes=counts.get(VETO, 0),
        first_half_manual_fraction=first_half,
        second_half_manual_fraction=second_half,
        first_decided_at=min(all_ts) if all_ts else None,
        last_decided_at=max(all_ts) if all_ts else None,
        per_category=per_category,
    )


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{x * 100:5.1f}%"


def format_report(m: AutonomyMetrics) -> str:
    """Render a human-readable tripwire report. Plain text; no external deps."""
    if m.front_line == 0 and m.timeouts == 0 and m.vetoes == 0:
        return "No approval decisions logged yet — run the bridge to accrue history."

    lines: list[str] = []
    lines.append("Autonomy tripwire — approval_log readout")
    lines.append("=" * 44)
    lines.append(f"front-line decisions : {m.front_line}  (auto {m.auto} + manual {m.manual_judgments})")
    lines.append(f"  auto-allow / deny  : {m.auto_allow} / {m.auto_deny}")
    lines.append(f"  manual ✅ / ❌ / steer: {m.manual_approve} / {m.manual_reject} / {m.manual_modified}")
    lines.append(f"  timeouts (excluded): {m.timeouts}")
    lines.append(f"  vetoes (post-hoc)  : {m.vetoes}")
    lines.append("")
    lines.append("Tripwire metrics")
    lines.append("-" * 44)
    lines.append(f"manual-fraction      : {_pct(m.manual_fraction)}   (want ↓ over time)")
    lines.append(f"regret-rate          : {_pct(m.regret_rate)}   (vetoes / auto-allows; want low)")
    lines.append(f"modified-fraction    : {_pct(m.modified_fraction)}   (steers / human judgments)")
    lines.append("")
    lines.append("Manual-fraction trend (first half → second half of front-line history)")
    lines.append("-" * 44)
    if m.trend_delta is None:
        lines.append("  not enough history yet for a trend")
    else:
        arrow = "↓ down (thesis holding)" if m.trend_delta < 0 else (
            "↑ up (thesis in trouble)" if m.trend_delta > 0 else "→ flat"
        )
        lines.append(
            f"  {_pct(m.first_half_manual_fraction)} → {_pct(m.second_half_manual_fraction)}"
            f"   Δ {m.trend_delta * 100:+.1f} pts   {arrow}"
        )
    if m.per_category:
        lines.append("")
        lines.append("Per-category (front-line)")
        lines.append("-" * 44)
        lines.append(f"  {'category':<24} {'total':>5} {'auto':>5} {'manual':>6} {'man-frac':>9}")
        for c in m.per_category:
            lines.append(
                f"  {c.category:<24} {c.total:>5} {c.auto:>5} {c.manual:>6} {_pct(c.manual_fraction):>9}"
            )
    return "\n".join(lines)

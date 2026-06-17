"""Tests for the autonomy tripwire metrics (bridge.metrics).

The core (classify / compute_metrics / format_report) is pure — rows in, dataclass
out — so most of this exercises it directly on hand-built ApprovalLogRow lists, no
mocks and no DB. A couple of tests round-trip through a real sqlite DB to lock the
`list_all_approvals` reader and the synthetic-veto-row shape the router writes.
"""

from __future__ import annotations

import json

import pytest

from bridge import metrics, state
from bridge.state import ApprovalLogRow


def _row(
    reason: str,
    *,
    decision: str = "allow",
    tool: str = "Read",
    inp: dict | None = None,
    ts: int = 0,
    rid: str = "r",
) -> ApprovalLogRow:
    return ApprovalLogRow(
        request_id=rid,
        task_id="t",
        tool_name=tool,
        tool_input_json=json.dumps(inp) if inp is not None else "{}",
        decision=decision,
        decision_reason=reason,
        decided_at=ts,
    )


# --- classify ---------------------------------------------------------------


@pytest.mark.parametrize(
    "decision,reason,expected",
    [
        ("allow", "auto-approved: Weft autonomy tier = always (Read)", metrics.AUTO_ALLOW),
        ("deny", "auto-denied: Weft autonomy policy = never (Bash:net)", metrics.AUTO_DENY),
        ("deny", "veto: revoked auto-allow (Read)", metrics.VETO),
        ("deny", "approval timed out", metrics.TIMEOUT),
        ("allow", "approved via reaction", metrics.MANUAL_APPROVE),
        ("deny", "denied via reaction", metrics.MANUAL_REJECT),
        ("deny", "use Edit instead, not Write", metrics.MANUAL_MODIFIED),
        ("allow", "some unrecognized allow reason", metrics.MANUAL_APPROVE),
    ],
)
def test_classify(decision, reason, expected):
    assert metrics.classify(decision, reason) == expected


def test_classify_tolerates_blank_reason():
    # An allow with no reason still reads as a human approve, not auto.
    assert metrics.classify("allow", "") == metrics.MANUAL_APPROVE
    assert metrics.classify("deny", "") == metrics.MANUAL_MODIFIED


# --- compute_metrics: counts + headline metrics -----------------------------


def test_empty_log_is_all_zero_and_reports_nothing():
    m = metrics.compute_metrics([])
    assert m.front_line == 0
    assert m.manual_fraction == 0.0
    assert m.regret_rate == 0.0
    assert m.trend_delta is None
    assert "No approval decisions logged yet" in metrics.format_report(m)


def test_counts_and_manual_fraction():
    rows = [
        _row("approved via reaction"),
        _row("denied via reaction", decision="deny"),
        _row("auto-approved: ... (Read)"),
        _row("auto-approved: ... (Read)"),
    ]
    m = metrics.compute_metrics(rows)
    assert m.manual_approve == 1
    assert m.manual_reject == 1
    assert m.auto_allow == 2
    assert m.auto == 2
    assert m.manual_judgments == 2
    assert m.front_line == 4
    assert m.manual_fraction == pytest.approx(0.5)


def test_timeouts_excluded_from_front_line():
    rows = [
        _row("approved via reaction"),
        _row("approval timed out", decision="deny"),
        _row("approval timed out", decision="deny"),
    ]
    m = metrics.compute_metrics(rows)
    assert m.timeouts == 2
    assert m.front_line == 1  # only the manual approve
    assert m.manual_fraction == pytest.approx(1.0)  # timeouts don't dilute


def test_regret_rate_from_vetoes_over_auto_allows():
    rows = [
        _row("auto-approved: ... (Read)"),
        _row("auto-approved: ... (Read)"),
        _row("auto-approved: ... (Read)"),
        _row("auto-approved: ... (Read)"),
        _row("veto: revoked auto-allow (Read)", decision="deny"),
    ]
    m = metrics.compute_metrics(rows)
    assert m.auto_allow == 4
    assert m.vetoes == 1
    assert m.regret_rate == pytest.approx(0.25)
    # Vetoes are post-hoc: they don't count as front-line decisions.
    assert m.front_line == 4


def test_regret_rate_zero_when_no_auto_allows():
    m = metrics.compute_metrics([_row("veto: x", decision="deny")])
    assert m.regret_rate == 0.0


def test_modified_fraction():
    rows = [
        _row("approved via reaction"),
        _row("denied via reaction", decision="deny"),
        _row("use Edit instead", decision="deny"),  # modified / steer
        _row("also try ripgrep", decision="deny"),  # modified / steer
    ]
    m = metrics.compute_metrics(rows)
    assert m.manual_modified == 2
    assert m.manual_judgments == 4
    assert m.modified_fraction == pytest.approx(0.5)


# --- trend ------------------------------------------------------------------


def test_trend_down_when_manual_share_falls():
    # First half: all manual. Second half: all auto. manual-fraction trends down.
    rows = [
        _row("approved via reaction", ts=1),
        _row("approved via reaction", ts=2),
        _row("auto-approved: ... (Read)", ts=3),
        _row("auto-approved: ... (Read)", ts=4),
    ]
    m = metrics.compute_metrics(rows)
    assert m.first_half_manual_fraction == pytest.approx(1.0)
    assert m.second_half_manual_fraction == pytest.approx(0.0)
    assert m.trend_delta == pytest.approx(-1.0)
    assert "down" in metrics.format_report(m)


def test_trend_uses_chronological_order_not_input_order():
    # Same rows, shuffled input — trend must still split by decided_at.
    rows = [
        _row("auto-approved: ... (Read)", ts=4),
        _row("approved via reaction", ts=1),
        _row("auto-approved: ... (Read)", ts=3),
        _row("approved via reaction", ts=2),
    ]
    m = metrics.compute_metrics(rows)
    assert m.first_half_manual_fraction == pytest.approx(1.0)
    assert m.second_half_manual_fraction == pytest.approx(0.0)


def test_trend_none_when_single_front_line_row():
    m = metrics.compute_metrics([_row("approved via reaction", ts=1)])
    # mid = 0 → first half empty → no trend.
    assert m.trend_delta is None


# --- per-category (re-derives the dial's grain) -----------------------------


def test_per_category_subclasses_bash():
    rows = [
        _row("approved via reaction", tool="Bash", inp={"command": "ls"}),  # Bash:read
        _row("auto-approved: ...", tool="Bash", inp={"command": "ls -la"}),  # Bash:read
        _row("denied via reaction", decision="deny", tool="Bash", inp={"command": "rm x"}),  # Bash:write
        _row("approved via reaction", tool="Edit", inp={"file_path": "/a"}),  # Edit
    ]
    m = metrics.compute_metrics(rows)
    by_cat = {c.category: c for c in m.per_category}
    assert by_cat["Bash:read"].total == 2
    assert by_cat["Bash:read"].auto == 1
    assert by_cat["Bash:read"].manual == 1
    assert by_cat["Bash:write"].total == 1
    assert by_cat["Bash:write"].manual_fraction == pytest.approx(1.0)
    assert by_cat["Edit"].total == 1


def test_per_category_veto_row_attributes_to_its_category():
    # A synthetic veto row stores the category as tool_name with empty input;
    # derive_category returns it unchanged, but vetoes are NOT front-line so they
    # do not appear in the per-category (front-line) breakdown.
    rows = [
        _row("auto-approved: ...", tool="Bash", inp={"command": "git status"}),  # Bash:read
        _row("veto: revoked auto-allow (Bash:read)", decision="deny", tool="Bash:read"),
    ]
    m = metrics.compute_metrics(rows)
    cats = {c.category for c in m.per_category}
    assert "Bash:read" in cats
    assert next(c for c in m.per_category if c.category == "Bash:read").total == 1  # auto only
    assert m.vetoes == 1


def test_malformed_tool_input_json_does_not_crash():
    bad = ApprovalLogRow("r", "t", "Bash", "{not json", "allow", "approved via reaction", 0)
    m = metrics.compute_metrics([bad])
    # Bash with unparseable input → conservative Bash:other category, still counted.
    assert m.front_line == 1
    assert any(c.category == "Bash:other" for c in m.per_category)


# --- format_report smoke ----------------------------------------------------


def test_format_report_contains_headline_labels():
    rows = [
        _row("approved via reaction"),
        _row("auto-approved: ... (Read)"),
        _row("veto: x", decision="deny"),
    ]
    out = metrics.format_report(metrics.compute_metrics(rows))
    assert "manual-fraction" in out
    assert "regret-rate" in out
    assert "modified-fraction" in out
    assert "Per-category" in out


# --- DB round-trip ----------------------------------------------------------


async def test_list_all_approvals_round_trip(tmp_path):
    conn = await state.open_db(tmp_path / "t.db")
    await state.upsert_task(conn, "task-1", 100, "/tmp", "running")
    await state.log_approval(
        conn, request_id="a", task_id="task-1", tool_name="Read",
        tool_input_json="{}", decision="allow", decision_reason="approved via reaction",
        now=10,
    )
    await state.log_approval(
        conn, request_id="b", task_id="task-1", tool_name="Read",
        tool_input_json="{}", decision="allow",
        decision_reason="auto-approved: Weft autonomy tier = always (Read)", now=20,
    )
    rows = await state.list_all_approvals(conn)
    assert [r.request_id for r in rows] == ["a", "b"]  # ordered by decided_at
    m = metrics.compute_metrics(rows)
    assert m.front_line == 2
    assert m.auto_allow == 1
    assert m.manual_approve == 1
    await state.close_db(conn)

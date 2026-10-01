from __future__ import annotations

import pytest

from bridge.backends import BackendEvent
from bridge.gosling_polytoken import normalize_tool_event
from bridge.polytoken_events import (
    AskUserQuestions,
    AssistantText,
    PermissionRequested,
    PlanHandoffRequested,
    PolytokenEventTranslator,
    ReconcileRequired,
    ToolCompleted,
    ToolObserved,
    UnknownEvent,
)


def event(sequence: int, event_type: str, **payload: object) -> BackendEvent:
    return BackendEvent(
        sequence=sequence,
        session_id="s-1",
        event_type=event_type,
        payload={"type": event_type, **payload},
    )


def test_content_blocks_are_assembled() -> None:
    translator = PolytokenEventTranslator()
    assert translator.translate(
        event(
            1,
            "content_block_start",
            block_index=0,
            block_type={"type": "text"},
        )
    ) == []
    assert translator.translate(
        event(
            2,
            "content_block_delta",
            block_index=0,
            delta={"type": "text", "text": "hello "},
        )
    ) == []
    assert translator.translate(
        event(
            3,
            "content_block_delta",
            block_index=0,
            delta={"type": "text", "text": "world"},
        )
    ) == []
    assert translator.translate(event(4, "content_block_stop", block_index=0)) == [
        AssistantText("hello world")
    ]


def test_sequence_gap_requires_reconciliation() -> None:
    translator = PolytokenEventTranslator()
    translator.translate(event(4, "heartbeat"))
    actions = translator.translate(event(7, "heartbeat"))
    assert len(actions) == 1
    assert isinstance(actions[0], ReconcileRequired)


def test_tool_pair_is_correlated_and_normalized_for_gosling() -> None:
    translator = PolytokenEventTranslator()
    observed = translator.translate(
        event(
            1,
            "tool_call",
            call_id="call-1",
            name="shell_exec",
            input={"cmd": "git status"},
        )
    )[0]
    assert isinstance(observed, ToolObserved)
    gosling_call = normalize_tool_event(observed)
    assert gosling_call.harness == "polytoken"
    assert gosling_call.phase == "call"
    assert gosling_call.tool_name == "Bash"
    assert gosling_call.tool_input["command"] == "git status"

    completed = translator.translate(
        event(
            2,
            "tool_result",
            call_id="call-1",
            content="clean",
            is_error=False,
        )
    )[0]
    assert isinstance(completed, ToolCompleted)
    gosling_result = normalize_tool_event(completed)
    assert gosling_result.phase == "result"
    assert gosling_result.is_error is False


def test_permission_interrogative_preserves_raw_context() -> None:
    translator = PolytokenEventTranslator()
    raw = event(
        1,
        "interrogative",
        prompt_id="p-1",
        interrogative_id="i-1",
        question="Allow shell?",
        interrogative_type="permission",
        permission_tool_call={
            "tool_use_id": "call-1",
            "tool_name": "shell_exec",
            "input": {"cmd": "ls"},
        },
        permission_candidate_rule={"candidate_rule_raw": "shell_exec:*"},
    )
    action = translator.translate(raw)[0]
    assert isinstance(action, PermissionRequested)
    assert action.tool_use_id == "call-1"
    assert action.tool_input == {"cmd": "ls"}
    assert action.raw_event["permission_candidate_rule"] == {
        "candidate_rule_raw": "shell_exec:*"
    }


def test_plan_handoff_translation_preserves_structured_context() -> None:
    translator = PolytokenEventTranslator()
    raw = event(
        1,
        "interrogative",
        prompt_id="p-plan",
        interrogative_id="i-plan",
        question="Review this plan",
        interrogative_type="plan_handoff",
        plan_handoff={
            "plan_path": "/tmp/plan.md",
            "display_path": "~/plan.md",
            "plan_text": "# Plan\\n\\n1. Build it",
            "target_facet": "execute",
            "title": "Bridge repair",
            "action_labels": {
                "implement_new_context": "Implement in a new context",
                "implement_current_context": "Implement here",
                "cancel": "Cancel",
                "refuse": "Refuse with feedback",
            },
        },
    )
    action = translator.translate(raw)[0]
    assert isinstance(action, PlanHandoffRequested)
    assert action.plan_path == "/tmp/plan.md"
    assert action.display_path == "~/plan.md"
    assert action.plan_text == "# Plan\\n\\n1. Build it"
    assert action.action_labels["cancel"] == "Cancel"
    assert action.raw_event["plan_handoff"]["title"] == "Bridge repair"


@pytest.mark.parametrize(
    "field,value",
    [
        ("plan_path", None),
        ("display_path", 4),
        ("plan_text", None),
        ("target_facet", []),
        ("title", None),
        ("action_labels", None),
    ],
)
def test_malformed_plan_handoff_fails_to_raw_unknown(field: str, value: object) -> None:
    translator = PolytokenEventTranslator()
    payload = {
        "plan_path": "/tmp/plan.md",
        "display_path": "~/plan.md",
        "plan_text": "plan",
        "target_facet": "execute",
        "title": "title",
        "action_labels": {
            "implement_new_context": "new",
            "implement_current_context": "current",
            "cancel": "cancel",
        },
    }
    payload[field] = value
    action = translator.translate(
        event(
            1,
            "interrogative",
            prompt_id="p-plan",
            interrogative_id="i-plan",
            question="Review",
            interrogative_type="plan_handoff",
            plan_handoff=payload,
        )
    )[0]
    assert isinstance(action, UnknownEvent)


def test_malformed_permission_fails_to_raw_unknown() -> None:
    translator = PolytokenEventTranslator()
    action = translator.translate(
        event(
            1,
            "interrogative",
            prompt_id="p-1",
            interrogative_id="i-1",
            question="Allow?",
            interrogative_type="permission",
            permission_tool_call=None,
        )
    )[0]
    assert isinstance(action, UnknownEvent)


def test_ask_user_question_rejects_partial_question_drift() -> None:
    translator = PolytokenEventTranslator()
    valid = translator.translate(
        event(
            1,
            "ask_user_question",
            prompt_id="p-1",
            interrogative_id="i-1",
            payload={"questions": [{"id": "q-1", "question": "Which?"}]},
        )
    )[0]
    assert isinstance(valid, AskUserQuestions)

    drifted = translator.translate(
        event(
            2,
            "ask_user_question",
            prompt_id="p-2",
            interrogative_id="i-2",
            payload={"questions": [{"id": "q-1"}, "bad"]},
        )
    )[0]
    assert isinstance(drifted, UnknownEvent)


def test_unknown_future_tool_stays_raw_and_inspectable() -> None:
    translator = PolytokenEventTranslator()
    action = translator.translate(
        event(
            1,
            "tool_call",
            call_id="x",
            name="future_tool",
            input=["new", "shape"],
        )
    )[0]
    assert isinstance(action, ToolObserved)
    normalized = normalize_tool_event(action)
    assert normalized.tool_name == "future_tool"
    assert normalized.tool_input == {}
    assert normalized.raw_tool_input == ["new", "shape"]


def test_heartbeat_is_known_and_ignored() -> None:
    translator = PolytokenEventTranslator()
    assert translator.translate(
        event(1, "heartbeat", timestamp="2026-07-29T00:00:00Z")
    ) == []

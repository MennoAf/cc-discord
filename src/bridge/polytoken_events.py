"""Pure Polytoken event translation for Discord and Gosling consumers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from bridge.backends import BackendEvent


@dataclass(frozen=True)
class EventAction:
    """Base type for validated bridge-facing event actions."""


@dataclass(frozen=True)
class AssistantText(EventAction):
    text: str
    subagent_handle: str | None = None


@dataclass(frozen=True)
class AssistantThinking(EventAction):
    text: str
    subagent_handle: str | None = None


@dataclass(frozen=True)
class ToolObserved(EventAction):
    call_id: str
    name: str
    tool_input: object
    subagent_handle: str | None = None


@dataclass(frozen=True)
class ToolCompleted(EventAction):
    call_id: str
    name: str
    tool_input: object
    content: str | None
    is_error: bool
    subagent_handle: str | None = None


@dataclass(frozen=True)
class PermissionRequested(EventAction):
    interrogative_id: str
    prompt_id: str
    question: str
    tool_use_id: str
    tool_name: str
    tool_input: object
    candidate_rule: dict[str, Any] | None
    raw_event: dict[str, Any]


@dataclass(frozen=True)
class InterrogativeRequested(EventAction):
    interrogative_id: str
    prompt_id: str
    interrogative_type: str
    question: str
    raw_event: dict[str, Any]


@dataclass(frozen=True)
class PlanHandoffRequested(EventAction):
    """A structured Polytoken plan review request.

    This action is deliberately separate from the legacy Claude/Zellij TUI
    prompt path. ``plan_path`` is retained for protocol fidelity, while the
    bridge renders the human-facing display path and facet.
    """

    interrogative_id: str
    prompt_id: str
    question: str
    plan_path: str
    display_path: str
    plan_text: str
    target_facet: str
    title: str
    action_labels: dict[str, str]
    raw_event: dict[str, Any]


@dataclass(frozen=True)
class AskUserQuestions(EventAction):
    interrogative_id: str
    prompt_id: str
    questions: tuple[dict[str, Any], ...]
    raw_event: dict[str, Any]


@dataclass(frozen=True)
class TurnStarted(EventAction):
    prompt_id: str


@dataclass(frozen=True)
class TurnCompleted(EventAction):
    prompt_id: str


@dataclass(frozen=True)
class TurnCancelled(EventAction):
    reason: str


@dataclass(frozen=True)
class ModelFailed(EventAction):
    error: object


@dataclass(frozen=True)
class StateRefreshRequired(EventAction):
    domains: tuple[str, ...]


@dataclass(frozen=True)
class ReconcileRequired(EventAction):
    reason: str


@dataclass(frozen=True)
class UnknownEvent(EventAction):
    event_type: str
    raw_event: dict[str, Any]


@dataclass
class _ContentBlock:
    kind: str
    subagent_handle: str | None
    parts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _PendingTool:
    name: str
    tool_input: object
    subagent_handle: str | None


class PolytokenEventTranslator:
    """Stateful per-session translator with gap detection and raw fallbacks."""

    def __init__(self) -> None:
        self.last_sequence: int | None = None
        self._blocks: dict[tuple[int, str | None], _ContentBlock] = {}
        self._pending_tools: dict[str, _PendingTool] = {}

    def translate(self, envelope: BackendEvent) -> list[EventAction]:
        actions = self._sequence_actions(envelope.sequence)
        action = self._translate_event(envelope.event_type, envelope.payload)
        if action is None:
            return actions
        if isinstance(action, list):
            actions.extend(action)
        else:
            actions.append(action)
        return actions

    def _sequence_actions(self, sequence: int | None) -> list[EventAction]:
        if sequence is None:
            return []
        actions: list[EventAction] = []
        if (
            self.last_sequence is not None
            and sequence > self.last_sequence + 1
        ):
            actions.append(
                ReconcileRequired(
                    reason=f"Polytoken event gap "
                    f"{self.last_sequence}->{sequence}"
                )
            )
        if self.last_sequence is None or sequence > self.last_sequence:
            self.last_sequence = sequence
        return actions

    def _translate_event(
        self,
        event_type: str,
        event: dict[str, Any],
    ) -> EventAction | list[EventAction] | None:
        handlers = {
            "ask_user_question": self._ask_user_question,
            "content_block_delta": self._content_block_delta,
            "content_block_start": self._content_block_start,
            "content_block_stop": self._content_block_stop,
            "heartbeat": self._ignore,
            "interrogative": self._interrogative,
            "message_complete": self._message_complete,
            "message_start": self._message_start,
            "model_error": self._model_error,
            "session_state_changed": self._state_changed,
            "stream_discontinuity": self._stream_discontinuity,
            "tool_call": self._tool_call,
            "tool_result": self._tool_result,
            "turn_cancelled": self._turn_cancelled,
        }
        handler = handlers.get(event_type)
        if handler is None:
            return UnknownEvent(event_type=event_type, raw_event=dict(event))
        return handler(event)

    @staticmethod
    def _ignore(_event: dict[str, Any]) -> None:
        """Consume a known event that has no bridge-facing side effect."""

        return None

    def _content_block_start(self, event: dict[str, Any]) -> None:
        index = _integer(event.get("block_index"))
        if index is None:
            return None
        block_type = event.get("block_type")
        kind = "text"
        if isinstance(block_type, dict):
            raw_kind = block_type.get("type")
            if isinstance(raw_kind, str):
                kind = raw_kind
        elif isinstance(block_type, str):
            kind = block_type
        handle = _optional_string(event.get("subagent_handle"))
        self._blocks[(index, handle)] = _ContentBlock(
            kind=kind,
            subagent_handle=handle,
        )
        return None

    def _content_block_delta(self, event: dict[str, Any]) -> None:
        index = _integer(event.get("block_index"))
        delta = event.get("delta")
        if index is None or not isinstance(delta, dict):
            return None
        handle = _optional_string(event.get("subagent_handle"))
        key = (index, handle)
        block = self._blocks.get(key)
        delta_type = delta.get("type")
        if block is None:
            inferred = "thinking" if delta_type == "thinking" else "text"
            block = _ContentBlock(inferred, handle)
            self._blocks[key] = block
        text = delta.get("text")
        if isinstance(text, str) and delta_type in {"text", "thinking"}:
            block.parts.append(text)
        return None

    def _content_block_stop(
        self,
        event: dict[str, Any],
    ) -> AssistantText | AssistantThinking | None:
        index = _integer(event.get("block_index"))
        if index is None:
            return None
        handle = _optional_string(event.get("subagent_handle"))
        block = self._blocks.pop((index, handle), None)
        if block is None:
            return None
        text = "".join(block.parts).strip()
        if not text:
            return None
        if block.kind == "thinking":
            return AssistantThinking(text, block.subagent_handle)
        return AssistantText(text, block.subagent_handle)

    def _tool_call(
        self,
        event: dict[str, Any],
    ) -> ToolObserved | UnknownEvent:
        call_id = event.get("call_id")
        name = event.get("name")
        if not isinstance(call_id, str) or not isinstance(name, str):
            return UnknownEvent("tool_call", dict(event))
        handle = _optional_string(event.get("subagent_handle"))
        tool_input = event.get("input")
        self._pending_tools[call_id] = _PendingTool(
            name=name,
            tool_input=tool_input,
            subagent_handle=handle,
        )
        return ToolObserved(call_id, name, tool_input, handle)

    def _tool_result(
        self,
        event: dict[str, Any],
    ) -> ToolCompleted | UnknownEvent:
        call_id = event.get("call_id")
        if not isinstance(call_id, str):
            return UnknownEvent("tool_result", dict(event))
        pending = self._pending_tools.pop(call_id, None)
        if pending is None:
            return UnknownEvent("tool_result", dict(event))
        content = event.get("content")
        normalized_content = content if isinstance(content, str) else None
        is_error = event.get("is_error") is True
        return ToolCompleted(
            call_id=call_id,
            name=pending.name,
            tool_input=pending.tool_input,
            content=normalized_content,
            is_error=is_error,
            subagent_handle=pending.subagent_handle,
        )

    @staticmethod
    def _interrogative(
        event: dict[str, Any],
    ) -> PermissionRequested | InterrogativeRequested | UnknownEvent:
        interrogative_id = event.get("interrogative_id")
        prompt_id = event.get("prompt_id")
        question = event.get("question")
        kind = event.get("interrogative_type")
        if not all(
            isinstance(value, str)
            for value in (interrogative_id, prompt_id, question, kind)
        ):
            return UnknownEvent("interrogative", dict(event))
        if kind == "plan_handoff":
            payload = event.get("plan_handoff")
            if not isinstance(payload, dict):
                return UnknownEvent("interrogative", dict(event))
            required_strings = (
                "plan_path",
                "display_path",
                "plan_text",
                "target_facet",
                "title",
            )
            if not all(isinstance(payload.get(key), str) for key in required_strings):
                return UnknownEvent("interrogative", dict(event))
            raw_labels = payload.get("action_labels")
            if not isinstance(raw_labels, dict):
                return UnknownEvent("interrogative", dict(event))
            required_labels = (
                "implement_new_context",
                "implement_current_context",
                "cancel",
            )
            if not all(
                isinstance(raw_labels.get(key), str) for key in required_labels
            ):
                return UnknownEvent("interrogative", dict(event))
            if "refuse" in raw_labels and not isinstance(raw_labels["refuse"], str):
                return UnknownEvent("interrogative", dict(event))
            labels = {key: raw_labels[key] for key in required_labels}
            if isinstance(raw_labels.get("refuse"), str):
                labels["refuse"] = raw_labels["refuse"]
            return PlanHandoffRequested(
                interrogative_id=interrogative_id,
                prompt_id=prompt_id,
                question=question,
                plan_path=payload["plan_path"],
                display_path=payload["display_path"],
                plan_text=payload["plan_text"],
                target_facet=payload["target_facet"],
                title=payload["title"],
                action_labels=labels,
                raw_event=dict(event),
            )
        if kind != "permission":
            return InterrogativeRequested(
                interrogative_id=interrogative_id,
                prompt_id=prompt_id,
                interrogative_type=kind,
                question=question,
                raw_event=dict(event),
            )
        context = event.get("permission_tool_call")
        if not isinstance(context, dict):
            return UnknownEvent("interrogative", dict(event))
        tool_use_id = context.get("tool_use_id")
        tool_name = context.get("tool_name")
        if not isinstance(tool_use_id, str) or not isinstance(tool_name, str):
            return UnknownEvent("interrogative", dict(event))
        candidate = event.get("permission_candidate_rule")
        normalized_candidate = candidate if isinstance(candidate, dict) else None
        return PermissionRequested(
            interrogative_id=interrogative_id,
            prompt_id=prompt_id,
            question=question,
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            tool_input=context.get("input"),
            candidate_rule=normalized_candidate,
            raw_event=dict(event),
        )

    @staticmethod
    def _ask_user_question(
        event: dict[str, Any],
    ) -> AskUserQuestions | UnknownEvent:
        interrogative_id = event.get("interrogative_id")
        prompt_id = event.get("prompt_id")
        payload = event.get("payload")
        if (
            not isinstance(interrogative_id, str)
            or not isinstance(prompt_id, str)
            or not isinstance(payload, dict)
        ):
            return UnknownEvent("ask_user_question", dict(event))
        questions = payload.get("questions")
        if not isinstance(questions, list):
            return UnknownEvent("ask_user_question", dict(event))
        normalized = tuple(
            question for question in questions if isinstance(question, dict)
        )
        if len(normalized) != len(questions):
            return UnknownEvent("ask_user_question", dict(event))
        return AskUserQuestions(
            interrogative_id=interrogative_id,
            prompt_id=prompt_id,
            questions=normalized,
            raw_event=dict(event),
        )

    @staticmethod
    def _message_start(event: dict[str, Any]) -> EventAction:
        prompt_id = event.get("prompt_id")
        if isinstance(prompt_id, str):
            return TurnStarted(prompt_id)
        return UnknownEvent("message_start", dict(event))

    @staticmethod
    def _message_complete(event: dict[str, Any]) -> EventAction:
        prompt_id = event.get("prompt_id")
        if isinstance(prompt_id, str):
            return TurnCompleted(prompt_id)
        return UnknownEvent("message_complete", dict(event))

    @staticmethod
    def _turn_cancelled(event: dict[str, Any]) -> TurnCancelled:
        reason = event.get("reason")
        return TurnCancelled(reason if isinstance(reason, str) else "unknown")

    @staticmethod
    def _model_error(event: dict[str, Any]) -> ModelFailed:
        return ModelFailed(event.get("error"))

    @staticmethod
    def _state_changed(event: dict[str, Any]) -> StateRefreshRequired:
        domains = event.get("domains")
        if not isinstance(domains, list):
            return StateRefreshRequired(())
        return StateRefreshRequired(
            tuple(item for item in domains if isinstance(item, str))
        )

    @staticmethod
    def _stream_discontinuity(
        event: dict[str, Any],
    ) -> ReconcileRequired:
        reason = event.get("reason")
        text = reason if isinstance(reason, str) else "stream discontinuity"
        return ReconcileRequired(text)


def _integer(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) else None

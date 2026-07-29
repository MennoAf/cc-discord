"""Normalize Polytoken tool events for Gosling without granting authority."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bridge.polytoken_events import ToolCompleted, ToolObserved

_TOOL_NAME_MAP = {
    "file_edit_search_replace": "Edit",
    "file_read": "Read",
    "file_write": "Write",
    "glob": "Glob",
    "grep": "Grep",
    "shell_exec": "Bash",
    "shell_monitor": "Bash",
    "web_fetch": "WebFetch",
    "web_search": "WebSearch",
}


@dataclass(frozen=True)
class GoslingToolEvent:
    """Harness-neutral observation passed to the Gosling adapter."""

    harness: str
    phase: str
    call_id: str
    tool_name: str
    tool_input: dict[str, Any]
    raw_tool_name: str
    raw_tool_input: object
    is_error: bool | None = None


def normalize_tool_event(
    event: ToolObserved | ToolCompleted,
) -> GoslingToolEvent:
    """Convert a Polytoken tool action without treating it as approval."""

    normalized_name = _TOOL_NAME_MAP.get(event.name, event.name)
    raw_input = event.tool_input
    normalized_input = dict(raw_input) if isinstance(raw_input, dict) else {}
    if (
        normalized_name in {"Edit", "Read", "Write"}
        and "file_path" not in normalized_input
        and isinstance(normalized_input.get("path"), str)
    ):
        normalized_input["file_path"] = normalized_input["path"]
    if (
        normalized_name == "Bash"
        and "command" not in normalized_input
        and isinstance(normalized_input.get("cmd"), str)
    ):
        normalized_input["command"] = normalized_input["cmd"]
    if (
        normalized_name == "WebSearch"
        and "query" not in normalized_input
        and isinstance(normalized_input.get("q"), str)
    ):
        normalized_input["query"] = normalized_input["q"]
    return GoslingToolEvent(
        harness="polytoken",
        phase="result" if isinstance(event, ToolCompleted) else "call",
        call_id=event.call_id,
        tool_name=normalized_name,
        tool_input=normalized_input,
        raw_tool_name=event.name,
        raw_tool_input=raw_input,
        is_error=event.is_error if isinstance(event, ToolCompleted) else None,
    )

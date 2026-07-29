"""Capability-based Polytoken contract validation.

Version strings are deliberately diagnostic only. Compatibility is determined
from the operations and event shapes Polytoken advertises at runtime.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


class PolytokenContractError(RuntimeError):
    """The advertised Polytoken contract cannot safely drive the bridge."""


_REQUIRED_OPERATIONS = frozenset(
    {
        "GET /events",
        "GET /health",
        "GET /history",
        "GET /state",
        "GET /version",
        "POST /facet",
        "POST /interrogative/{id}/respond",
        "POST /model",
        "POST /prompt",
        "POST /terminate",
        "POST /turn/cancel",
    }
)

_REQUIRED_AUTH_OPERATIONS = frozenset(
    {
        "GET /events",
        "GET /state",
        "POST /prompt",
    }
)

_REQUIRED_EVENT_TYPES = frozenset(
    {
        "ask_user_question",
        "content_block_delta",
        "content_block_start",
        "content_block_stop",
        "interrogative",
        "message_complete",
        "message_start",
        "model_error",
        "session_state_changed",
        "stream_discontinuity",
        "tool_call",
        "tool_result",
        "turn_cancelled",
    }
)


@dataclass(frozen=True)
class PolytokenContract:
    """Validated capabilities used by the Polytoken backend."""

    operations: frozenset[str]
    event_types: frozenset[str]
    authenticated_operations: frozenset[str]
    diagnostic_version: str | None = None

    @property
    def optional_controls(self) -> frozenset[str]:
        controls = {
            operation.removeprefix("POST /")
            for operation in self.operations
            if operation in {"POST /facet", "POST /model"}
        }
        return frozenset(controls)


@dataclass(frozen=True)
class ProbeResult:
    returncode: int
    stdout: str
    stderr: str


ProbeRunner = Callable[[list[str]], Awaitable[ProbeResult]]


async def probe_installed_contract(
    *,
    binary: str = "polytoken",
    runner: ProbeRunner | None = None,
) -> PolytokenContract:
    """Probe the installed CLI's live schemas and validate capabilities."""

    run = runner or _default_probe_runner
    version_result, openapi_result, events_result = await asyncio.gather(
        run([binary, "--version"]),
        run([binary, "openapi"]),
        run([binary, "event-schema"]),
    )
    _require_success("--version", version_result)
    _require_success("openapi", openapi_result)
    _require_success("event-schema", events_result)

    try:
        openapi = json.loads(openapi_result.stdout)
    except json.JSONDecodeError as exc:
        raise PolytokenContractError(
            "`polytoken openapi` returned invalid JSON"
        ) from exc
    try:
        event_schema = json.loads(events_result.stdout)
    except json.JSONDecodeError as exc:
        raise PolytokenContractError(
            "`polytoken event-schema` returned invalid JSON"
        ) from exc

    version = version_result.stdout.strip() or None
    return validate_contract(
        openapi,
        event_schema,
        diagnostic_version=version,
    )


async def _default_probe_runner(argv: list[str]) -> ProbeResult:
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise PolytokenContractError(
            f"cannot execute Polytoken CLI {argv[0]!r}: {exc}"
        ) from exc
    stdout, stderr = await process.communicate()
    return ProbeResult(
        returncode=process.returncode if process.returncode is not None else -1,
        stdout=stdout.decode("utf-8", errors="replace"),
        stderr=stderr.decode("utf-8", errors="replace"),
    )


def _require_success(command: str, result: ProbeResult) -> None:
    if result.returncode == 0:
        return
    detail = (result.stderr or result.stdout).strip()[:500]
    raise PolytokenContractError(
        f"`polytoken {command}` exited {result.returncode}: {detail}"
    )


def validate_contract(
    openapi: object,
    event_schema: object,
    *,
    diagnostic_version: str | None = None,
) -> PolytokenContract:
    """Validate structural capabilities without accepting/rejecting a version."""

    operations, authenticated = _parse_openapi(openapi)
    event_types = _parse_event_types(event_schema)

    missing_operations = sorted(_REQUIRED_OPERATIONS - operations)
    missing_events = sorted(_REQUIRED_EVENT_TYPES - event_types)
    missing_auth = sorted(_REQUIRED_AUTH_OPERATIONS - authenticated)
    failures: list[str] = []
    if missing_operations:
        failures.append("missing operations: " + ", ".join(missing_operations))
    if missing_events:
        failures.append("missing event types: " + ", ".join(missing_events))
    if missing_auth:
        failures.append(
            "required operations do not advertise bearer-auth failure: "
            + ", ".join(missing_auth)
        )
    if failures:
        raise PolytokenContractError("; ".join(failures))

    return PolytokenContract(
        operations=operations,
        event_types=event_types,
        authenticated_operations=authenticated,
        diagnostic_version=diagnostic_version,
    )


def _parse_openapi(document: object) -> tuple[frozenset[str], frozenset[str]]:
    if not isinstance(document, dict):
        raise PolytokenContractError("OpenAPI document must be an object")
    paths = document.get("paths")
    if not isinstance(paths, dict):
        raise PolytokenContractError("OpenAPI document has no paths object")

    operations: set[str] = set()
    authenticated: set[str] = set()
    for raw_path, path_item in paths.items():
        if not isinstance(raw_path, str) or not isinstance(path_item, dict):
            continue
        for raw_method, operation in path_item.items():
            if not isinstance(raw_method, str) or not isinstance(operation, dict):
                continue
            method = raw_method.upper()
            if method not in {"DELETE", "GET", "PATCH", "POST", "PUT"}:
                continue
            name = f"{method} {raw_path}"
            operations.add(name)
            responses = operation.get("responses")
            if isinstance(responses, dict) and (
                "401" in responses or 401 in responses
            ):
                authenticated.add(name)
    return frozenset(operations), frozenset(authenticated)


def _parse_event_types(document: object) -> frozenset[str]:
    if not isinstance(document, dict):
        raise PolytokenContractError("event schema must be an object")
    variants = document.get("oneOf")
    if not isinstance(variants, list):
        raise PolytokenContractError("event schema has no oneOf variants")

    event_types: set[str] = set()
    for variant in variants:
        if not isinstance(variant, dict):
            continue
        properties = variant.get("properties")
        if not isinstance(properties, dict):
            continue
        type_schema = properties.get("type")
        if not isinstance(type_schema, dict):
            continue
        discriminator = type_schema.get("const")
        if isinstance(discriminator, str) and discriminator:
            event_types.add(discriminator)
    return frozenset(event_types)

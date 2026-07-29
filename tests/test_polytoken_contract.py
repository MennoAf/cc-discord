from __future__ import annotations

import copy

import pytest

from bridge.polytoken_contract import (
    ProbeResult,
    PolytokenContractError,
    probe_installed_contract,
    validate_contract,
)


REQUIRED_OPERATIONS = {
    "/events": ["get"],
    "/health": ["get"],
    "/history": ["get"],
    "/state": ["get"],
    "/version": ["get"],
    "/facet": ["post"],
    "/interrogative/{id}/respond": ["post"],
    "/model": ["post"],
    "/prompt": ["post"],
    "/terminate": ["post"],
    "/turn/cancel": ["post"],
}

REQUIRED_EVENTS = {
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


def openapi_fixture() -> dict:
    paths = {}
    for path, methods in REQUIRED_OPERATIONS.items():
        paths[path] = {}
        for method in methods:
            responses = {"200": {"description": "ok"}}
            if f"{method.upper()} {path}" in {
                "GET /events",
                "GET /state",
                "POST /prompt",
            }:
                responses["401"] = {"description": "Bearer required"}
            paths[path][method] = {"responses": responses}
    return {"openapi": "3.1.0", "paths": paths}


def event_schema_fixture() -> dict:
    return {
        "oneOf": [
            {
                "type": "object",
                "properties": {"type": {"const": event_type}},
            }
            for event_type in sorted(REQUIRED_EVENTS)
        ]
    }


def test_future_version_is_diagnostic_only() -> None:
    contract = validate_contract(
        openapi_fixture(),
        event_schema_fixture(),
        diagnostic_version="999.42.0-auto",
    )
    assert contract.diagnostic_version == "999.42.0-auto"
    assert "POST /prompt" in contract.operations
    assert "tool_call" in contract.event_types


def test_missing_required_operation_fails_clearly() -> None:
    openapi = openapi_fixture()
    del openapi["paths"]["/prompt"]
    with pytest.raises(PolytokenContractError, match=r"POST /prompt"):
        validate_contract(openapi, event_schema_fixture())


def test_missing_required_event_fails_clearly() -> None:
    schema = event_schema_fixture()
    schema["oneOf"] = [
        variant
        for variant in schema["oneOf"]
        if variant["properties"]["type"]["const"] != "tool_result"
    ]
    with pytest.raises(PolytokenContractError, match="tool_result"):
        validate_contract(openapi_fixture(), schema)


def test_auth_is_probed_per_required_operation() -> None:
    openapi = copy.deepcopy(openapi_fixture())
    del openapi["paths"]["/events"]["get"]["responses"]["401"]
    with pytest.raises(PolytokenContractError, match=r"GET /events"):
        validate_contract(openapi, event_schema_fixture())


@pytest.mark.parametrize("openapi", [None, [], {"paths": []}])
def test_malformed_openapi_fails_closed(openapi: object) -> None:
    with pytest.raises(PolytokenContractError):
        validate_contract(openapi, event_schema_fixture())


@pytest.mark.asyncio
async def test_probe_uses_capabilities_not_reported_version() -> None:
    responses = {
        ("polytoken", "--version"): ProbeResult(
            0, "polytoken 2035.100.9\n", ""
        ),
        ("polytoken", "openapi"): ProbeResult(
            0, __import__("json").dumps(openapi_fixture()), ""
        ),
        ("polytoken", "event-schema"): ProbeResult(
            0, __import__("json").dumps(event_schema_fixture()), ""
        ),
    }

    async def runner(argv: list[str]) -> ProbeResult:
        return responses[tuple(argv)]

    contract = await probe_installed_contract(runner=runner)
    assert contract.diagnostic_version == "polytoken 2035.100.9"


@pytest.mark.asyncio
async def test_probe_rejects_malformed_schema_output() -> None:
    async def runner(argv: list[str]) -> ProbeResult:
        if argv[-1] == "--version":
            return ProbeResult(0, "polytoken 1.0", "")
        return ProbeResult(0, "not-json", "")

    with pytest.raises(PolytokenContractError, match="invalid JSON"):
        await probe_installed_contract(runner=runner)

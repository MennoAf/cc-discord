from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest
from aiohttp import test_utils, web

from bridge.polytoken_client import (
    DaemonCredential,
    PolytokenAuthenticationError,
    PolytokenClient,
    PolytokenClientError,
    PolytokenConnectionRefused,
)


def test_credential_load_and_repr_redact_token(tmp_path: Path) -> None:
    path = tmp_path / "credential.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "polytoken-daemon-credential",
                "token": "super-secret",
            }
        )
    )
    credential = DaemonCredential.load(path)
    assert credential.token == "super-secret"
    assert "super-secret" not in repr(credential)
    assert "<redacted>" in repr(credential)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"version": 1, "kind": "polytoken-daemon-credential"},
        {"version": True, "kind": "polytoken-daemon-credential", "token": "x"},
        {"version": 2, "kind": "polytoken-daemon-credential", "token": "x"},
        {"version": 1, "kind": "bearer", "token": "x"},
    ],
)
def test_credential_malformed_fails_closed(
    tmp_path: Path,
    payload: object,
) -> None:
    path = tmp_path / "credential.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(PolytokenAuthenticationError):
        DaemonCredential.load(path)


@pytest.mark.asyncio
async def test_prompt_sends_bearer_and_normalizes_references() -> None:
    observed: dict[str, object] = {}

    async def prompt(request: web.Request) -> web.Response:
        observed["authorization"] = request.headers.get("Authorization")
        observed["body"] = await request.json()
        return web.json_response(
            {
                "prompt_id": "p-1",
                "session_id": "s-1",
                "resolved_references": [{"path": "/x"}, "drift"],
            },
            status=202,
        )

    app = web.Application()
    app.router.add_post("/prompt", prompt)
    async with test_utils.TestServer(app) as server:
        client = PolytokenClient(
            server.port,
            DaemonCredential("token-1", "bearer", 1),
        )
        try:
            accepted = await client.prompt("hello", max_tool_turns=3)
        finally:
            await client.close()

    assert observed == {
        "authorization": "Bearer token-1",
        "body": {"content": "hello", "max_tool_turns": 3},
    }
    assert accepted.prompt_id == "p-1"
    assert accepted.resolved_references == ({"path": "/x"},)


@pytest.mark.asyncio
async def test_unauthorized_response_is_typed_and_never_leaks_token() -> None:
    async def state(_request: web.Request) -> web.Response:
        return web.json_response(
            {"code": "unauthorized", "message": "bad credential"},
            status=401,
        )

    app = web.Application()
    app.router.add_get("/state", state)
    async with test_utils.TestServer(app) as server:
        client = PolytokenClient(
            server.port,
            DaemonCredential("do-not-leak", "bearer", 1),
        )
        try:
            with pytest.raises(PolytokenAuthenticationError) as caught:
                await client.state()
        finally:
            await client.close()

    assert caught.value.status == 401
    assert caught.value.code == "unauthorized"
    assert "do-not-leak" not in str(caught.value)


@pytest.mark.asyncio
async def test_non_object_state_fails_contract() -> None:
    async def state(_request: web.Request) -> web.Response:
        return web.json_response([])

    app = web.Application()
    app.router.add_get("/state", state)
    async with test_utils.TestServer(app) as server:
        client = PolytokenClient(
            server.port,
            DaemonCredential("token", "bearer", 1),
        )
        try:
            with pytest.raises(PolytokenClientError, match="non-object"):
                await client.state()
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_connection_refusal_has_a_recoverable_error_type() -> None:
    reserved = socket.socket()
    reserved.bind(("127.0.0.1", 0))
    port = reserved.getsockname()[1]
    reserved.close()

    client = PolytokenClient(
        port,
        DaemonCredential("token", "bearer", 1),
    )
    try:
        with pytest.raises(PolytokenConnectionRefused):
            await client.prompt("hello")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_events_resume_and_preserve_unknown_future_event() -> None:
    observed_last_event_id: list[str | None] = []

    async def events(request: web.Request) -> web.StreamResponse:
        observed_last_event_id.append(request.headers.get("Last-Event-ID"))
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream"}
        )
        await response.prepare(request)
        await response.write(b"data: not-json\n\n")
        await response.write(
            b'data: {"seq":8,"session_id":"s-1","event":'
            b'{"type":"future_event","new_field":{"x":1}}}\n\n'
        )
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_get("/events", events)
    async with test_utils.TestServer(app) as server:
        client = PolytokenClient(
            server.port,
            DaemonCredential("token", "bearer", 1),
        )
        try:
            received = [
                event async for event in client.events(after_sequence=7)
            ]
        finally:
            await client.close()

    assert observed_last_event_id == ["7"]
    assert len(received) == 1
    assert received[0].sequence == 8
    assert received[0].event_type == "future_event"
    assert received[0].payload["new_field"] == {"x": 1}

from __future__ import annotations

import socket
from dataclasses import dataclass
from pathlib import Path

import pytest
from aiohttp import test_utils, web

from bridge.backends import BackendSession, TaskBackend
from bridge.polytoken_backend import PolytokenBackend, PolytokenBackendError
from bridge.polytoken_contract import validate_contract
from bridge.polytoken_supervisor import PolytokenSessionRecord
from tests.test_polytoken_contract import (
    event_schema_fixture,
    openapi_fixture,
)


@dataclass
class FakeSupervisor:
    record: PolytokenSessionRecord
    registered: bool = True
    resume_calls: int = 0

    async def spawn(self, _cwd: str) -> PolytokenSessionRecord:
        return self.record

    async def resume(
        self,
        _session: BackendSession,
        *,
        force: bool = False,
    ) -> PolytokenSessionRecord:
        self.resume_calls += 1
        self.registered = True
        return self.record

    async def find_session(
        self,
        session_id: str,
    ) -> PolytokenSessionRecord | None:
        return (
            self.record
            if self.registered and session_id == self.record.session_id
            else None
        )

    async def kill(self, _session_id: str) -> bool:
        return True


def backend(
    tmp_path: Path,
    supervisor: FakeSupervisor | None = None,
) -> PolytokenBackend:
    credential = tmp_path / "credential.json"
    credential.write_text(
        '{"version":1,"kind":"polytoken-daemon-credential",'
        '"token":"test-token"}'
    )
    record = PolytokenSessionRecord(
        session_id="s-1",
        port=4123,
        pid=91,
        project_path=str(tmp_path),
        credential_file_path=str(credential),
    )
    contract = validate_contract(openapi_fixture(), event_schema_fixture())
    return PolytokenBackend(
        contract,
        supervisor=supervisor or FakeSupervisor(record),  # type: ignore[arg-type]
    )


def test_backend_satisfies_provider_protocol(tmp_path: Path) -> None:
    instance = backend(tmp_path)
    assert isinstance(instance, TaskBackend)
    assert instance.capabilities.provider == "polytoken"


@pytest.mark.asyncio
async def test_spawn_returns_provider_neutral_session(tmp_path: Path) -> None:
    session = await backend(tmp_path).spawn(str(tmp_path))
    assert session.provider == "polytoken"
    assert session.session_id == "s-1"
    assert session.endpoint == "http://127.0.0.1:4123"


@pytest.mark.asyncio
async def test_rejects_wrong_provider_session(tmp_path: Path) -> None:
    instance = backend(tmp_path)
    with pytest.raises(PolytokenBackendError, match="claude"):
        await instance.resume(
            BackendSession(
                provider="claude",
                session_id="s-1",
                cwd=str(tmp_path),
            )
        )


@pytest.mark.asyncio
async def test_kill_uses_authenticated_daemon_termination(tmp_path: Path) -> None:
    instance = backend(tmp_path)

    class FakeClient:
        def __init__(self) -> None:
            self.terminated = False
            self.closed = False

        async def terminate(self) -> None:
            self.terminated = True

        async def close(self) -> None:
            self.closed = True

    client = FakeClient()
    instance._clients["s-1"] = client  # type: ignore[assignment]
    await instance.kill(
        BackendSession(
            provider="polytoken",
            session_id="s-1",
            cwd=str(tmp_path),
        )
    )

    assert client.terminated is True
    assert client.closed is True


@pytest.mark.asyncio
async def test_prompt_resumes_unregistered_session_and_retries_once(
    tmp_path: Path,
) -> None:
    observed: list[dict[str, object]] = []
    credential = tmp_path / "credential.json"
    credential.write_text(
        '{"version":1,"kind":"polytoken-daemon-credential",'
        '"token":"test-token"}'
    )

    async def prompt(request: web.Request) -> web.Response:
        observed.append(await request.json())
        return web.json_response(
            {"prompt_id": "p-1", "session_id": "s-1"},
            status=202,
        )

    app = web.Application()
    app.router.add_post("/prompt", prompt)
    async with test_utils.TestServer(app) as server:
        record = PolytokenSessionRecord(
            session_id="s-1",
            port=server.port,
            pid=92,
            project_path=str(tmp_path),
            credential_file_path=str(credential),
        )
        supervisor = FakeSupervisor(record, registered=False)
        instance = backend(tmp_path, supervisor)
        reserved = socket.socket()
        reserved.bind(("127.0.0.1", 0))
        dead_port = reserved.getsockname()[1]
        reserved.close()
        session = BackendSession(
            provider="polytoken",
            session_id="s-1",
            cwd=str(tmp_path),
            endpoint=f"http://127.0.0.1:{dead_port}",
            credential_file=str(credential),
        )

        prompt_id = await instance.prompt(session, "hello")
        await instance.close()

    assert prompt_id == "p-1"
    assert observed == [{"content": "hello"}]
    assert supervisor.resume_calls == 1


@pytest.mark.asyncio
async def test_events_resume_stale_endpoint_and_continue_from_last_sequence(
    tmp_path: Path,
) -> None:
    observed_last_event_ids: list[str | None] = []

    async def events(request: web.Request) -> web.StreamResponse:
        observed_last_event_ids.append(request.headers.get("Last-Event-ID"))
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream"}
        )
        await response.prepare(request)
        await response.write(
            b'data: {"seq":8,"session_id":"s-1","event":'
            b'{"type":"future_event"}}\n\n'
        )
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_get("/events", events)
    credential = tmp_path / "credential.json"
    credential.write_text(
        '{"version":1,"kind":"polytoken-daemon-credential",'
        '"token":"test-token"}'
    )
    async with test_utils.TestServer(app) as server:
        record = PolytokenSessionRecord(
            session_id="s-1",
            port=server.port,
            pid=92,
            project_path=str(tmp_path),
            credential_file_path=str(credential),
        )
        supervisor = FakeSupervisor(record, registered=False)
        instance = backend(tmp_path, supervisor)
        reserved = socket.socket()
        reserved.bind(("127.0.0.1", 0))
        dead_port = reserved.getsockname()[1]
        reserved.close()
        session = BackendSession(
            provider="polytoken",
            session_id="s-1",
            cwd=str(tmp_path),
            endpoint=f"http://127.0.0.1:{dead_port}",
            credential_file=str(credential),
        )

        received = [event async for event in instance.events(session, after_sequence=7)]
        await instance.close()

    assert [event.sequence for event in received] == [8]
    assert observed_last_event_ids == ["7"]
    assert supervisor.resume_calls == 1

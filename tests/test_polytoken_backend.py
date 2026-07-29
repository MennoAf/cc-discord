from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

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

    async def spawn(self, _cwd: str) -> PolytokenSessionRecord:
        return self.record

    async def resume(
        self,
        _session: BackendSession,
    ) -> PolytokenSessionRecord:
        return self.record

    async def find_session(
        self,
        session_id: str,
    ) -> PolytokenSessionRecord | None:
        return self.record if session_id == self.record.session_id else None

    async def kill(self, _session_id: str) -> bool:
        return True


def backend(tmp_path: Path) -> PolytokenBackend:
    credential = tmp_path / "credential.json"
    credential.write_text(
        '{"version":1,"kind":"bearer","token":"test-token"}'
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
        supervisor=FakeSupervisor(record),  # type: ignore[arg-type]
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

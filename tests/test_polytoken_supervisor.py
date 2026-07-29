from __future__ import annotations

from collections import deque
from pathlib import Path

import pytest

from bridge.polytoken_supervisor import (
    CommandResult,
    PolytokenSupervisor,
    PolytokenSupervisorError,
    parse_session_registry,
)


def session_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "session_id": "s-1",
        "port": 4123,
        "pid": 91,
        "project_path": "/project",
        "credential_file_path": "/sessions/s-1/credential.json",
        "started_at": "2026-07-29T00:00:00Z",
        "model": "provider/model",
        "parent_session_id": None,
        "session_title": None,
    }
    row.update(overrides)
    return row


def test_registry_parser_accepts_nullable_optional_fields() -> None:
    records = parse_session_registry([session_row()])
    assert len(records) == 1
    assert records[0].session_id == "s-1"
    assert records[0].parent_session_id is None
    assert records[0].as_backend_session().credential_file.endswith(
        "credential.json"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        [None],
        [session_row(port="4123")],
        [session_row(credential_file_path=None)],
    ],
)
def test_registry_parser_fails_closed_on_shape_drift(payload: object) -> None:
    with pytest.raises(PolytokenSupervisorError):
        parse_session_registry(payload)


@pytest.mark.asyncio
async def test_spawn_resolves_credential_from_structured_registry(
    tmp_path: Path,
) -> None:
    results = deque(
        [
            CommandResult(0, "session_id=s-1 port=4123\n", ""),
            CommandResult(
                0,
                (
                    '[{"session_id":"s-1","port":4123,"pid":91,'
                    f'"project_path":"{tmp_path}",'
                    '"credential_file_path":"/sessions/s-1/credential.json"}]'
                ),
                "",
            ),
        ]
    )
    calls: list[tuple[list[str], str | None]] = []

    async def runner(argv: list[str], cwd: str | None) -> CommandResult:
        calls.append((argv, cwd))
        return results.popleft()

    supervisor = PolytokenSupervisor(runner=runner)
    session = await supervisor.spawn(str(tmp_path))

    assert session.session_id == "s-1"
    assert session.credential_file_path.endswith("credential.json")
    assert calls == [
        (["polytoken", "new", "--no-attach"], str(tmp_path)),
        (["polytoken", "sessions", "--format", "json"], None),
    ]


@pytest.mark.asyncio
async def test_spawn_rejects_port_mismatch(tmp_path: Path) -> None:
    results = deque(
        [
            CommandResult(0, "session_id=s-1 port=4123\n", ""),
            CommandResult(
                0,
                (
                    '[{"session_id":"s-1","port":9999,"pid":91,'
                    f'"project_path":"{tmp_path}",'
                    '"credential_file_path":"/sessions/s-1/credential.json"}]'
                ),
                "",
            ),
        ]
    )

    async def runner(_argv: list[str], _cwd: str | None) -> CommandResult:
        return results.popleft()

    with pytest.raises(PolytokenSupervisorError, match="port"):
        await PolytokenSupervisor(runner=runner).spawn(str(tmp_path))

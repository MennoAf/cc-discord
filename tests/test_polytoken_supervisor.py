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
from bridge.backends import BackendSession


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


@pytest.mark.asyncio
async def test_resume_launches_headless_daemon_and_rediscovers(
    tmp_path: Path,
) -> None:
    credential = tmp_path / "credential.json"
    credential.write_text("{}")
    results = deque(
        [
            CommandResult(0, "[]", ""),
            CommandResult(
                0,
                (
                    '[{"session_id":"s-1","port":4123,"pid":91,'
                    f'"project_path":"{tmp_path}",'
                    f'"credential_file_path":"{credential}"}}]'
                ),
                "",
            ),
        ]
    )
    launched: list[list[str]] = []

    async def runner(_argv: list[str], _cwd: str | None) -> CommandResult:
        return results.popleft()

    class Process:
        def terminate(self) -> None:
            raise AssertionError("successful resume must not terminate")

        async def wait(self) -> int:
            return 0

    async def launcher(argv: list[str]) -> Process:
        launched.append(argv)
        return Process()

    supervisor = PolytokenSupervisor(
        runner=runner,
        launcher=launcher,
        global_config_dir="/config",
    )
    record = await supervisor.resume(
        BackendSession(
            provider="polytoken",
            session_id="s-1",
            cwd=str(tmp_path),
            credential_file=str(credential),
        )
    )
    assert record.port == 4123
    assert launched == [
        [
            "polytoken",
            "daemon",
            "--resume",
            "--session-id",
            "s-1",
            "--project-dir",
            str(tmp_path),
            "--credential-file",
            str(credential),
            "--global-config-dir",
            "/config",
        ]
    ]


@pytest.mark.asyncio
async def test_kill_targets_only_registry_pid() -> None:
    killed: list[tuple[int, int]] = []

    async def runner(_argv: list[str], _cwd: str | None) -> CommandResult:
        return CommandResult(
            0,
            (
                '[{"session_id":"s-1","port":4123,"pid":91,'
                '"project_path":"/project",'
                '"credential_file_path":"/sessions/s-1/credential.json"}]'
            ),
            "",
        )

    supervisor = PolytokenSupervisor(
        runner=runner,
        killer=lambda pid, sig: killed.append((pid, sig)),
    )
    assert await supervisor.kill("s-1") is True
    assert killed and killed[0][0] == 91

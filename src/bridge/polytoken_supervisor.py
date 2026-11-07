"""Polytoken process and structured session-registry supervision."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from bridge.backends import BackendError, BackendSession

logger = logging.getLogger(__name__)

_SPAWN_PATTERN = re.compile(
    r"\bsession_id=(?P<session_id>\S+)\s+port=(?P<port>\d+)\b"
)
_CREDENTIAL_KIND = "polytoken-daemon-credential"


class PolytokenSupervisorError(BackendError):
    """A Polytoken CLI process or registry contract failed."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class PolytokenSessionRecord:
    session_id: str
    port: int
    pid: int
    project_path: str
    credential_file_path: str
    started_at: str | None = None
    model: str | None = None
    parent_session_id: str | None = None
    session_title: str | None = None

    def as_backend_session(self) -> BackendSession:
        return BackendSession(
            provider="polytoken",
            session_id=self.session_id,
            cwd=self.project_path,
            endpoint=f"http://127.0.0.1:{self.port}",
            credential_file=self.credential_file_path,
        )


Runner = Callable[[list[str], str | None], Awaitable[CommandResult]]


class ProcessHandle(Protocol):
    @property
    def returncode(self) -> int | None: ...

    def terminate(self) -> None: ...

    async def wait(self) -> int: ...


Launcher = Callable[[list[str]], Awaitable[ProcessHandle]]


async def _default_runner(argv: list[str], cwd: str | None) -> CommandResult:
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    return CommandResult(
        returncode=process.returncode if process.returncode is not None else -1,
        stdout=stdout.decode("utf-8", errors="replace"),
        stderr=stderr.decode("utf-8", errors="replace"),
    )


class _DaemonProcess:
    """Drain daemon stderr continuously while retaining only its last 4 KiB."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process
        self._stderr_tail = b""
        self._stderr_task = asyncio.create_task(
            self._drain_stderr(), name=f"polytoken-stderr-{process.pid}",
        )

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    @property
    def stderr_tail(self) -> str:
        return self._stderr_tail.decode("utf-8", errors="replace").strip()

    async def _drain_stderr(self) -> None:
        assert self._process.stderr is not None
        while chunk := await self._process.stderr.read(4096):
            self._stderr_tail = (self._stderr_tail + chunk)[-4096:]

    def terminate(self) -> None:
        self._process.terminate()

    async def wait(self) -> int:
        returncode = await self._process.wait()
        await self._stderr_task
        return returncode


async def _default_launcher(argv: list[str]) -> ProcessHandle:
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    return _DaemonProcess(process)


class PolytokenSupervisor:
    """Spawn sessions and discover credentials through structured CLI output."""

    def __init__(
        self,
        *,
        binary: str = "polytoken",
        runner: Runner | None = None,
        launcher: Launcher | None = None,
        global_config_dir: str | None = None,
        discovery_timeout_seconds: float = 20.0,
        discovery_interval_seconds: float = 0.25,
    ) -> None:
        self._binary = binary
        self._runner = runner or _default_runner
        self._launcher = launcher or _default_launcher
        self._global_config_dir = (
            global_config_dir
            or str(Path.home() / ".config" / "polytoken")
        )
        self._discovery_timeout = discovery_timeout_seconds
        self._discovery_interval = discovery_interval_seconds

    async def list_sessions(self) -> list[PolytokenSessionRecord]:
        result = await self._runner(
            [self._binary, "sessions", "--format", "json"],
            None,
        )
        if result.returncode != 0:
            error = (result.stderr or result.stdout).strip()[:500]
            raise PolytokenSupervisorError(
                f"`polytoken sessions --format json` exited "
                f"{result.returncode}: {error}"
            )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise PolytokenSupervisorError(
                "`polytoken sessions --format json` returned invalid JSON"
            ) from exc
        return parse_session_registry(payload)

    async def find_session(
        self,
        session_id: str,
    ) -> PolytokenSessionRecord | None:
        for record in await self.list_sessions():
            if record.session_id == session_id:
                return record
        return None

    async def spawn(self, cwd: str) -> PolytokenSessionRecord:
        if not Path(cwd).is_dir():
            raise PolytokenSupervisorError(f"cwd does not exist: {cwd}")
        result = await self._runner(
            [self._binary, "new", "--no-attach"],
            cwd,
        )
        if result.returncode != 0:
            error = (result.stderr or result.stdout).strip()[:500]
            raise PolytokenSupervisorError(
                f"`polytoken new --no-attach` exited {result.returncode}: {error}"
            )
        match = _SPAWN_PATTERN.search(result.stdout)
        if match is None:
            raise PolytokenSupervisorError(
                "`polytoken new --no-attach` omitted session_id/port"
            )
        session_id = match.group("session_id")
        expected_port = int(match.group("port"))

        deadline = asyncio.get_running_loop().time() + self._discovery_timeout
        while True:
            record = await self.find_session(session_id)
            if record is not None:
                if record.port != expected_port:
                    raise PolytokenSupervisorError(
                        f"spawned session {session_id} reported port "
                        f"{expected_port}, registry reported {record.port}"
                    )
                return record
            if asyncio.get_running_loop().time() >= deadline:
                raise PolytokenSupervisorError(
                    f"spawned session {session_id} did not appear in the "
                    "structured registry"
                )
            await asyncio.sleep(self._discovery_interval)

    async def resume(
        self,
        session: BackendSession,
        *,
        force: bool = False,
    ) -> PolytokenSessionRecord:
        """Resume a stopped daemon without attaching a TUI."""

        live = await self.find_session(session.session_id)
        if live is not None and not force:
            return live
        if not session.credential_file:
            raise PolytokenSupervisorError(
                f"session {session.session_id} has no credential file"
            )
        credential_path = Path(session.credential_file)
        if not credential_path.is_file():
            if not (credential_path.parent / "log.jsonl").is_file():
                raise PolytokenSupervisorError(
                    f"cannot recreate credential: session {session.session_id} "
                    "has no saved history beside its credential"
                )
            _create_daemon_credential(credential_path)
        if not Path(session.cwd).is_dir():
            raise PolytokenSupervisorError(
                f"session cwd is missing: {session.cwd}"
            )

        process = await self._launcher(
            [
                self._binary,
                "daemon",
                "--harness-type",
                "discord",
                "--resume",
                "--session-id",
                session.session_id,
                "--project-dir",
                session.cwd,
                "--credential-file",
                session.credential_file,
                "--global-config-dir",
                self._global_config_dir,
            ]
        )
        deadline = asyncio.get_running_loop().time() + self._discovery_timeout
        while True:
            record = await self.find_session(session.session_id)
            if record is not None and (live is None or record != live):
                return record
            if process.returncode is not None:
                returncode = await process.wait()
                # Injected launchers may omit optional stderr diagnostics.
                error = getattr(process, "stderr_tail", "")
                raise PolytokenSupervisorError(
                    f"resumed session {session.session_id} process exited "
                    f"with code {returncode} before appearing in the registry"
                    + (f": {error}" if error else "")
                )
            if asyncio.get_running_loop().time() >= deadline:
                try:
                    process.terminate()
                except ProcessLookupError:
                    returncode = await process.wait()
                    error = getattr(process, "stderr_tail", "")
                    raise PolytokenSupervisorError(
                        f"resumed session {session.session_id} process exited "
                        f"with code {returncode} before appearing in the registry"
                        + (f": {error}" if error else "")
                    ) from None
                await process.wait()
                raise PolytokenSupervisorError(
                    f"resumed session {session.session_id} did not appear "
                    "in the structured registry; terminated launched process"
                )
            await asyncio.sleep(self._discovery_interval)


def _create_daemon_credential(path: Path) -> None:
    """Create a private credential when Polytoken's saved file is missing."""

    payload = {
        "version": 1,
        "kind": _CREDENTIAL_KIND,
        "token": secrets.token_urlsafe(32),
    }
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        return
    except OSError as exc:
        raise PolytokenSupervisorError(
            f"cannot create session credential file {path}: {exc.strerror}"
        ) from exc

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as credential_file:
            json.dump(payload, credential_file)
            credential_file.write("\n")
            credential_file.flush()
            os.fsync(credential_file.fileno())
    except OSError as exc:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("failed to remove incomplete Polytoken credential")
        raise PolytokenSupervisorError(
            f"cannot write session credential file {path}: {exc.strerror}"
        ) from exc

def parse_session_registry(payload: object) -> list[PolytokenSessionRecord]:
    """Validate `polytoken sessions --format json` at the process boundary."""

    if not isinstance(payload, list):
        raise PolytokenSupervisorError("Polytoken session registry must be a list")
    records: list[PolytokenSessionRecord] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise PolytokenSupervisorError(
                f"Polytoken session registry row {index} must be an object"
            )
        session_id = _required_string(item, "session_id", index)
        project_path = _required_string(item, "project_path", index)
        credential_file = _required_string(
            item,
            "credential_file_path",
            index,
        )
        port = _required_integer(item, "port", index)
        pid = _required_integer(item, "pid", index)
        records.append(
            PolytokenSessionRecord(
                session_id=session_id,
                port=port,
                pid=pid,
                project_path=project_path,
                credential_file_path=credential_file,
                started_at=_optional_string(item.get("started_at")),
                model=_optional_string(item.get("model")),
                parent_session_id=_optional_string(
                    item.get("parent_session_id")
                ),
                session_title=_optional_string(item.get("session_title")),
            )
        )
    return records


def _required_string(item: dict[str, object], key: str, index: int) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value:
        raise PolytokenSupervisorError(
            f"Polytoken session registry row {index} has invalid {key}"
        )
    return value


def _required_integer(item: dict[str, object], key: str, index: int) -> int:
    value = item.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise PolytokenSupervisorError(
            f"Polytoken session registry row {index} has invalid {key}"
        )
    return value


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None

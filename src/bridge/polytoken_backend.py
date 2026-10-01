"""TaskBackend implementation for capability-compatible Polytoken daemons."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TypeVar
from pathlib import Path
from urllib.parse import urlparse

from bridge.backends import (
    BackendError,
    BackendCapabilities,
    BackendEvent,
    BackendSession,
    TaskBackend,
)
from bridge.polytoken_client import (
    DaemonCredential,
    PolytokenClient,
    PolytokenConnectionRefused,
    PolytokenClientError,
)
from bridge.polytoken_contract import (
    PolytokenContract,
    probe_installed_contract,
)
from bridge.polytoken_supervisor import (
    PolytokenSessionRecord,
    PolytokenSupervisor,
)


class PolytokenBackendError(BackendError):
    """The Polytoken backend could not fulfill a task operation."""


_ResultT = TypeVar("_ResultT")


class PolytokenBackend(TaskBackend):
    """Provider adapter built from runtime-discovered capabilities."""

    def __init__(
        self,
        contract: PolytokenContract,
        *,
        supervisor: PolytokenSupervisor | None = None,
    ) -> None:
        self._contract = contract
        self._supervisor = supervisor or PolytokenSupervisor()
        self._clients: dict[str, PolytokenClient] = {}
        self._recovery_lock = asyncio.Lock()
        self._session_listener: Callable[[BackendSession], Awaitable[None]] | None = None

    def bind_session_updates(
        self, listener: Callable[[BackendSession], Awaitable[None]],
    ) -> None:
        """Persist refreshed connection metadata in the owning task registry."""
        self._session_listener = listener

    async def _session_updated(self, session: BackendSession) -> None:
        if self._session_listener is not None:
            await self._session_listener(session)

    @classmethod
    async def create(
        cls,
        *,
        binary: str = "polytoken",
        supervisor: PolytokenSupervisor | None = None,
    ) -> "PolytokenBackend":
        contract = await probe_installed_contract(binary=binary)
        return cls(contract, supervisor=supervisor)

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            provider="polytoken",
            version=self._contract.diagnostic_version,
            operations=self._contract.operations,
            event_types=self._contract.event_types,
            optional_controls=self._contract.optional_controls,
        )

    async def spawn(self, cwd: str) -> BackendSession:
        record = await self._supervisor.spawn(cwd)
        return record.as_backend_session()

    async def resume(self, session: BackendSession) -> BackendSession:
        self._require_provider(session)
        async with self._recovery_lock:
            record = await self._supervisor.find_session(session.session_id)
            if record is not None:
                probe = PolytokenClient(
                    record.port,
                    DaemonCredential.load(record.credential_file_path),
                )
                keep_probe = False
                try:
                    try:
                        healthy = await probe.health()
                    except PolytokenConnectionRefused:
                        healthy = False
                    else:
                        if not healthy:
                            raise PolytokenBackendError(
                                f"live session {session.session_id} failed health; "
                                "refusing to launch a duplicate daemon"
                            )
                    if healthy:
                        await self._drop_client(session.session_id)
                        self._clients[session.session_id] = probe
                        keep_probe = True
                        await self._session_updated(record.as_backend_session())
                        return record.as_backend_session()
                finally:
                    if not keep_probe:
                        await probe.close()
                record = await self._supervisor.resume(session, force=True)
            else:
                record = await self._supervisor.resume(session)
            await self._drop_client(session.session_id)
            await self._session_updated(record.as_backend_session())
            return record.as_backend_session()

    async def prompt(self, session: BackendSession, content: str) -> str:
        accepted = await self._with_recovery(
            session,
            lambda client: client.prompt(content),
        )
        return accepted.prompt_id

    async def events(
        self,
        session: BackendSession,
        *,
        after_sequence: int | None = None,
    ) -> AsyncIterator[BackendEvent]:
        current_session = session
        last_sequence = after_sequence
        while True:
            client = await self._client(current_session)
            try:
                async for event in client.events(after_sequence=last_sequence):
                    if event.sequence is not None:
                        last_sequence = event.sequence
                    yield event
                return
            except PolytokenConnectionRefused:
                current_session = await self.resume(current_session)

    async def state(self, session: BackendSession) -> dict:
        return await self._with_recovery(session, lambda client: client.state(), read_only=True)

    async def history(self, session: BackendSession) -> dict:
        return await self._with_recovery(session, lambda client: client.history(), read_only=True)

    async def stop(self, session: BackendSession) -> bool:
        self._require_provider(session)
        try:
            await (await self._client(session, recover_missing=False)).terminate()
        except PolytokenClientError as exc:
            if exc.status is None:
                return False
            raise
        finally:
            await self._drop_client(session.session_id)
        return True

    async def kill(self, session: BackendSession) -> None:
        """Terminate through the authenticated daemon endpoint.

        The structured session registry includes a PID, but a stale row can
        refer to a PID the OS has since reused. Authentication binds this
        request to the intended daemon and is therefore the safe hard-stop
        boundary. If the daemon is unreachable we surface the failure instead
        of signalling an unverified process.
        """

        self._require_provider(session)
        try:
            await (await self._client(session, recover_missing=False)).terminate()
        finally:
            await self._drop_client(session.session_id)

    async def set_model(
        self,
        session: BackendSession,
        model: str,
        *,
        effort: str | None = None,
    ) -> None:
        await self._with_recovery(
            session,
            lambda client: client.set_model(model, effort=effort),
        )

    async def set_facet(self, session: BackendSession, facet: str) -> None:
        await self._with_recovery(
            session,
            lambda client: client.set_facet(facet),
        )

    async def set_effort(
        self,
        session: BackendSession,
        effort: str,
    ) -> None:
        state = await self.state(session)
        active_model = state.get("active_model")
        if not isinstance(active_model, str) or not active_model:
            raise PolytokenBackendError(
                "Polytoken state has no active_model; cannot change effort "
                "without guessing a model"
            )
        await self.set_model(session, active_model, effort=effort)

    async def respond_interrogative(
        self,
        session: BackendSession,
        interrogative_id: str,
        response: dict,
    ) -> None:
        await self._with_recovery(
            session,
            lambda client: client.respond_interrogative(
                interrogative_id,
                response,
            ),
        )

    async def close(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            await client.close()

    async def _client(
        self, session: BackendSession, *, recover_missing: bool = True,
    ) -> PolytokenClient:
        self._require_provider(session)
        existing = self._clients.get(session.session_id)
        if existing is not None and (
            not recover_missing
            or (session.credential_file and Path(session.credential_file).is_file())
        ):
            return existing
        if existing is not None:
            await self._drop_client(session.session_id)
        record = await self._resolve_record(session, recover_missing=recover_missing)
        credential = DaemonCredential.load(record.credential_file_path)
        client = PolytokenClient(record.port, credential)
        self._clients[session.session_id] = client
        await self._session_updated(record.as_backend_session())
        return client

    async def _with_recovery(
        self,
        session: BackendSession,
        operation: Callable[[PolytokenClient], Awaitable[_ResultT]],
        *,
        read_only: bool = False,
    ) -> _ResultT:
        try:
            return await operation(await self._client(session))
        except PolytokenConnectionRefused:
            resumed = await self.resume(session)
            return await operation(await self._client(resumed))
        except PolytokenClientError as exc:
            # A pooled socket can disconnect instead of refusing a connect.
            # Retry read-only requests only after confirming the daemon is gone.
            # A prompt may already have been accepted: never replay that POST.
            if (
                not read_only or exc.status is not None
                or await self._supervisor.find_session(session.session_id) is not None
            ):
                raise
            resumed = await self.resume(session)
            return await operation(await self._client(resumed))

    async def _resolve_record(
        self,
        session: BackendSession,
        *,
        recover_missing: bool = True,
    ) -> PolytokenSessionRecord:
        record = await self._supervisor.find_session(session.session_id)
        if record is not None:
            return record
        if not session.endpoint or not session.credential_file:
            raise PolytokenBackendError(
                f"session {session.session_id} is not live and lacks "
                "connection metadata"
            )
        parsed = urlparse(session.endpoint)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise PolytokenBackendError(
                f"session {session.session_id} endpoint is not loopback"
            )
        if parsed.port is None:
            raise PolytokenBackendError(
                f"session {session.session_id} endpoint has no port"
            )
        if not recover_missing:
            return PolytokenSessionRecord(
                session_id=session.session_id, port=parsed.port, pid=0,
                project_path=session.cwd,
                credential_file_path=session.credential_file,
            )
        # A removed registry entry is a stopped daemon, not an invitation to
        # reuse its saved port. Resume before loading a credential that orderly
        # shutdown may have deleted. Never rotate a live daemon's credential.
        resumed = await self.resume(session)
        return PolytokenSessionRecord(
            session_id=resumed.session_id,
            port=int(urlparse(resumed.endpoint).port),
            pid=0,
            project_path=resumed.cwd,
            credential_file_path=resumed.credential_file,
        )

    async def _drop_client(self, session_id: str) -> None:
        client = self._clients.pop(session_id, None)
        if client is not None:
            await client.close()

    @staticmethod
    def _require_provider(session: BackendSession) -> None:
        if session.provider != "polytoken":
            raise PolytokenBackendError(
                f"cannot use {session.provider!r} session with Polytoken backend"
            )

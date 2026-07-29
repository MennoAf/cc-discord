"""Provider-neutral task backend contracts.

Discord routing, persistence, approvals, pins, and presentation stay in the
bridge. A backend owns only the lifecycle and event surface of one agent
runtime.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class BackendError(RuntimeError):
    """A provider backend rejected or could not complete an operation."""


@dataclass(frozen=True)
class BackendCapabilities:
    """Capabilities discovered from a backend's live contract."""

    provider: str
    version: str | None = None
    operations: frozenset[str] = frozenset()
    event_types: frozenset[str] = frozenset()
    optional_controls: frozenset[str] = frozenset()


@dataclass(frozen=True)
class BackendSession:
    """Stable identity and connection metadata for one backend session."""

    provider: str
    session_id: str
    cwd: str
    endpoint: str | None = None
    credential_file: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class BackendEvent:
    """Validated event envelope passed from a backend to bridge rendering."""

    sequence: int | None
    session_id: str | None
    event_type: str
    payload: dict[str, Any]


@runtime_checkable
class TaskBackend(Protocol):
    """Lifecycle and control contract implemented by task providers."""

    @property
    def capabilities(self) -> BackendCapabilities: ...

    async def spawn(self, cwd: str) -> BackendSession: ...

    async def resume(self, session: BackendSession) -> BackendSession: ...

    async def prompt(self, session: BackendSession, content: str) -> str: ...

    def events(
        self,
        session: BackendSession,
        *,
        after_sequence: int | None = None,
    ) -> AsyncIterator[BackendEvent]: ...

    async def state(self, session: BackendSession) -> dict[str, Any]: ...

    async def history(self, session: BackendSession) -> dict[str, Any]: ...

    async def respond_interrogative(
        self,
        session: BackendSession,
        interrogative_id: str,
        response: dict[str, Any],
    ) -> None: ...

    async def stop(self, session: BackendSession) -> bool: ...

    async def kill(self, session: BackendSession) -> None: ...

    async def set_model(
        self,
        session: BackendSession,
        model: str,
        *,
        effort: str | None = None,
    ) -> None: ...

    async def set_facet(self, session: BackendSession, facet: str) -> None: ...

    async def set_effort(
        self,
        session: BackendSession,
        effort: str,
    ) -> None: ...

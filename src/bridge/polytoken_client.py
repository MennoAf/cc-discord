"""Authenticated async client for one Polytoken daemon."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from bridge.backends import BackendError, BackendEvent

logger = logging.getLogger(__name__)
_DAEMON_CREDENTIAL_KIND = "polytoken-daemon-credential"


class PolytokenClientError(BackendError):
    """Base daemon transport or contract error."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        details: object = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.details = details


class PolytokenConnectionRefused(PolytokenClientError):
    """The target Polytoken daemon is not accepting loopback connections."""


class PolytokenAuthenticationError(PolytokenClientError):
    """The daemon rejected or could not load its bearer credential."""


class PolytokenConflictError(PolytokenClientError):
    """The daemon rejected an operation because of current session state."""


class PolytokenPromptDenied(PolytokenClientError):
    """A pre-prompt policy or hook denied the submitted prompt."""


@dataclass(frozen=True, repr=False)
class DaemonCredential:
    """Bearer token loaded from a Polytoken credential file."""

    token: str
    kind: str
    version: int

    @classmethod
    def load(cls, path: str | Path) -> "DaemonCredential":
        credential_path = Path(path)
        try:
            raw = json.loads(credential_path.read_text())
        except FileNotFoundError as exc:
            raise PolytokenAuthenticationError(
                f"daemon credential file not found: {credential_path}"
            ) from exc
        except OSError as exc:
            raise PolytokenAuthenticationError(
                f"cannot read daemon credential file: {credential_path}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise PolytokenAuthenticationError(
                f"daemon credential file is not valid JSON: {credential_path}"
            ) from exc

        if not isinstance(raw, dict):
            raise PolytokenAuthenticationError(
                f"daemon credential must be a JSON object: {credential_path}"
            )
        token = raw.get("token")
        kind = raw.get("kind")
        version = raw.get("version")
        if not isinstance(token, str) or not token:
            raise PolytokenAuthenticationError(
                f"daemon credential has no non-empty token: {credential_path}"
            )
        if kind != _DAEMON_CREDENTIAL_KIND:
            raise PolytokenAuthenticationError(
                f"daemon credential has invalid kind: {credential_path}"
            )
        if (
            not isinstance(version, int)
            or isinstance(version, bool)
            or version != 1
        ):
            raise PolytokenAuthenticationError(
                f"daemon credential has invalid version: {credential_path}"
            )
        return cls(token=token, kind=kind, version=version)

    def __repr__(self) -> str:
        return (
            f"DaemonCredential(token=<redacted>, kind={self.kind!r}, "
            f"version={self.version!r})"
        )


@dataclass(frozen=True)
class PromptAccepted:
    prompt_id: str
    session_id: str
    resolved_references: tuple[dict[str, Any], ...] = field(default_factory=tuple)


class PolytokenClient:
    """HTTP/SSE client bound to one authenticated loopback daemon."""

    def __init__(
        self,
        port: int,
        credential: DaemonCredential,
        *,
        host: str = "127.0.0.1",
        session: aiohttp.ClientSession | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.port = port
        self.host = host
        self._base_url = f"http://{host}:{port}"
        self._credential = credential
        self._session = session
        self._owns_session = session is None
        self._timeout = aiohttp.ClientTimeout(total=timeout_seconds)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._credential.token}"}

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    async def close(self) -> None:
        if (
            self._owns_session
            and self._session is not None
            and not self._session.closed
        ):
            await self._session.close()
        self._session = None

    async def __aenter__(self) -> "PolytokenClient":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> object:
        session = self._ensure_session()
        try:
            async with session.request(
                method,
                self._base_url + path,
                headers=self._headers(),
                json=json_body,
                params=params,
                timeout=self._timeout,
            ) as response:
                body = await response.text()
                parsed = _parse_json_body(body)
                if response.status >= 400:
                    self._raise_response_error(
                        method, path, response.status, parsed
                    )
                if body and parsed is None:
                    raise PolytokenClientError(
                        f"{method} {path} returned non-JSON success body",
                        status=response.status,
                    )
                return parsed
        except PolytokenClientError:
            raise
        except aiohttp.ClientConnectorError as exc:
            message = f"{method} {path} transport failure: {exc!r}"
            if isinstance(exc.os_error, ConnectionRefusedError):
                raise PolytokenConnectionRefused(message) from exc
            raise PolytokenClientError(message) from exc
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise PolytokenClientError(
                f"{method} {path} transport failure: {exc!r}"
            ) from exc

    @staticmethod
    def _raise_response_error(
        method: str,
        path: str,
        status: int,
        parsed: object,
    ) -> None:
        code: str | None = None
        details: object = None
        message = f"{method} {path} returned HTTP {status}"
        if isinstance(parsed, dict):
            raw_code = parsed.get("code")
            raw_message = parsed.get("message") or parsed.get("error")
            if isinstance(raw_code, str):
                code = raw_code
            if isinstance(raw_message, str) and raw_message:
                message += f": {raw_message}"
            details = parsed.get("details")
        error_type: type[PolytokenClientError] = PolytokenClientError
        if status == 401:
            error_type = PolytokenAuthenticationError
        elif status == 409:
            error_type = PolytokenConflictError
        elif status == 422 and path == "/prompt":
            error_type = PolytokenPromptDenied
        raise error_type(
            message,
            status=status,
            code=code,
            details=details,
        )

    async def prompt(
        self,
        content: str,
        *,
        max_tool_turns: int | None = None,
    ) -> PromptAccepted:
        body: dict[str, Any] = {"content": content}
        if max_tool_turns is not None:
            body["max_tool_turns"] = max_tool_turns
        payload = await self._request("POST", "/prompt", json_body=body)
        if not isinstance(payload, dict):
            raise PolytokenClientError("POST /prompt returned a non-object body")
        prompt_id = payload.get("prompt_id")
        session_id = payload.get("session_id")
        if not isinstance(prompt_id, str) or not isinstance(session_id, str):
            raise PolytokenClientError(
                "POST /prompt response lacks string prompt_id/session_id"
            )
        references = payload.get("resolved_references")
        normalized_references: list[dict[str, Any]] = []
        if isinstance(references, list):
            normalized_references = [
                item for item in references if isinstance(item, dict)
            ]
        return PromptAccepted(
            prompt_id=prompt_id,
            session_id=session_id,
            resolved_references=tuple(normalized_references),
        )

    async def state(self) -> dict[str, Any]:
        return await self._object_response("GET", "/state")

    async def history(
        self,
        *,
        offset: int = 0,
        limit: int = 200,
    ) -> dict[str, Any]:
        return await self._object_response(
            "GET",
            "/history",
            params={"offset": offset, "limit": limit},
        )

    async def version(self) -> str | None:
        payload = await self._object_response("GET", "/version")
        version = payload.get("version")
        return version if isinstance(version, str) else None

    async def health(self) -> bool:
        try:
            await self._request("GET", "/health")
        except PolytokenConnectionRefused:
            return False
        return True

    async def set_model(
        self,
        model: str,
        *,
        effort: str | None = None,
    ) -> None:
        body: dict[str, Any] = {"model": model}
        if effort is not None:
            body["reasoning_effort"] = effort
        await self._request("POST", "/model", json_body=body)

    async def set_facet(self, facet: str) -> None:
        await self._request("POST", "/facet", json_body={"facet": facet})

    async def respond_interrogative(
        self,
        interrogative_id: str,
        response: dict[str, Any],
    ) -> None:
        await self._request(
            "POST",
            f"/interrogative/{interrogative_id}/respond",
            json_body=response,
        )

    async def cancel_turn(self) -> None:
        await self._request("POST", "/turn/cancel")

    async def terminate(self) -> None:
        await self._request("POST", "/terminate")

    async def _object_response(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = await self._request(method, path, params=params)
        if not isinstance(payload, dict):
            raise PolytokenClientError(
                f"{method} {path} returned a non-object body"
            )
        return payload

    async def events(
        self,
        *,
        after_sequence: int | None = None,
    ) -> AsyncIterator[BackendEvent]:
        headers = self._headers()
        headers["Accept"] = "text/event-stream"
        if after_sequence is not None:
            headers["Last-Event-ID"] = str(after_sequence)
        timeout = aiohttp.ClientTimeout(
            total=None,
            sock_connect=10,
            sock_read=None,
        )
        session = self._ensure_session()
        try:
            async with session.get(
                self._base_url + "/events",
                headers=headers,
                timeout=timeout,
            ) as response:
                if response.status != 200:
                    body = await response.text()
                    self._raise_response_error(
                        "GET",
                        "/events",
                        response.status,
                        _parse_json_body(body),
                    )
                data_lines: list[str] = []
                async for raw_line in response.content:
                    line = raw_line.decode("utf-8", errors="replace").rstrip(
                        "\r\n"
                    )
                    if not line:
                        if data_lines:
                            event = _parse_sse_envelope("\n".join(data_lines))
                            if event is not None:
                                yield event
                            data_lines.clear()
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                if data_lines:
                    event = _parse_sse_envelope("\n".join(data_lines))
                    if event is not None:
                        yield event
        except PolytokenClientError:
            raise
        except aiohttp.ClientConnectorError as exc:
            message = f"GET /events transport failure: {exc!r}"
            if isinstance(exc.os_error, ConnectionRefusedError):
                raise PolytokenConnectionRefused(message) from exc
            raise PolytokenClientError(message) from exc
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise PolytokenClientError(
                f"GET /events transport failure: {exc!r}"
            ) from exc


def _parse_json_body(body: str) -> object:
    if not body:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def _parse_sse_envelope(data: str) -> BackendEvent | None:
    try:
        raw = json.loads(data)
    except json.JSONDecodeError:
        logger.warning("discarding malformed Polytoken SSE JSON")
        return None
    if not isinstance(raw, dict):
        logger.warning("discarding non-object Polytoken SSE envelope")
        return None
    event = raw.get("event")
    if not isinstance(event, dict):
        logger.warning("discarding Polytoken SSE envelope without event object")
        return None
    event_type = event.get("type")
    if not isinstance(event_type, str) or not event_type:
        logger.warning("discarding Polytoken SSE event without string type")
        return None
    sequence = raw.get("seq")
    if not isinstance(sequence, int) or isinstance(sequence, bool):
        sequence = None
    session_id = raw.get("session_id")
    if not isinstance(session_id, str):
        session_id = None
    return BackendEvent(
        sequence=sequence,
        session_id=session_id,
        event_type=event_type,
        payload=event,
    )

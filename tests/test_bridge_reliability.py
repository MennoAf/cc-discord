"""Exercise bridge recovery through real HTTP, credentials and SQLite.

Only the external Polytoken CLI launch/registry boundary is substituted.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import test_utils, web

from bridge.backends import BackendSession
from bridge.build_info import build_id
from bridge.polytoken_backend import PolytokenBackend
from bridge.polytoken_client import PolytokenClientError
from bridge.polytoken_contract import validate_contract
from bridge.polytoken_supervisor import (
    CommandResult, PolytokenSupervisor, PolytokenSupervisorError,
)
from bridge.server import build_app, TASK_REGISTRY_KEY
from bridge.state import get_task, upsert_task
from bridge.tasks import TaskRegistry
from bridge.tool_summary import summarize
from tests.fakes import FakeBot, FakeZellij
from tests.test_polytoken_contract import event_schema_fixture, openapi_fixture
from tests.test_task_backend_integration import FakeMessage, FakeChannel


class Runtime:
    """Small external-daemon boundary with real authenticated HTTP sockets."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.credential = root / "credential.json"
        self.history = root / "log.jsonl"
        self.history.write_text("saved history must survive\n")
        self.record: dict | None = None
        self.server: test_utils.TestServer | None = None
        self.launches = 0
        self.prompts: list[dict] = []
        self.after_sequences: list[str | None] = []
        self.prompt_status = 202
        self.event_payloads = [{"type": "heartbeat"}]

    async def registry(self, _argv, _cwd) -> CommandResult:
        return CommandResult(0, json.dumps([self.record] if self.record else []), "")

    async def launch(self, _argv):
        self.launches += 1
        token = json.loads(self.credential.read_text())["token"]

        @web.middleware
        async def authenticate(request, handler):
            if request.headers.get("Authorization") != f"Bearer {token}":
                return web.json_response({"error": "unauthorized"}, status=401)
            return await handler(request)

        async def state(_request):
            return web.json_response({"pending_interrogatives": []})

        async def prompt(request):
            self.prompts.append(await request.json())
            if self.prompt_status != 202:
                return web.Response(status=self.prompt_status)
            return web.json_response({"session_id": "s-1", "prompt_id": "p-1"}, status=202)

        async def events(request):
            self.after_sequences.append(request.headers.get("Last-Event-ID"))
            after = int(request.headers.get("Last-Event-ID", "0"))
            lines = "".join(
                "data: " + json.dumps({"seq": sequence, "session_id": "s-1", "event": event}) + "\n\n"
                for sequence, event in enumerate(self.event_payloads, start=8)
                if sequence > after
            )
            return web.Response(
                text=lines,
                content_type="text/event-stream",
            )

        app = web.Application(middlewares=[authenticate])
        app.router.add_get("/state", state)
        app.router.add_get("/health", state)
        app.router.add_get("/events", events)
        app.router.add_post("/prompt", prompt)
        self.server = test_utils.TestServer(app)
        await self.server.start_server()
        self.record = {
            "session_id": "s-1", "port": self.server.port, "pid": self.launches,
            "project_path": str(self.root), "credential_file_path": str(self.credential),
        }

        class Process:
            returncode = None

            def terminate(self):
                raise AssertionError("successful recovery must not terminate its daemon")

            async def wait(self):
                return 0

        return Process()

    async def shutdown(self) -> None:
        if self.server is not None:
            await self.server.close()
        self.record = None
        self.credential.unlink(missing_ok=True)

    def backend(self) -> PolytokenBackend:
        return PolytokenBackend(
            validate_contract(openapi_fixture(), event_schema_fixture()),
            supervisor=PolytokenSupervisor(runner=self.registry, launcher=self.launch),
        )

    def session(self) -> BackendSession:
        return BackendSession(
            provider="polytoken", session_id="s-1", cwd=str(self.root),
            endpoint="http://127.0.0.1:1", credential_file=str(self.credential),
        )


@pytest.mark.asyncio
async def test_cold_recovery_and_daemon_exit_persist_new_endpoint(in_memory_db, tmp_path):
    runtime = Runtime(tmp_path)
    backend = runtime.backend()
    registry = TaskRegistry(in_memory_db, FakeBot(), FakeZellij(), backend=backend)
    backend.bind_session_updates(registry.update_backend_session)
    session = runtime.session()
    await upsert_task(
        in_memory_db, "task-1", 123, str(tmp_path), "running", provider="polytoken",
        current_claude_session_id=session.session_id,
        backend_endpoint=session.endpoint, backend_credential_file=session.credential_file,
    )
    try:
        await registry.load_from_db(reconcile_with_zellij=True)
        row = await get_task(in_memory_db, "task-1")
        assert row.status == "running"
        first_endpoint = row.backend_endpoint
        assert first_endpoint == f"http://127.0.0.1:{runtime.server.port}"
        assert runtime.launches == 1

        # Cache a client, then simulate orderly daemon exit and credential removal.
        await runtime.shutdown()
        task = registry.get_by_task_id("task-1")
        await backend.prompt(registry._backend_session(task), "one message")
        row = await get_task(in_memory_db, "task-1")
        assert row.backend_endpoint == f"http://127.0.0.1:{runtime.server.port}"
        assert row.backend_endpoint != first_endpoint
        assert runtime.launches == 2
        assert runtime.prompts == [{"content": "one message"}]
        assert runtime.history.read_text() == "saved history must survive\n"
    finally:
        await backend.close()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_concurrent_missing_credential_recovery_launches_once(tmp_path):
    runtime = Runtime(tmp_path)
    backend = runtime.backend()
    try:
        states = await asyncio.gather(*(backend.state(runtime.session()) for _ in range(5)))
        assert states == [{"pending_interrogatives": []}] * 5
        assert runtime.launches == 1
    finally:
        await backend.close()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_event_recovery_recreates_credential_and_keeps_sequence(tmp_path):
    runtime = Runtime(tmp_path)
    backend = runtime.backend()
    try:
        events = [event async for event in backend.events(runtime.session(), after_sequence=7)]
        assert [event.sequence for event in events] == [8]
        assert runtime.after_sequences == ["7"]
        assert runtime.launches == 1
    finally:
        await backend.close()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_unknown_prompt_failure_is_not_retried(tmp_path):
    runtime = Runtime(tmp_path)
    runtime.prompt_status = 503
    backend = runtime.backend()
    try:
        with pytest.raises(PolytokenClientError):
            await backend.prompt(runtime.session(), "do not duplicate")
        assert runtime.prompts == [{"content": "do not duplicate"}]
        assert runtime.launches == 1
    finally:
        await backend.close()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_missing_history_does_not_create_credential_or_launch(tmp_path):
    runtime = Runtime(tmp_path)
    runtime.history.unlink()
    backend = runtime.backend()
    with pytest.raises(PolytokenSupervisorError, match="no saved history"):
        await backend.state(runtime.session())
    assert not runtime.credential.exists()
    assert runtime.launches == 0


@pytest.mark.asyncio
async def test_stop_does_not_resume_a_dead_daemon(tmp_path):
    runtime = Runtime(tmp_path)
    backend = runtime.backend()
    try:
        assert await backend.stop(runtime.session()) is False
        assert runtime.launches == 0
        assert not runtime.credential.exists()
    finally:
        await backend.close()


def test_search_multiple_paths_and_malformed_path_are_explicit():
    assert summarize("Grep", {"pattern": "needle", "path": ["src/", "tests/"]}, {}) == (
        "🔍 Grep: needle in src/, tests/"
    )
    with pytest.raises(ValueError, match="list of strings"):
        summarize("Grep", {"pattern": "needle", "path": [42]}, {})


def test_build_identity_matches_copies_and_detects_code_changes(tmp_path):
    original = tmp_path / "original"
    installed = tmp_path / "installed"
    original.mkdir()
    installed.mkdir()
    for root in (original, installed):
        (root / "app.py").write_text("value = 1\n")
    assert build_id(original) == build_id(installed)
    (installed / "app.py").write_text("value = 2\n")
    assert build_id(original) != build_id(installed)


@pytest.mark.asyncio
async def test_health_reports_dead_consumer_and_watchdog_recovers(in_memory_db, tmp_path):
    runtime = Runtime(tmp_path)
    backend = runtime.backend()
    bot = FakeBot()
    bot.is_ready = True
    bot.channel_id = 123
    registry = TaskRegistry(in_memory_db, bot, FakeZellij(), backend=backend)
    backend.bind_session_updates(registry.update_backend_session)
    await upsert_task(
        in_memory_db, "task-1", 123, str(tmp_path), "running", provider="polytoken",
        current_claude_session_id="s-1", backend_endpoint="http://127.0.0.1:1",
        backend_credential_file=str(runtime.credential),
    )
    await registry.load_from_db(reconcile_with_zellij=True)
    app = await build_app(bot)
    app[TASK_REGISTRY_KEY] = registry
    try:
        async with test_utils.TestClient(test_utils.TestServer(app)) as client:
            response = await client.get("/v1/health")
            body = await response.json()
            assert response.status == 503 and body["bot_connected"] is True
            assert body["backend_sessions"][0]["reason"] == "event_consumer_unavailable"
            assert body["build_id"] == build_id()

            async def failed_consumer():
                raise ValueError("unexpected presentation failure")

            failed = asyncio.create_task(failed_consumer())
            registry._backend_event_tasks["task-1"] = failed
            failed.add_done_callback(lambda done: registry._backend_consumer_done("task-1", done))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            response = await client.get("/v1/health")
            assert response.status == 503
            assert (await response.json())["backend_sessions"][0]["reason"] == "ValueError"

            await registry.sweep_liveness()
            assert registry._backend_event_tasks["task-1"] is not failed
            response = await client.get("/v1/health")
            assert response.status == 200
            assert (await response.json())["healthy"] is True

            await registry._cancel_backend_events("task-1")
            task = registry.get_by_task_id("task-1")
            task.status = "stopped"
            await runtime.shutdown()
            launches = runtime.launches
            await registry.sweep_liveness()
            assert runtime.launches == launches
            assert registry.backend_health() == []
    finally:
        await registry.shutdown_backend_event_consumers()
        await backend.close()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_multiple_path_result_does_not_kill_delivery(in_memory_db, tmp_path):
    runtime = Runtime(tmp_path)
    runtime.event_payloads = [
        {"type": "tool_call", "call_id": "grep-1", "name": "grep",
         "input": {"pattern": "needle", "path": ["src/", "tests/"]}},
        {"type": "tool_result", "call_id": "grep-1", "content": "found", "is_error": False},
        {"type": "content_block_start", "block_index": 0,
         "block_type": "text"},
        {"type": "content_block_delta", "block_index": 0,
         "delta": {"type": "text", "text": "delivery still works"}},
        {"type": "content_block_stop", "block_index": 0},
    ]
    backend = runtime.backend()
    bot = FakeBot()
    registry = TaskRegistry(in_memory_db, bot, FakeZellij(), backend=backend)
    backend.bind_session_updates(registry.update_backend_session)
    await upsert_task(
        in_memory_db, "task-1", 123, str(tmp_path), "running", provider="polytoken",
        current_claude_session_id="s-1", backend_endpoint="http://127.0.0.1:1",
        backend_credential_file=str(runtime.credential),
    )
    try:
        await registry.load_from_db(reconcile_with_zellij=True)
        registry.start_backend_event_consumers()
        async with asyncio.timeout(2):
            while not any(call["content"] == "delivery still works" for call in bot._post_calls):
                await asyncio.sleep(0.01)
        assert not registry._backend_event_tasks["task-1"].done()
        assert registry.backend_health()[0]["status"] == "healthy"
    finally:
        await registry.shutdown_backend_event_consumers()
        await backend.close()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_message_waiting_for_stop_cannot_revive_session(in_memory_db, tmp_path):
    runtime = Runtime(tmp_path)
    backend = runtime.backend()
    registry = TaskRegistry(in_memory_db, FakeBot(), FakeZellij(), backend=backend)
    await upsert_task(
        in_memory_db, "task-1", 123, str(tmp_path), "running", provider="polytoken",
        current_claude_session_id="s-1", backend_endpoint="http://127.0.0.1:1",
        backend_credential_file=str(runtime.credential),
    )
    await registry.load_from_db()
    task = registry.get_by_task_id("task-1")
    await task.backend_lock.acquire()
    delivery = asyncio.create_task(registry._route_backend_message(
        task, FakeMessage(FakeChannel(123), "arrived just before stop"),
    ))
    try:
        await asyncio.sleep(0)
        assert not delivery.done()
        task.status = "stopped"
        task.backend_lock.release()
        assert await delivery is True
        assert runtime.prompts == []
        assert runtime.launches == 0
    finally:
        if task.backend_lock.locked():
            task.backend_lock.release()
        await delivery
        await backend.close()

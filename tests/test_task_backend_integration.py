from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest

from bridge.backends import (
    BackendCapabilities,
    BackendEvent,
    BackendSession,
)
from bridge.approvals import ApprovalRouter
from bridge.polytoken_client import PolytokenClientError
from bridge.polytoken_events import PermissionRequested, PlanHandoffRequested
from bridge.state import get_task, upsert_task
from bridge.tasks import TaskRegistry
from tests.fakes import FakeBot, FakeZellij


@dataclass
class FakeChannel:
    id: int


@dataclass
class FakeAuthor:
    bot: bool = False


@dataclass
class FakeMessage:
    channel: FakeChannel
    content: str
    attachments: list = field(default_factory=list)
    author: FakeAuthor = field(default_factory=FakeAuthor)
    reference: Any | None = None


class FakeBackend:
    def __init__(self, cwd: str) -> None:
        self.capabilities = BackendCapabilities(provider="polytoken")
        self.session = BackendSession(
            provider="polytoken",
            session_id="poly-1",
            cwd=cwd,
            endpoint="http://127.0.0.1:4123",
            credential_file="/sessions/poly-1/credential.json",
        )
        self.prompts: list[str] = []
        self.responses: list[tuple[str, dict[str, Any]]] = []
        self.stop_calls = 0
        self.kill_calls = 0
        self.resume_calls = 0
        self.state_error: PolytokenClientError | None = None
        self._event_wait = asyncio.Event()

    async def spawn(self, _cwd: str) -> BackendSession:
        return self.session

    async def resume(self, _session: BackendSession) -> BackendSession:
        self.resume_calls += 1
        return self.session

    async def prompt(
        self,
        _session: BackendSession,
        content: str,
    ) -> str:
        self.prompts.append(content)
        return f"prompt-{len(self.prompts)}"

    async def events(
        self,
        _session: BackendSession,
        *,
        after_sequence: int | None = None,
    ):
        del after_sequence
        await self._event_wait.wait()
        if False:
            yield BackendEvent(None, None, "", {})

    async def state(self, _session: BackendSession) -> dict[str, Any]:
        if self.state_error is not None:
            raise self.state_error
        return {}

    async def history(self, _session: BackendSession) -> dict[str, Any]:
        return {}

    async def respond_interrogative(
        self,
        _session: BackendSession,
        interrogative_id: str,
        response: dict[str, Any],
    ) -> None:
        self.responses.append((interrogative_id, response))

    async def stop(self, _session: BackendSession) -> bool:
        self.stop_calls += 1
        return True

    async def kill(self, _session: BackendSession) -> None:
        self.kill_calls += 1

    async def set_model(
        self,
        _session: BackendSession,
        _model: str,
        *,
        effort: str | None = None,
    ) -> None:
        del effort

    async def set_facet(
        self,
        _session: BackendSession,
        _facet: str,
    ) -> None:
        return None

    async def set_effort(
        self,
        _session: BackendSession,
        _effort: str,
    ) -> None:
        return None


class FakeApprovalRouter:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.plan_requests: list[dict[str, Any]] = []
        self.plan_result: tuple[object, str] = ("cancel", "reaction")

    async def request_permission(self, **kwargs: Any) -> tuple[str, str]:
        self.requests.append(kwargs)
        return ("allow", "approved")

    async def request_plan_handoff(self, **kwargs: Any) -> tuple[object, str]:
        self.plan_requests.append(kwargs)
        return self.plan_result

    async def cancel_native_interactions(self, _task_id: str) -> int:
        return 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result,source,expected",
    [
        ("implement_new_context", "reaction", "implement_new_context"),
        ("implement_current_context", "reaction", "implement_current_context"),
        ("cancel", "reaction", "cancel"),
        ({"refuse": {"feedback": "change it"}}, "reply", {"refuse": {"feedback": "change it"}}),
    ],
)
async def test_native_plan_handoff_exact_response_contract(
    in_memory_db, tmp_path, result, source, expected
) -> None:
    backend = FakeBackend(str(tmp_path))
    approvals = FakeApprovalRouter()
    approvals.plan_result = (result, source)
    registry = TaskRegistry(
        in_memory_db, FakeBot(), FakeZellij(), approval_router=approvals, backend=backend
    )
    task = await registry.spawn_task(str(tmp_path))
    action = PlanHandoffRequested(
        interrogative_id="i-plan",
        prompt_id="p-plan",
        question="Review",
        plan_path="/tmp/plan.md",
        display_path="plan.md",
        plan_text="# Plan",
        target_facet="execute",
        title="Plan",
        action_labels={
            "implement_new_context": "new",
            "implement_current_context": "current",
            "cancel": "cancel",
        },
        raw_event={},
    )
    try:
        await registry._handle_backend_action(task, action)
        await asyncio.sleep(0)
        await asyncio.gather(*registry._native_plan_handler_tasks.values(), return_exceptions=True)
    finally:
        await registry.stop_task(task.task_id)
    assert backend.responses == [("i-plan", {"kind": "plan_handoff_answer", "decision": expected})]
    assert approvals.plan_requests[0]["title"] == "Plan"
    assert registry._zellij._write_calls == []
    assert registry._zellij._send_keys_calls == []
    assert registry._zellij._close_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "emoji,expected",
    [
        ("1️⃣", "implement_new_context"),
        ("2️⃣", "implement_current_context"),
        ("3️⃣", "cancel"),
    ],
)
async def test_native_plan_typed_alias_real_router_backend_envelope(
    in_memory_db, tmp_path, emoji, expected
) -> None:
    backend = FakeBackend(str(tmp_path))
    bot = FakeBot()
    approvals = ApprovalRouter(bot, in_memory_db, tui_timeout=10.0)
    registry = TaskRegistry(
        in_memory_db, bot, FakeZellij(), approval_router=approvals, backend=backend
    )
    task = await registry.spawn_task(str(tmp_path))
    action = PlanHandoffRequested(
        interrogative_id="i-typed-plan",
        prompt_id="p-typed-plan",
        question="Review",
        plan_path="/tmp/plan.md",
        display_path="plan.md",
        plan_text="# Plan",
        target_facet="execute",
        title="Typed plan",
        action_labels={
            "implement_new_context": "new",
            "implement_current_context": "current",
            "cancel": "cancel",
        },
        raw_event={},
    )
    try:
        await registry._handle_backend_action(task, action)
        for _ in range(100):
            if approvals._plan_by_message_id:
                break
            await asyncio.sleep(0.01)
        assert len(approvals._plan_by_message_id) == 1
        message_id = next(iter(approvals._plan_by_message_id))
        assert await approvals.resolve_plan_by_text(
            task.thread_id, emoji, False, message_id
        )
        await asyncio.gather(
            *registry._native_plan_handler_tasks.values(), return_exceptions=True
        )
    finally:
        await registry.stop_task(task.task_id)
    assert backend.responses == [
        ("i-typed-plan", {"kind": "plan_handoff_answer", "decision": expected})
    ]
    assert approvals._plan_pending == {}
    assert approvals._plan_by_message_id == {}
    assert approvals._plan_by_thread_id == {}
    assert registry._zellij._write_calls == []
    assert registry._zellij._send_keys_calls == []
    assert registry._zellij._close_calls == []


@pytest.mark.asyncio
async def test_spawn_persists_provider_metadata_and_routes_prompt(
    in_memory_db,
    tmp_path,
) -> None:
    bot = FakeBot()
    backend = FakeBackend(str(tmp_path))
    registry = TaskRegistry(
        in_memory_db,
        bot,
        FakeZellij(),
        backend=backend,
    )
    task = await registry.spawn_task(str(tmp_path))
    try:
        assert task.provider == "polytoken"
        assert task.zellij_pane_id is None
        assert task.current_claude_session_id == "poly-1"
        row = await get_task(in_memory_db, task.task_id)
        assert row is not None
        assert row.provider == "polytoken"
        assert row.backend_endpoint == "http://127.0.0.1:4123"
        assert row.backend_credential_file.endswith("credential.json")

        routed = await registry.maybe_route_message(
            FakeMessage(FakeChannel(task.thread_id), "hello Polytoken")
        )
        assert routed is True
        assert backend.prompts == ["hello Polytoken"]
    finally:
        await registry.stop_task(task.task_id)

    assert backend.stop_calls == 1
    assert bot.get_archive_calls() == [{"thread_id": task.thread_id}]


@pytest.mark.asyncio
async def test_backend_restart_uses_persisted_session(
    in_memory_db,
    tmp_path,
) -> None:
    backend = FakeBackend(str(tmp_path))
    registry = TaskRegistry(
        in_memory_db,
        FakeBot(),
        FakeZellij(),
        backend=backend,
    )
    task = await registry.spawn_task(str(tmp_path))
    await registry.stop_task(task.task_id)

    restarted = await registry.restart_task(task.task_id)
    try:
        assert restarted.status == "running"
        assert backend.resume_calls == 1
    finally:
        await registry.kill_task(task.task_id)
    assert backend.kill_calls == 1


@pytest.mark.asyncio
async def test_polytoken_permission_uses_gosling_normalized_tool(
    in_memory_db,
    tmp_path,
) -> None:
    backend = FakeBackend(str(tmp_path))
    approvals = FakeApprovalRouter()
    registry = TaskRegistry(
        in_memory_db,
        FakeBot(),
        FakeZellij(),
        approval_router=approvals,  # type: ignore[arg-type]
        backend=backend,
    )
    task = await registry.spawn_task(str(tmp_path))
    action = PermissionRequested(
        interrogative_id="i-1",
        prompt_id="p-1",
        question="Allow shell?",
        tool_use_id="call-1",
        tool_name="shell_exec",
        tool_input={"cmd": "git status"},
        candidate_rule=None,
        raw_event={},
    )

    try:
        await registry._handle_backend_permission(task, action)
    finally:
        await registry.stop_task(task.task_id)

    assert approvals.requests[0]["tool_name"] == "Bash"
    assert approvals.requests[0]["tool_input"]["command"] == "git status"
    assert backend.responses == [
        ("i-1", {"kind": "permission_answer", "granted": True})
    ]


@pytest.mark.asyncio
async def test_startup_reconciles_live_polytoken_session(
    in_memory_db,
    tmp_path,
) -> None:
    backend = FakeBackend(str(tmp_path))
    await upsert_task(
        in_memory_db,
        "task-1",
        123,
        str(tmp_path),
        "spawning",
        current_claude_session_id="poly-1",
        provider="polytoken",
        backend_endpoint=backend.session.endpoint,
        backend_credential_file=backend.session.credential_file,
    )
    registry = TaskRegistry(
        in_memory_db,
        None,
        FakeZellij(),
        backend=backend,
    )

    await registry.load_from_db(reconcile_with_zellij=True)

    task = registry.get_by_task_id("task-1")
    assert task is not None
    assert task.status == "running"


@pytest.mark.asyncio
async def test_startup_marks_unreachable_polytoken_session_crashed(
    in_memory_db,
    tmp_path,
) -> None:
    backend = FakeBackend(str(tmp_path))
    backend.state_error = PolytokenClientError("connection refused")
    await upsert_task(
        in_memory_db,
        "task-1",
        123,
        str(tmp_path),
        "running",
        current_claude_session_id="poly-1",
        provider="polytoken",
        backend_endpoint=backend.session.endpoint,
        backend_credential_file=backend.session.credential_file,
    )
    registry = TaskRegistry(
        in_memory_db,
        None,
        FakeZellij(),
        backend=backend,
    )

    await registry.load_from_db(reconcile_with_zellij=True)

    task = registry.get_by_task_id("task-1")
    assert task is not None
    assert task.status == "crashed"

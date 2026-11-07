"""Regression checks for daemon launch errors and Discord startup failures."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import discord
import pytest
from aiohttp import web

from bridge import server, state
from bridge.backends import BackendSession
from bridge.bot import Bot
from bridge.polytoken_supervisor import (
    CommandResult,
    PolytokenSupervisor,
    PolytokenSupervisorError,
    _default_launcher,
)
from bridge.secrets import Secrets


@pytest.mark.asyncio
async def test_resume_reports_bounded_stderr_from_a_real_child(tmp_path: Path) -> None:
    credential = tmp_path / "credential.json"
    credential.write_text("{}")

    async def registry(_argv, _cwd):
        return CommandResult(0, "[]", "")

    async def launcher(_argv):
        return await _default_launcher([
            sys.executable, "-c",
            "import sys; sys.stderr.write('x' * 100000 + "
            "'required argument --harness-type\\n'); sys.exit(2)",
        ])

    supervisor = PolytokenSupervisor(
        runner=registry, launcher=launcher, discovery_interval_seconds=0.01,
    )
    session = BackendSession(
        provider="polytoken", session_id="saved-session", cwd=str(tmp_path),
        credential_file=str(credential),
    )
    with pytest.raises(PolytokenSupervisorError) as failure:
        await supervisor.resume(session)

    assert "exited with code 2" in str(failure.value)
    assert "required argument --harness-type" in str(failure.value)
    assert len(str(failure.value)) < 4300


@pytest.mark.asyncio
async def test_discord_startup_propagates_login_rejection(monkeypatch) -> None:
    bot = Bot("test-token", 123)

    async def reject(_token):
        raise discord.LoginFailure("credential rejected")

    monkeypatch.setattr(bot.client, "start", reject)
    await bot.start()
    try:
        with pytest.raises(discord.LoginFailure, match="credential rejected"):
            await bot.wait_until_ready(timeout=0.2)
    finally:
        bot._task.cancel()
        await asyncio.gather(bot._task, return_exceptions=True)
        await bot.client.close()


@pytest.mark.asyncio
async def test_discord_startup_times_out_instead_of_waiting_forever(monkeypatch) -> None:
    bot = Bot("test-token", 123)

    async def stall(_token):
        await asyncio.Event().wait()

    monkeypatch.setattr(bot.client, "start", stall)
    await bot.start()
    try:
        with pytest.raises(TimeoutError, match="Discord.*ready"):
            await bot.wait_until_ready(timeout=0.01)
    finally:
        bot._task.cancel()
        await asyncio.gather(bot._task, return_exceptions=True)
        await bot.client.close()


@pytest.mark.asyncio
async def test_discord_startup_returns_on_readiness_and_keeps_gateway_running(monkeypatch) -> None:
    bot = Bot("test-token", 123)

    async def connect(_token):
        bot._ready.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(bot.client, "start", connect)
    await bot.start()
    try:
        await bot.wait_until_ready(timeout=0.2)
        assert bot.is_ready
        assert not bot._task.done()
    finally:
        bot._task.cancel()
        await asyncio.gather(bot._task, return_exceptions=True)
        await bot.client.close()


@pytest.mark.asyncio
async def test_close_cancels_a_stalled_discord_login(monkeypatch) -> None:
    bot = Bot("test-token", 123)

    async def stall(_token):
        await asyncio.Event().wait()

    monkeypatch.setattr(bot.client, "start", stall)
    await bot.start()
    await asyncio.wait_for(bot.close(), timeout=0.2)
    assert bot._task.cancelled()
    assert bot.client.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["rejected", "stalled"])
async def test_failed_server_startup_releases_database_and_http_listener(
    tmp_path: Path, monkeypatch, unused_tcp_port: int, failure_mode: str,
) -> None:
    """Exercise real serve(), SQLite, and HTTP; replace only external services."""
    bot = Bot("test-token", 123)
    connections = []
    real_open_db = state.open_db

    async def open_db():
        connection = await real_open_db(tmp_path / "state.db")
        connections.append(connection)
        return connection

    async def login(_token):
        if failure_mode == "rejected":
            raise discord.LoginFailure("credential rejected")
        await asyncio.Event().wait()

    async def wait_until_ready():
        await Bot.wait_until_ready(bot, timeout=0.01)

    async def ensure_session_alive(_self):
        return None

    async def list_panes(_self):
        return []

    monkeypatch.setenv("BRIDGE_BACKEND", "claude")
    monkeypatch.setenv("BRIDGE_ALLOWED_USER_IDS", "456")
    monkeypatch.setenv("BRIDGE_PROJECT_ROOTS", str(tmp_path))
    monkeypatch.setattr(server, "Bot", lambda *args, **kwargs: bot)
    monkeypatch.setattr(bot.client, "start", login)
    monkeypatch.setattr(bot, "wait_until_ready", wait_until_ready, raising=False)
    monkeypatch.setattr(state, "open_db", open_db)
    monkeypatch.setattr(server.ZellijManager, "ensure_session_alive", ensure_session_alive)
    monkeypatch.setattr(server.ZellijManager, "list_panes", list_panes)
    monkeypatch.setattr(
        server.weft.WeftCalibrationClient, "from_env_or_config", lambda: None,
    )
    error = discord.LoginFailure if failure_mode == "rejected" else TimeoutError
    try:
        with pytest.raises(error):
            await asyncio.wait_for(
                server.serve(Secrets("test-token", 123), port=unused_tcp_port),
                timeout=0.5,
            )
        assert bot.client.is_closed()
        assert bot._task.done()
        assert len(connections) == 1
        with pytest.raises(ValueError, match="no active connection"):
            await connections[0].execute("SELECT 1")

        # The failed startup must release the actual listening socket too.
        replacement = web.AppRunner(web.Application())
        await replacement.setup()
        try:
            await web.TCPSite(replacement, "127.0.0.1", unused_tcp_port).start()
        finally:
            await replacement.cleanup()
    finally:
        if hasattr(bot, "_task"):
            bot._task.cancel()
            await asyncio.gather(bot._task, return_exceptions=True)
        await bot.client.close()
        for connection in connections:
            await connection.close()

"""Shared test fixtures."""

import aiosqlite
import pytest

from bridge import tasks
from bridge.state import init_schema


@pytest.fixture(autouse=True)
def _isolate_claude_config(tmp_path, monkeypatch):
    """Never let a test touch the real ~/.claude.json. spawn_task calls
    pre_trust_cwd, which writes the per-folder trust flag into that file in
    production — redirect it to a throwaway path so the suite can't pollute the
    developer's (or CI's) global Claude config. Tests that exercise pre_trust_cwd
    directly pass their own config_path and are unaffected."""
    monkeypatch.setattr(tasks, "CLAUDE_CONFIG_PATH", tmp_path / "claude.json")


async def init_db_schema(conn: aiosqlite.Connection) -> None:
    """Initialize database schema. Delegates to bridge.state.init_schema so
    the test schema and production schema can't drift."""
    await init_schema(conn)


@pytest.fixture
async def in_memory_db():
    """Create an in-memory SQLite database with full schema for testing.

    Schema matches production state.open_db to prevent schema drift.
    """
    conn = await aiosqlite.connect(":memory:")
    await init_db_schema(conn)
    yield conn
    await conn.close()

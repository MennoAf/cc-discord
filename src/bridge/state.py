import time
from dataclasses import dataclass
from pathlib import Path

import aiosqlite

DEFAULT_DB_PATH = Path.home() / ".local" / "state" / "claude-discord-bridge" / "state.db"

_TASK_SELECT = (
    "SELECT task_id, thread_id, zellij_pane_id, cwd, status, "
    "current_claude_session_id, current_transcript_path, created_at, "
    "last_activity, provider, backend_endpoint, backend_credential_file "
    "FROM tasks"
)


@dataclass(frozen=True)
class SessionRow:
    """A session row from the database."""

    session_id: str
    cwd: str
    thread_id: int
    created_at: int
    last_activity: int


@dataclass(frozen=True)
class TaskRow:
    """A task row from the database."""

    task_id: str
    thread_id: int
    zellij_pane_id: str | None
    cwd: str
    status: str
    current_claude_session_id: str | None
    current_transcript_path: str | None
    created_at: int
    last_activity: int
    provider: str = "claude"
    backend_endpoint: str | None = None
    backend_credential_file: str | None = None


def _task_row(row: tuple) -> TaskRow:
    return TaskRow(
        task_id=row[0],
        thread_id=row[1],
        zellij_pane_id=row[2],
        cwd=row[3],
        status=row[4],
        current_claude_session_id=row[5],
        current_transcript_path=row[6],
        created_at=row[7],
        last_activity=row[8],
        provider=row[9],
        backend_endpoint=row[10],
        backend_credential_file=row[11],
    )


@dataclass(frozen=True)
class ApprovalLogRow:
    """An approval log row from the database."""

    request_id: str
    task_id: str
    tool_name: str
    tool_input_json: str
    decision: str
    decision_reason: str
    decided_at: int


@dataclass(frozen=True)
class PinRow:
    """A pinned channel row from the database.

    A pin binds a Discord channel to a cwd. When a message arrives in a pinned
    channel and no live task is bound, the bridge auto-spawns a task in `cwd`
    and binds it to `channel_id`.
    """

    channel_id: int
    cwd: str
    created_at: int
    last_used_at: int


# Valid /tone modes. Stored as TEXT in the verbosity table; values that
# don't match are treated as unset and fall back to DEFAULT_VERBOSITY.
VALID_VERBOSITY_MODES: tuple[str, ...] = ("full", "light", "tldr")
DEFAULT_VERBOSITY: str = "full"


@dataclass(frozen=True)
class VerbosityRow:
    """A per-channel verbosity row from the database.

    Binds a Discord channel or thread ID to a /tone mode that controls how
    much of Claude's process narration reaches that destination. Absence of
    a row is equivalent to `DEFAULT_VERBOSITY` ("full") — the existing
    unfiltered behavior.
    """

    channel_id: int
    mode: str
    created_at: int
    updated_at: int


async def init_schema(conn: aiosqlite.Connection) -> None:
    """Create the schema (idempotent — uses CREATE TABLE IF NOT EXISTS).
    Public so tests/conftest.py can reuse it without duplicating SQL."""
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            cwd TEXT NOT NULL,
            thread_id INTEGER NOT NULL,
            created_at INTEGER NOT NULL,
            last_activity INTEGER NOT NULL
        )
    """)
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            task_id TEXT PRIMARY KEY,
            thread_id INTEGER NOT NULL,
            zellij_pane_id TEXT,
            cwd TEXT NOT NULL,
            status TEXT NOT NULL,
            current_claude_session_id TEXT,
            current_transcript_path TEXT,
            created_at INTEGER NOT NULL,
            last_activity INTEGER NOT NULL,
            provider TEXT NOT NULL DEFAULT 'claude',
            backend_endpoint TEXT,
            backend_credential_file TEXT
        )
    """)
    task_columns = {
        row[1]
        for row in await (
            await conn.execute("PRAGMA table_info(tasks)")
        ).fetchall()
    }
    if "provider" not in task_columns:
        await conn.execute(
            "ALTER TABLE tasks ADD COLUMN "
            "provider TEXT NOT NULL DEFAULT 'claude'"
        )
    if "backend_endpoint" not in task_columns:
        await conn.execute(
            "ALTER TABLE tasks ADD COLUMN backend_endpoint TEXT"
        )
    if "backend_credential_file" not in task_columns:
        await conn.execute(
            "ALTER TABLE tasks ADD COLUMN backend_credential_file TEXT"
        )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tasks_thread_id ON tasks(thread_id)"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tasks_session_id ON tasks(current_claude_session_id)"
    )
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS approval_log (
            request_id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            tool_input_json TEXT NOT NULL,
            decision TEXT NOT NULL,
            decision_reason TEXT NOT NULL,
            decided_at INTEGER NOT NULL,
            FOREIGN KEY (task_id) REFERENCES tasks(task_id)
        )
    """)
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_approval_log_task_id ON approval_log(task_id)"
    )
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS pins (
            channel_id INTEGER PRIMARY KEY,
            cwd TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            last_used_at INTEGER NOT NULL
        )
    """)
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS channel_verbosity (
            channel_id INTEGER PRIMARY KEY,
            mode TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        )
    """)
    # Bridge-side record of auto-allow promotions. Backs two things Weft itself
    # does not track: (1) the TTL — `promoted_at` is when the action was last
    # promoted to `always`, so the precheck can expire stale trust; (2) the
    # first-promotion gate — a row's mere existence (`first_approved_at`) means
    # the one-time human OK was already given for this action, so later
    # re-promotions are automatic. `promoted_at` is NULL while NOT currently
    # promoted (demoted / vetoed / expired); `first_approved_at` is permanent.
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS autonomy_promotions (
            action TEXT PRIMARY KEY,
            first_approved_at INTEGER NOT NULL,
            promoted_at INTEGER
        )
    """)
    await conn.commit()


async def open_db(path: Path = DEFAULT_DB_PATH) -> aiosqlite.Connection:
    """Open SQLite database, initializing schema if needed.

    Creates parent directories if missing. Sets WAL mode for concurrent access.
    Returns a ready-to-use aiosqlite.Connection.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(path)
    await init_schema(conn)
    return conn


async def close_db(conn: aiosqlite.Connection) -> None:
    """Close the database connection."""
    await conn.close()


async def get_session(conn: aiosqlite.Connection, session_id: str) -> SessionRow | None:
    """Retrieve a session row by session_id. Returns None if not found."""
    cursor = await conn.execute(
        "SELECT session_id, cwd, thread_id, created_at, last_activity FROM sessions WHERE session_id = ?",
        (session_id,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return SessionRow(
        session_id=row[0],
        cwd=row[1],
        thread_id=row[2],
        created_at=row[3],
        last_activity=row[4],
    )


async def upsert_session(
    conn: aiosqlite.Connection,
    session_id: str,
    cwd: str,
    thread_id: int,
    *,
    now: int | None = None,
) -> None:
    """Insert or update a session. Bumps last_activity; preserves created_at on conflict."""
    now_val = now or int(time.time())
    await conn.execute(
        """
        INSERT INTO sessions (session_id, cwd, thread_id, created_at, last_activity)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(session_id) DO UPDATE SET
            thread_id=excluded.thread_id,
            last_activity=excluded.last_activity
        """,
        (session_id, cwd, thread_id, now_val, now_val),
    )
    await conn.commit()


async def delete_session(conn: aiosqlite.Connection, session_id: str) -> None:
    """Delete a session row by session_id."""
    await conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    await conn.commit()


async def get_task(conn: aiosqlite.Connection, task_id: str) -> TaskRow | None:
    """Retrieve a task row by task_id. Returns None if not found."""
    cursor = await conn.execute(
        _TASK_SELECT + " WHERE task_id = ?",
        (task_id,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return _task_row(row)


async def get_task_by_thread_id(conn: aiosqlite.Connection, thread_id: int) -> TaskRow | None:
    """Retrieve a task row by thread_id. Returns None if not found."""
    cursor = await conn.execute(
        _TASK_SELECT + " WHERE thread_id = ?",
        (thread_id,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return _task_row(row)


async def get_task_by_session_id(conn: aiosqlite.Connection, session_id: str) -> TaskRow | None:
    """Retrieve a task row by current_claude_session_id. Returns None if not found."""
    cursor = await conn.execute(
        _TASK_SELECT + " WHERE current_claude_session_id = ?",
        (session_id,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return _task_row(row)


async def list_active_tasks(conn: aiosqlite.Connection) -> list[TaskRow]:
    """List all active tasks (status 'spawning' or 'running'), ordered by last_activity DESC."""
    cursor = await conn.execute(
        _TASK_SELECT
        + " WHERE status IN ('spawning', 'running')"
        + " ORDER BY last_activity DESC"
    )
    rows = await cursor.fetchall()
    return [
        _task_row(row)
        for row in rows
    ]


async def upsert_task(
    conn: aiosqlite.Connection,
    task_id: str,
    thread_id: int,
    cwd: str,
    status: str,
    *,
    zellij_pane_id: str | None = None,
    current_claude_session_id: str | None = None,
    current_transcript_path: str | None = None,
    provider: str = "claude",
    backend_endpoint: str | None = None,
    backend_credential_file: str | None = None,
    now: int | None = None,
) -> None:
    """Insert or update a task. Bumps last_activity; preserves created_at on conflict."""
    now_val = now or int(time.time())
    await conn.execute(
        """
        INSERT INTO tasks (
            task_id, thread_id, zellij_pane_id, cwd, status,
            current_claude_session_id, current_transcript_path,
            created_at, last_activity, provider, backend_endpoint,
            backend_credential_file
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(task_id) DO UPDATE SET
            thread_id=excluded.thread_id,
            zellij_pane_id=excluded.zellij_pane_id,
            status=excluded.status,
            current_claude_session_id=excluded.current_claude_session_id,
            current_transcript_path=excluded.current_transcript_path,
            last_activity=excluded.last_activity,
            provider=excluded.provider,
            backend_endpoint=excluded.backend_endpoint,
            backend_credential_file=excluded.backend_credential_file
        """,
        (
            task_id,
            thread_id,
            zellij_pane_id,
            cwd,
            status,
            current_claude_session_id,
            current_transcript_path,
            now_val,
            now_val,
            provider,
            backend_endpoint,
            backend_credential_file,
        ),
    )
    await conn.commit()


async def delete_task(conn: aiosqlite.Connection, task_id: str) -> None:
    """Delete a task row by task_id and cascade-delete from approval_log."""
    await conn.execute("DELETE FROM approval_log WHERE task_id = ?", (task_id,))
    await conn.execute("DELETE FROM tasks WHERE task_id = ?", (task_id,))
    await conn.commit()


async def log_approval(
    conn: aiosqlite.Connection,
    request_id: str,
    task_id: str,
    tool_name: str,
    tool_input_json: str,
    decision: str,
    decision_reason: str,
    *,
    now: int | None = None,
) -> None:
    """Insert or replace an approval log entry."""
    now_val = now or int(time.time())
    await conn.execute(
        """
        INSERT OR REPLACE INTO approval_log (request_id, task_id, tool_name, tool_input_json, decision, decision_reason, decided_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (request_id, task_id, tool_name, tool_input_json, decision, decision_reason, now_val),
    )
    await conn.commit()


async def list_approvals_for_task(conn: aiosqlite.Connection, task_id: str) -> list[ApprovalLogRow]:
    """List approval log entries for a task, ordered by decided_at ASC."""
    cursor = await conn.execute(
        "SELECT request_id, task_id, tool_name, tool_input_json, decision, decision_reason, decided_at FROM approval_log WHERE task_id = ? ORDER BY decided_at ASC",
        (task_id,),
    )
    rows = await cursor.fetchall()
    return [
        ApprovalLogRow(
            request_id=row[0],
            task_id=row[1],
            tool_name=row[2],
            tool_input_json=row[3],
            decision=row[4],
            decision_reason=row[5],
            decided_at=row[6],
        )
        for row in rows
    ]


async def list_all_approvals(conn: aiosqlite.Connection) -> list[ApprovalLogRow]:
    """List every approval_log entry across all tasks, ordered by decided_at ASC.

    Backs the autonomy tripwire report (`bridge autonomy-metrics`), which needs the
    whole decision history — manual, auto, and post-hoc vetoes — not one task's slice.
    """
    cursor = await conn.execute(
        "SELECT request_id, task_id, tool_name, tool_input_json, decision, decision_reason, decided_at FROM approval_log ORDER BY decided_at ASC"
    )
    rows = await cursor.fetchall()
    return [
        ApprovalLogRow(
            request_id=row[0],
            task_id=row[1],
            tool_name=row[2],
            tool_input_json=row[3],
            decision=row[4],
            decision_reason=row[5],
            decided_at=row[6],
        )
        for row in rows
    ]


async def mark_promoted(
    conn: aiosqlite.Connection, action: str, *, now: int | None = None
) -> None:
    """Record that `action` is auto-allow promoted as of `now`.

    Sets `first_approved_at` on the first promotion (the durable first-promotion
    -gate-cleared marker) and refreshes `promoted_at` to `now` every time (the
    TTL clock). On a re-promotion the existing `first_approved_at` is preserved.
    """
    now_val = now or int(time.time())
    await conn.execute(
        """
        INSERT INTO autonomy_promotions (action, first_approved_at, promoted_at)
        VALUES (?, ?, ?)
        ON CONFLICT(action) DO UPDATE SET promoted_at = excluded.promoted_at
        """,
        (action, now_val, now_val),
    )
    await conn.commit()


async def clear_promotion(conn: aiosqlite.Connection, action: str) -> None:
    """Mark `action` as no longer actively promoted (demoted / vetoed / expired).

    Nulls `promoted_at` but PRESERVES `first_approved_at`, so the first-promotion
    gate stays cleared — a later re-earn promotes automatically without re-asking.
    No-op if there is no row.
    """
    await conn.execute(
        "UPDATE autonomy_promotions SET promoted_at = NULL WHERE action = ?",
        (action,),
    )
    await conn.commit()


async def get_promoted_at(conn: aiosqlite.Connection, action: str) -> int | None:
    """Return when `action` was last promoted to `always`, or None if it has no
    row or is not currently promoted (`promoted_at` is NULL)."""
    cursor = await conn.execute(
        "SELECT promoted_at FROM autonomy_promotions WHERE action = ?",
        (action,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return row[0]


async def has_cleared_promotion_gate(conn: aiosqlite.Connection, action: str) -> bool:
    """True if the first-promotion gate has ever been cleared for `action` (a row
    exists), so a promotion can be applied automatically without re-prompting."""
    cursor = await conn.execute(
        "SELECT 1 FROM autonomy_promotions WHERE action = ?",
        (action,),
    )
    return (await cursor.fetchone()) is not None


async def get_pin(conn: aiosqlite.Connection, channel_id: int) -> PinRow | None:
    """Retrieve a pin by channel_id. Returns None if not pinned."""
    cursor = await conn.execute(
        "SELECT channel_id, cwd, created_at, last_used_at FROM pins WHERE channel_id = ?",
        (channel_id,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return PinRow(channel_id=row[0], cwd=row[1], created_at=row[2], last_used_at=row[3])


async def upsert_pin(
    conn: aiosqlite.Connection,
    channel_id: int,
    cwd: str,
    *,
    now: int | None = None,
) -> None:
    """Insert or update a pin. Bumps last_used_at; preserves created_at on conflict."""
    now_val = now or int(time.time())
    await conn.execute(
        """
        INSERT INTO pins (channel_id, cwd, created_at, last_used_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(channel_id) DO UPDATE SET
            cwd=excluded.cwd,
            last_used_at=excluded.last_used_at
        """,
        (channel_id, cwd, now_val, now_val),
    )
    await conn.commit()


async def touch_pin(conn: aiosqlite.Connection, channel_id: int, *, now: int | None = None) -> None:
    """Bump last_used_at without changing cwd. No-op if the pin doesn't exist."""
    now_val = now or int(time.time())
    await conn.execute(
        "UPDATE pins SET last_used_at = ? WHERE channel_id = ?",
        (now_val, channel_id),
    )
    await conn.commit()


async def delete_pin(conn: aiosqlite.Connection, channel_id: int) -> bool:
    """Delete a pin. Returns True if a row was deleted, False if no pin existed."""
    cursor = await conn.execute("DELETE FROM pins WHERE channel_id = ?", (channel_id,))
    await conn.commit()
    return cursor.rowcount > 0


async def list_pins(conn: aiosqlite.Connection) -> list[PinRow]:
    """List all pins, ordered by last_used_at DESC."""
    cursor = await conn.execute(
        "SELECT channel_id, cwd, created_at, last_used_at FROM pins ORDER BY last_used_at DESC"
    )
    rows = await cursor.fetchall()
    return [
        PinRow(channel_id=row[0], cwd=row[1], created_at=row[2], last_used_at=row[3])
        for row in rows
    ]


async def get_verbosity_row(
    conn: aiosqlite.Connection, channel_id: int
) -> VerbosityRow | None:
    """Retrieve a verbosity row by channel_id. Returns None if unset."""
    cursor = await conn.execute(
        "SELECT channel_id, mode, created_at, updated_at FROM channel_verbosity WHERE channel_id = ?",
        (channel_id,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return VerbosityRow(channel_id=row[0], mode=row[1], created_at=row[2], updated_at=row[3])


async def get_verbosity_mode(
    conn: aiosqlite.Connection, channel_id: int
) -> str:
    """Return the effective verbosity mode for a channel.

    Falls back to DEFAULT_VERBOSITY when no row exists or when a stored
    value is not in VALID_VERBOSITY_MODES (defense against legacy values
    if the table ever gains modes the caller doesn't know about).
    """
    row = await get_verbosity_row(conn, channel_id)
    if row is None or row.mode not in VALID_VERBOSITY_MODES:
        return DEFAULT_VERBOSITY
    return row.mode


async def upsert_verbosity(
    conn: aiosqlite.Connection,
    channel_id: int,
    mode: str,
    *,
    now: int | None = None,
) -> None:
    """Insert or update a verbosity row. Bumps updated_at; preserves created_at on conflict."""
    if mode not in VALID_VERBOSITY_MODES:
        raise ValueError(
            f"invalid verbosity mode {mode!r}; must be one of {VALID_VERBOSITY_MODES}"
        )
    now_val = now or int(time.time())
    await conn.execute(
        """
        INSERT INTO channel_verbosity (channel_id, mode, created_at, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(channel_id) DO UPDATE SET
            mode=excluded.mode,
            updated_at=excluded.updated_at
        """,
        (channel_id, mode, now_val, now_val),
    )
    await conn.commit()


async def delete_verbosity(conn: aiosqlite.Connection, channel_id: int) -> bool:
    """Delete a verbosity row. Returns True if a row was deleted, False if unset."""
    cursor = await conn.execute(
        "DELETE FROM channel_verbosity WHERE channel_id = ?", (channel_id,)
    )
    await conn.commit()
    return cursor.rowcount > 0


async def list_verbosity(conn: aiosqlite.Connection) -> list[VerbosityRow]:
    """List all verbosity rows, ordered by updated_at DESC."""
    cursor = await conn.execute(
        "SELECT channel_id, mode, created_at, updated_at FROM channel_verbosity ORDER BY updated_at DESC"
    )
    rows = await cursor.fetchall()
    return [
        VerbosityRow(channel_id=row[0], mode=row[1], created_at=row[2], updated_at=row[3])
        for row in rows
    ]

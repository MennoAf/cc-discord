"""CLI entrypoints for the bridge daemon."""

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import click

import bridge
from bridge import metrics, state
from bridge.build_info import build_id
from bridge.tasks import HOOKS_DIR
from bridge.bot import Bot
from bridge.secrets import SECRETS_FILE, SecretsError, load_secrets, write_secrets, Secrets, secrets_file_perms
from bridge.server import serve as serve_server
from bridge.zellij import SESSION_NAME as ZELLIJ_SESSION_NAME

logger = logging.getLogger(__name__)

# Token validation timeout in seconds (extracted as constant for test monkeypatching)
_TOKEN_VALIDATION_TIMEOUT = 15

# --- reset command configuration -------------------------------------------
# launchd labels + plist dir for the daemon and its phantom zellij client.
# Overridable via env so non-default installs still work; defaults match the
# macOS LaunchAgents shipped in packaging/.
_BRIDGE_LAUNCHD_LABEL = os.environ.get("BRIDGE_LAUNCHD_LABEL", "local.claude-discord-bridge")
_PHANTOM_LAUNCHD_LABEL = os.environ.get("BRIDGE_PHANTOM_LAUNCHD_LABEL", "local.claude-discord-phantom")
_LAUNCH_AGENTS_DIR = Path.home() / "Library" / "LaunchAgents"
_STATE_DB = Path.home() / ".local" / "state" / "claude-discord-bridge" / "state.db"
# How long `reset` waits for the daemon to reconnect to Discord after restart.
_RESET_HEALTH_TIMEOUT = 30


async def _validate_token_and_post_test(secrets: Secrets) -> bool:
    """Validate token by starting bot and posting a test message.

    Returns True if validation succeeds (bot ready and message posted).
    Returns False if timeout waiting for bot to become ready.
    """
    bot = Bot(secrets.bot_token, secrets.channel_id)
    try:
        await bot.start()

        # Wait up to _TOKEN_VALIDATION_TIMEOUT seconds for bot to become ready
        start_time = asyncio.get_running_loop().time()
        while asyncio.get_running_loop().time() - start_time < _TOKEN_VALIDATION_TIMEOUT:
            if bot.is_ready:
                # Post confirmation message to channel root (no thread)
                await bot.post("✅ claude-discord-bridge init succeeded — you'll see future notifications here.")
                return True
            await asyncio.sleep(0.1)

        # Timeout reached
        return False
    finally:
        await bot.close()


@click.group()
def cli() -> None:
    """Claude Code <-> Discord bridge daemon."""
    pass


@cli.command("build-id")
def print_build_id() -> None:
    """Print source identity for verified installation and restart checks."""
    click.echo(build_id())


@cli.command()
def init() -> None:
    """Interactive bootstrap: collect bot token and channel ID, write secrets file.

    Prompts for:
    - DISCORD_BOT_TOKEN (hidden input)
    - DISCORD_CHANNEL_ID (validated as positive integer)

    Writes to ~/.config/claude-discord-bridge/secrets.json (mode 0600).
    """
    click.echo("Welcome to the Claude Code <-> Discord bridge.")
    click.echo()
    click.echo(
        "This wizard will set up the bridge to post messages to Discord. "
        "You'll need:"
    )
    click.echo("  - A Discord bot token (from Discord Developer Portal)")
    click.echo("  - A Discord channel ID (from a text channel you own)")
    click.echo()

    # Resolve secrets path from env var for testability
    secrets_path = Path(os.environ.get("BRIDGE_SECRETS_PATH", str(SECRETS_FILE)))

    # Check if file already exists
    if secrets_path.exists():
        if not click.confirm(
            f"Secrets file already exists at {secrets_path}. Overwrite?",
            abort=True,
        ):
            return

    # Prompt for bot token (hidden)
    bot_token = click.prompt(
        "DISCORD_BOT_TOKEN", hide_input=True, confirmation_prompt=False
    )

    # Prompt for channel ID (with validation)
    while True:
        channel_id_input = click.prompt("DISCORD_CHANNEL_ID")
        try:
            channel_id = int(channel_id_input)
            if channel_id <= 0:
                click.echo("Channel ID must be a positive integer.")
                continue
            break
        except ValueError:
            click.echo("Channel ID must be a positive integer.")

    # Print reminders before writing
    click.echo()
    click.echo("Important reminders:")
    click.echo(
        "1. You must enable Privileged Gateway Intent: Message Content for the bot at"
    )
    click.echo("   Discord Developer Portal > Applications > [your app] > Bot")
    click.echo()
    click.echo(
        "2. The bot must be a member of the guild containing channel ID {0}".format(
            channel_id
        )
    )
    click.echo("   and have these permissions:")
    click.echo("   - View Channel")
    click.echo("   - Send Messages")
    click.echo("   - Create Public Threads")
    click.echo("   - Manage Channels  (required for /pin; safe to omit if you won't use it)")
    click.echo()

    # Write secrets
    secrets = Secrets(bot_token=bot_token, channel_id=channel_id)
    write_secrets(secrets, path=secrets_path)

    # Verify mode
    perms = stat.S_IMODE(secrets_path.stat().st_mode)
    if perms != 0o600:
        # Delete the dangling permissive file before failing
        secrets_path.unlink()
        click.echo(
            f"Error: file mode is {oct(perms)}, expected 0o600. "
            f"Secrets file deleted. Please check your filesystem settings.",
            err=True
        )
        sys.exit(1)

    # Validate token and channel by connecting to Discord
    click.echo()
    click.echo("Validating token and channel...")
    try:
        success = asyncio.run(_validate_token_and_post_test(secrets))
        if not success:
            click.echo(
                "Error: could not connect — check token/intents/network",
                err=True
            )
            sys.exit(2)
    except Exception as e:
        click.echo(
            f"Error: could not connect — check token/intents/network ({e})",
            err=True
        )
        sys.exit(2)

    click.echo()
    click.echo(
        f"Wrote secrets to {secrets_path} (mode 0600). "
        "Start the daemon with:"
    )
    click.echo("  claude-discord-bridge serve")
    click.echo()
    click.echo(
        "Or use the systemd unit at:"
    )
    click.echo("  packaging/claude-discord-bridge.service")


@cli.command()
@click.option(
    "--host",
    default="127.0.0.1",
    help="Host to bind to (default: 127.0.0.1)",
)
@click.option(
    "--port",
    default=8787,
    type=int,
    help="Port to bind to (default: 8787)",
)
def serve(host: str, port: int) -> None:
    """Run the bridge daemon.

    Loads secrets from ~/.config/claude-discord-bridge/secrets.json and starts
    the HTTP server + Discord bot.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Resolve secrets path from env var for testability
    secrets_path = Path(os.environ.get("BRIDGE_SECRETS_PATH", str(SECRETS_FILE)))

    try:
        secrets = load_secrets(path=secrets_path)
    except SecretsError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)

    asyncio.run(serve_server(secrets, host=host, port=port))


@cli.command()
def doctor() -> None:
    """Run diagnostic checks on the bridge setup.

    Checks:
    - Secrets file present and mode 0600
    - Bridge daemon health and bot connectivity
    - Settings.json hooks point to bridge scripts
    - Skill symlink setup

    Exit 0 if all checks pass (ok) or warn. Exit 1 if any check fails.
    """
    failed = False
    warned = False

    # Resolve secrets path from env var for testability
    secrets_path = Path(os.environ.get("BRIDGE_SECRETS_PATH", str(SECRETS_FILE)))

    # Check 1: Secrets file present
    if not secrets_path.exists():
        click.echo(f"[fail] Secrets file present — {secrets_path} not found", err=True)
        failed = True
    else:
        click.echo(f"[ok] Secrets file present — {secrets_path}")

    # Check 2: Secrets file mode 0600
    if secrets_path.exists():
        perms = secrets_file_perms(secrets_path)
        if perms is None or perms != 0o600:
            click.echo(f"[fail] Secrets file mode 0600 — {oct(perms)} found", err=True)
            failed = True
        else:
            click.echo("[ok] Secrets file mode 0600")

    # Check 3: Daemon health
    bridge_url = os.environ.get("BRIDGE_URL", "http://127.0.0.1:8787")
    try:
        health_url = f"{bridge_url}/v1/health"
        req = urllib.request.Request(health_url)
        response = urllib.request.urlopen(req, timeout=2)
        data = json.loads(response.read().decode("utf-8"))
        if response.status == 200 and data.get("healthy", data.get("bot_connected")) is True:
            click.echo(f"[ok] Daemon health — {bridge_url}/v1/health returns bot_connected: true")
        elif response.status == 200 and data.get("bot_connected") is False:
            click.echo(f"[warn] Daemon health — {bridge_url}/v1/health returns bot_connected: false", err=True)
            warned = True
        else:
            click.echo(f"[fail] Daemon health — {bridge_url}/v1/health returned unexpected status", err=True)
            failed = True
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            data = json.loads(exc.read().decode("utf-8"))
            degraded = [
                item.get("session_id") for item in data.get("backend_sessions", [])
                if item.get("status") != "healthy"
            ]
            click.echo(f"[fail] Daemon delivery degraded — sessions: {degraded}", err=True)
        else:
            click.echo(f"[fail] Daemon health — HTTP {exc.code}", err=True)
        failed = True
    except Exception as e:
        click.echo(f"[fail] Daemon health — {bridge_url}/v1/health unreachable ({type(e).__name__})", err=True)
        failed = True

    # Check 4: Settings.json hooks
    settings_path = Path.home() / ".claude" / "settings.json"
    if settings_path.exists():
        try:
            settings_data = json.loads(settings_path.read_text())
            hooks = settings_data.get("hooks", {})

            # Compute expected hook paths at runtime. Use the same resolution as
            # the runtime (tasks.HOOKS_DIR) so BRIDGE_HOOKS_DIR is honored —
            # otherwise doctor checks the package-relative path and false-reports
            # under `uv tool install` (the wheel doesn't ship hooks/).
            expected_hooks_dir = HOOKS_DIR
            expected_stop_path = str(expected_hooks_dir / "notify-stop.py")
            expected_notif_path = str(expected_hooks_dir / "notify-notification.py")

            hooks_ok = True

            # Check Stop matcher
            stop_found = False
            for stop_matcher in hooks.get("Stop", []):
                for hook_spec in stop_matcher.get("hooks", []):
                    cmd = hook_spec.get("command", "")
                    if expected_stop_path in cmd:
                        stop_found = True
                        break

            if not stop_found:
                click.echo("[fail] Settings.json hooks — Stop matcher missing or incorrect", err=True)
                hooks_ok = False

            # Check Notification matcher
            notif_found = False
            for notif_matcher in hooks.get("Notification", []):
                for hook_spec in notif_matcher.get("hooks", []):
                    cmd = hook_spec.get("command", "")
                    if expected_notif_path in cmd:
                        notif_found = True
                        break

            if not notif_found:
                click.echo("[fail] Settings.json hooks — Notification matcher missing or incorrect", err=True)
                hooks_ok = False

            if hooks_ok:
                click.echo("[ok] Settings.json hooks — Stop and Notification matchers configured")
            else:
                failed = True
        except Exception as e:
            click.echo(f"[fail] Settings.json hooks — error reading {settings_path}: {e}", err=True)
            failed = True
    else:
        click.echo(f"[warn] Settings.json hooks — {settings_path} not found (skipping)", err=True)
        warned = True

    # Check 5: Skill symlink
    skill_path = Path.home() / ".claude" / "skills" / "ask-discord" / "SKILL.md"
    if skill_path.exists():
        # Check if it's a symlink to the repo or a copy with matching content
        repo_skill_path = Path(bridge.__file__).parent.parent.parent / "skills" / "SKILL.md"
        if skill_path.is_symlink():
            target = skill_path.resolve()
            if repo_skill_path.exists() and target == repo_skill_path.resolve():
                click.echo(f"[ok] Skill symlink — {skill_path} → {target}")
            else:
                click.echo(f"[warn] Skill symlink — {skill_path} symlink target mismatch", err=True)
                warned = True
        else:
            # Check if it's a copy with same content
            if repo_skill_path.exists() and skill_path.read_text() == repo_skill_path.read_text():
                click.echo(f"[ok] Skill symlink — {skill_path} (copy of {repo_skill_path})")
            else:
                click.echo(f"[warn] Skill symlink — {skill_path} exists but is not a symlink", err=True)
                warned = True
    else:
        click.echo(f"[warn] Skill symlink — {skill_path} not found", err=True)
        warned = True

    # Check 6: zellij installed
    try:
        result = subprocess.run(["zellij", "--version"], capture_output=True, timeout=5, text=True)
        if result.returncode == 0:
            version_line = result.stdout.strip().split("\n")[0] if result.stdout else "zellij"
            click.echo(f"[ok] zellij CLI — {version_line}")
        else:
            click.echo(f"[fail] zellij CLI — exited with status {result.returncode}", err=True)
            failed = True
    except FileNotFoundError:
        path_env = os.environ.get("PATH", "(not set)")
        click.echo(f"[fail] zellij CLI — not installed (PATH = {path_env})", err=True)
        failed = True
    except subprocess.TimeoutExpired:
        click.echo("[fail] zellij CLI — timeout checking version", err=True)
        failed = True
    except Exception as e:
        click.echo(f"[fail] zellij CLI — error: {e}", err=True)
        failed = True

    # Check 7: bridge zellij session exists
    try:
        result = subprocess.run(["zellij", "list-sessions"], capture_output=True, timeout=5, text=True)
        if ZELLIJ_SESSION_NAME in result.stdout:
            click.echo(f"[ok] zellij session `{ZELLIJ_SESSION_NAME}` — running")
        else:
            click.echo(
                f"[warn] zellij session `{ZELLIJ_SESSION_NAME}` — not running yet "
                "(will be created on first /start)",
                err=True,
            )
            warned = True
    except FileNotFoundError:
        click.echo(f"[warn] zellij session `{ZELLIJ_SESSION_NAME}` — cannot check (zellij not installed)", err=True)
        warned = True
    except subprocess.TimeoutExpired:
        click.echo(f"[warn] zellij session `{ZELLIJ_SESSION_NAME}` — timeout checking sessions", err=True)
        warned = True
    except Exception as e:
        click.echo(f"[warn] zellij session `{ZELLIJ_SESSION_NAME}` — error: {e}", err=True)
        warned = True

    # Check 8: task-settings dir writable
    task_settings_dir = Path.home() / ".local" / "state" / "claude-discord-bridge" / "task-settings"
    try:
        task_settings_dir.mkdir(parents=True, exist_ok=True)
        # Try to write a temp file
        with tempfile.NamedTemporaryFile(dir=task_settings_dir, delete=True):
            pass
        click.echo(f"[ok] task-settings dir — {task_settings_dir}")
    except PermissionError:
        click.echo(f"[fail] task-settings dir — not writable ({task_settings_dir})", err=True)
        failed = True
    except Exception as e:
        click.echo(f"[fail] task-settings dir — error: {e}", err=True)
        failed = True

    # Check 9: hook scripts present and executable. Listed here:
    #   - notify-stop / notify-notification: registered in the user's global
    #     ~/.claude/settings.json (verified earlier in checks 5-6).
    #   - event / pretooluse-approve: injected per-task by `_write_task_settings`.
    # HOOKS_DIR honors BRIDGE_HOOKS_DIR (the runtime resolution); the wheel does
    # not ship hooks/, so a `uv tool install` deployment must set it.
    hooks_dir = HOOKS_DIR
    hooks_env_set = bool(os.environ.get("BRIDGE_HOOKS_DIR"))
    hook_scripts = [
        "notify-stop.py",
        "notify-notification.py",
        "event.py",
        "pretooluse-approve.py",
    ]
    for script_name in hook_scripts:
        script_path = hooks_dir / script_name
        if script_path.exists() and os.access(script_path, os.X_OK):
            click.echo(f"[ok] hook script — {script_name}")
        else:
            if not script_path.exists():
                hint = (
                    ""
                    if hooks_env_set
                    else "  (set BRIDGE_HOOKS_DIR to your checkout's hooks/ — "
                    "the wheel doesn't ship it under `uv tool install`)"
                )
                click.echo(
                    f"[fail] hook script — {script_name} missing at {hooks_dir}{hint}",
                    err=True,
                )
            else:
                click.echo(f"[fail] hook script — {script_name} not executable", err=True)
            failed = True

    # Check 10: claude on PATH
    try:
        result = subprocess.run(["which", "claude"], capture_output=True, timeout=2, text=True)
        if result.returncode == 0:
            claude_path = result.stdout.strip()
            click.echo(f"[ok] claude CLI — {claude_path}")
        else:
            click.echo("[warn] claude CLI — not on PATH (the daemon's spawned shells must have it)", err=True)
            warned = True
    except FileNotFoundError:
        click.echo("[warn] claude CLI — 'which' not found; cannot check PATH", err=True)
        warned = True
    except subprocess.TimeoutExpired:
        click.echo("[warn] claude CLI — timeout checking PATH", err=True)
        warned = True
    except Exception as e:
        click.echo(f"[warn] claude CLI — error: {e}", err=True)
        warned = True

    # Check 11: Gosling hook commands. These are injected into every
    # Discord-driven task's settings, but remain a warning so the core bridge
    # can still start while an operator is installing the companion package.
    gosling_missing = [
        command for command in (
            "gosling-pretooluse",
            "gosling-posttooluse",
            "gosling-veto",
        )
        if shutil.which(command) is None
    ]
    if gosling_missing:
        click.echo(
            "[warn] Gosling hooks — missing from PATH: "
            + ", ".join(gosling_missing)
            + "; install Gosling before starting Discord-driven tasks",
            err=True,
        )
        warned = True
    else:
        click.echo("[ok] Gosling hooks — pre/post/veto commands on PATH")

    # Final summary
    click.echo()
    if failed:
        click.echo("Doctor: some checks failed. Please fix the issues above.", err=True)
        sys.exit(1)
    elif warned:
        click.echo("Doctor: checks complete with warnings. Bridge may work but check the above.", err=True)
        sys.exit(0)
    else:
        click.echo("Doctor: all checks passed. Bridge is ready.")
        sys.exit(0)


def _bridge_url() -> str:
    return os.environ.get("BRIDGE_URL", "http://127.0.0.1:8787")


def _get_health(timeout: float = 2.0) -> dict | None:
    """Return the daemon's /v1/health payload, or None if unreachable."""
    try:
        with urllib.request.urlopen(f"{_bridge_url()}/v1/health", timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def _launchd_domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, timeout=15)


def _stop_service(label: str) -> None:
    """Bring a launchd job down and keep it down. Tolerant if already absent."""
    res = _launchctl("bootout", f"{_launchd_domain()}/{label}")
    if res.returncode == 0:
        click.echo(f"[ok] stopped {label}")
    else:
        # A non-zero rc here is almost always "not loaded" (rc 3/113), which is
        # the state we want anyway. Real failures surface on the restart below.
        click.echo(f"[ok] {label} already stopped")


def _start_service(label: str) -> bool:
    """Load a launchd job from its plist. Returns True on success."""
    plist = _LAUNCH_AGENTS_DIR / f"{label}.plist"
    if not plist.exists():
        click.echo(f"[fail] {label} — plist not found at {plist}; cannot start", err=True)
        return False
    res = _launchctl("bootstrap", _launchd_domain(), str(plist))
    if res.returncode == 0:
        click.echo(f"[ok] started {label}")
        return True
    # Already loaded (race / partial bootout)? Force a kill-restart instead.
    ks = _launchctl("kickstart", "-k", f"{_launchd_domain()}/{label}")
    if ks.returncode == 0:
        click.echo(f"[ok] restarted {label}")
        return True
    err = res.stderr.strip() or ks.stderr.strip() or "unknown error"
    click.echo(f"[fail] {label} — start failed: {err}", err=True)
    return False


def _teardown_zellij_session() -> None:
    """Kill + delete the bridge's zellij session, reaping any Claude panes inside."""
    subprocess.run(
        ["zellij", "kill-session", ZELLIJ_SESSION_NAME],
        capture_output=True, text=True, timeout=10,
    )
    res = subprocess.run(
        ["zellij", "delete-session", ZELLIJ_SESSION_NAME, "--force"],
        capture_output=True, text=True, timeout=10,
    )
    if "successfully deleted" in (res.stdout + res.stderr) or res.returncode == 0:
        click.echo(f"[ok] cleared zellij session `{ZELLIJ_SESSION_NAME}`")
    else:
        # Most common reason for a non-zero rc: the session didn't exist.
        click.echo(f"[ok] zellij session `{ZELLIJ_SESSION_NAME}` already clear")


def _clean_state_db() -> None:
    """Back up state.db, then clear stale tasks/sessions. Pins are preserved.

    This is the heart of the fix: on restart the daemon re-adopts any 'running'
    task whose zellij pane still exists — even if the Claude process inside that
    pane has died — and relays Discord messages into the dead pane. Clearing the
    rows forces a fresh, properly-bound spawn on the next message.
    """
    if not _STATE_DB.exists():
        click.echo(f"[warn] state db not found at {_STATE_DB}; skipping DB clean", err=True)
        return

    backup = _STATE_DB.with_name(f"state.db.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(_STATE_DB, backup)
    click.echo(f"[ok] backed up state db → {backup.name}")

    conn = sqlite3.connect(_STATE_DB)
    conn.isolation_level = None  # autocommit — required for VACUUM
    try:
        tasks = conn.execute("DELETE FROM tasks").rowcount
        sessions = conn.execute("DELETE FROM sessions").rowcount
        pins = conn.execute("SELECT COUNT(*) FROM pins").fetchone()[0]
        conn.execute("VACUUM")
    finally:
        conn.close()
    click.echo(
        f"[ok] cleared {tasks} task row(s), {sessions} session row(s); "
        f"{pins} pin(s) preserved"
    )

    # Keep only the 10 most recent backups.
    backups = sorted(_STATE_DB.parent.glob("state.db.bak-*"))
    for old in backups[:-10]:
        old.unlink(missing_ok=True)


@cli.command()
@click.option("--yes", "-y", is_flag=True, help="Skip the confirmation prompt.")
@click.option(
    "--keep-db",
    is_flag=True,
    help="Don't clear stale task/session rows (process + session restart only).",
)
def reset(yes: bool, keep_db: bool) -> None:
    """Hard-reboot the bridge: stop daemon + phantom, tear down the zellij session
    and stale task state, then restart clean.

    Use this when Discord messages stop getting responses. The usual cause is a
    daemon restart re-adopting panes whose Claude process has since died, so
    messages get typed into dead panes. Restarting the daemon alone doesn't fix
    it — the long-lived zellij session (held open by the phantom) preserves the
    dead panes across the restart. This command clears the session too, so the
    next message spawns a fresh, properly-bound Claude session.

    Pins (channel → project mappings) are always preserved; the state DB is
    backed up before any rows are cleared.
    """
    # Safety: never tear down the session we're running inside.
    if os.environ.get("ZELLIJ_SESSION_NAME") == ZELLIJ_SESSION_NAME:
        click.echo(
            f"[fail] Refusing to reset from inside the `{ZELLIJ_SESSION_NAME}` "
            "zellij session it would tear down. Run this from a normal terminal.",
            err=True,
        )
        sys.exit(1)

    if sys.platform != "darwin":
        click.echo(
            "[fail] `reset` currently supports macOS (launchd) only. "
            "On Linux, restart the systemd units manually.",
            err=True,
        )
        sys.exit(1)

    if not yes:
        click.echo("This will:")
        click.echo(f"  - stop the daemon and phantom ({_BRIDGE_LAUNCHD_LABEL}, {_PHANTOM_LAUNCHD_LABEL})")
        click.echo(f"  - kill the `{ZELLIJ_SESSION_NAME}` zellij session and any Claude sessions inside it")
        if not keep_db:
            click.echo("  - clear stale task/session rows from the state DB (pins preserved; backup taken)")
        click.echo("  - restart the daemon and phantom")
        click.echo()
        if not click.confirm("Proceed?"):
            click.echo("Aborted.")
            sys.exit(1)

    click.echo()
    click.echo("== stopping services ==")
    _stop_service(_BRIDGE_LAUNCHD_LABEL)
    _stop_service(_PHANTOM_LAUNCHD_LABEL)
    time.sleep(1)

    click.echo("== clearing zellij session ==")
    _teardown_zellij_session()

    if not keep_db:
        click.echo("== cleaning state DB ==")
        _clean_state_db()

    click.echo("== restarting services ==")
    started = _start_service(_BRIDGE_LAUNCHD_LABEL)
    connected = False
    if started:
        click.echo(f"   waiting up to {_RESET_HEALTH_TIMEOUT}s for the Discord gateway…")
        deadline = time.time() + _RESET_HEALTH_TIMEOUT
        while time.time() < deadline:
            health = _get_health()
            if health and health.get("bot_connected") is True:
                connected = True
                break
            time.sleep(1)
        if connected:
            click.echo("[ok] daemon healthy — bot_connected: true")
        else:
            click.echo(
                f"[warn] daemon did not report bot_connected within {_RESET_HEALTH_TIMEOUT}s",
                err=True,
            )
    # Phantom re-attaches once the daemon has recreated the session; KeepAlive +
    # ThrottleInterval means it retries on its own, but start it explicitly.
    _start_service(_PHANTOM_LAUNCHD_LABEL)

    click.echo()
    if connected:
        click.echo(
            "Reset complete. Bridge is up and connected — send a message in any "
            "pinned channel to spawn a fresh session."
        )
        sys.exit(0)
    click.echo(
        "Reset finished, but the daemon isn't reporting a healthy connection yet. "
        "Run `claude-discord-bridge doctor` in a few seconds.",
        err=True,
    )
    sys.exit(1)


@cli.command(name="autonomy-metrics")
@click.option(
    "--db",
    "db_path",
    default=None,
    help=f"Path to the state DB (default: {state.DEFAULT_DB_PATH}).",
)
def autonomy_metrics(db_path: str | None) -> None:
    """Report the §9 trust-compression tripwire from the approval log.

    Reads every decision in `approval_log` and prints manual-fraction (with its
    first-half→second-half trend), regret-rate, modified-fraction, and a
    per-category breakdown — the falsifiable readout for the dogfood.
    """
    path = Path(db_path) if db_path else state.DEFAULT_DB_PATH
    if not path.exists():
        click.echo(f"[warn] state db not found at {path} — nothing to report.", err=True)
        sys.exit(1)

    async def _run() -> str:
        conn = await state.open_db(path)
        try:
            rows = await state.list_all_approvals(conn)
        finally:
            await state.close_db(conn)
        return metrics.format_report(metrics.compute_metrics(rows))

    click.echo(asyncio.run(_run()))


def main() -> None:
    """Entry point for the CLI (referenced by pyproject.toml [project.scripts])."""
    cli()

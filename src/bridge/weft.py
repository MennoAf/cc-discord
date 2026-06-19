"""Best-effort tee of approval decisions into Weft's calibration surface.

Each ✅/❌ the user reacts on Discord is a judgment about whether an agent's
tool call was acceptable. Weft already has a native home for exactly that signal:
`weft_calibrate(action_category, action_description, outcome)` records the
decision *and* auto-evaluates whether the action_category warrants an autonomy
tier promotion/demotion from recent history. That is the spike's "judgment dial"
— so the bridge does not compute aggregates itself; it just tees each decision
in and lets Weft do the calibration math. A future PreToolUse hook can then read
`weft_autonomy_check(tool_name)` to auto-allow high-tier tools without a round-trip.

Weft is reached over its HTTP MCP endpoint (FastMCP streamable HTTP). The wire
protocol is: POST `initialize` → capture the `mcp-session-id` response header →
POST `notifications/initialized` → POST `tools/call`. Responses are SSE-framed
(`event: message\\ndata: {json}`). This client caches the session id and
re-handshakes once on a session error.

Everything here is best-effort: a Weft outage must never block or break the
approval path. Failures are logged and swallowed — calibrate() never raises.
This mirrors the established Weft dispatch-chain idiom (best-effort, never raises).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shlex
from pathlib import Path
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

# Config sources, in priority order: explicit env, then the global Claude MCP
# config (the same source this machine's Claude Code uses to reach Weft).
WEFT_MCP_URL_ENV = "WEFT_MCP_URL"
WEFT_MCP_TOKEN_ENV = "WEFT_MCP_TOKEN"
WEFT_PROJECT_ENV = "WEFT_CALIBRATE_PROJECT"
_GLOBAL_CLAUDE_CONFIG = Path.home() / ".claude.json"

# All bridge judgments land in one Weft project so the dial is coherent across
# whatever repos the daemon happens to be driving. Overridable via env.
DEFAULT_CALIBRATE_PROJECT = "untitled_app_goose"

# Maps the bridge's reaction decisions to Weft calibration outcomes.
# "modified" is reserved for the Discuss affordance (deny-with-reply) — wired in
# a later deliverable; for now allow→approved, deny→rejected.
_DECISION_TO_OUTCOME = {
    "allow": "approved",
    "deny": "rejected",
}

# Weft's evaluate_tier_change (run inside weft_calibrate) only *recommends* a
# tier change — it never persists one. Applying it, so a later
# weft_autonomy_check actually returns the new tier, is the bridge's job. This
# maps that recommendation to the tier the loop-closer should persist.
_RECOMMENDATION_TO_TIER = {"promote": "always", "demote": "earned"}

_PROTOCOL_VERSION = "2025-06-18"
_DEFAULT_TIMEOUT = 10.0
# tool_input can be large (e.g. a full file Write); keep the description bounded.
_DESCRIPTION_MAX = 300

# Default TTL on an auto-allow promotion, in days. Weft has NO native TTL (its
# only decay is a 30-day rolling calibration window), so the bridge enforces a
# promotion lifetime itself: an `always` tier older than this must be re-earned.
DEFAULT_AUTONOMY_TTL_DAYS = 7.0
_SECONDS_PER_DAY = 86400


def is_promotion_expired(promoted_at: int | None, now: int, ttl_days: float) -> bool:
    """True if an auto-allow promotion has aged past its TTL and must be re-earned.

    The TTL is a *bridge* concept — Weft has no notion of it — so the bridge
    tracks when it promoted each action and expires the trust here.

    - ``ttl_days <= 0`` disables expiry entirely (the promotion never goes stale).
    - A ``None`` ``promoted_at`` on an otherwise-trusted action means the bridge
      has NO record of when (or whether) it promoted this tool — e.g. a policy
      set out-of-band. Fail-safe: treat it as expired so trust is re-earned under
      the bridge's own gate rather than honored blindly. (Only consulted when the
      tier is already ``always``; an untracked ``earned`` tool is unaffected.)
    """
    if ttl_days <= 0:
        return False
    if promoted_at is None:
        return True
    return (now - promoted_at) > ttl_days * _SECONDS_PER_DAY


def _load_weft_config() -> tuple[str, str] | None:
    """Resolve (url, token) for the Weft MCP endpoint, or None if unavailable.

    Env vars win; otherwise fall back to parsing ~/.claude.json's `weft` MCP
    server (url + Bearer token from its headersHelper). Returns None if neither
    yields both a url and a token — in which case the tee is a silent no-op.
    """
    env_url = os.environ.get(WEFT_MCP_URL_ENV)
    env_token = os.environ.get(WEFT_MCP_TOKEN_ENV)
    if env_url and env_token:
        return (env_url, env_token)

    try:
        cfg = json.loads(_GLOBAL_CLAUDE_CONFIG.read_text())
        weft = cfg.get("mcpServers", {}).get("weft", {})
        url = env_url or weft.get("url")
        token = env_token
        if not token:
            helper = weft.get("headersHelper", "")
            m = re.search(r"Bearer ([A-Za-z0-9_\-.]+)", helper)
            token = m.group(1) if m else None
        if url and token:
            return (url, token)
    except (OSError, ValueError):
        logger.debug("could not read Weft config from %s", _GLOBAL_CLAUDE_CONFIG)
    return None


def _load_weft_stdio_config() -> tuple[str, list[str], dict[str, str]] | None:
    """Resolve a stdio Weft MCP server (command, args, env) from ~/.claude.json.

    The standard local Weft install is a stdio MCP server (a `command` entry,
    no HTTP url / Bearer) — the form `_load_weft_config` can't reach. Returns
    (command, args, env) when the global Claude config defines `weft` that way,
    else None. The client spawns this per request; `env` is layered over the
    daemon's own environment.
    """
    try:
        cfg = json.loads(_GLOBAL_CLAUDE_CONFIG.read_text())
        weft = cfg.get("mcpServers", {}).get("weft", {})
        command = weft.get("command")
        if command:
            return (command, list(weft.get("args") or []), dict(weft.get("env") or {}))
    except (OSError, ValueError):
        logger.debug("could not read Weft stdio config from %s", _GLOBAL_CLAUDE_CONFIG)
    return None


def decision_to_outcome(decision: str) -> str | None:
    """Map a bridge approval decision ('allow'/'deny') to a Weft outcome.

    Returns None for decisions that should not be calibrated (e.g. timeouts —
    a timeout is the user's absence, not a judgment, so it must not train the dial).
    """
    return _DECISION_TO_OUTCOME.get(decision)


def outcome_for(decision: str, *, discussed: bool = False) -> str | None:
    """Map a decision to a Weft outcome, accounting for the 'Discuss' affordance.

    A bare ❌ is a flat 'rejected'. But a ❌-with-reply — the user typed a
    course-correction instead of just refusing — is a 'modified' outcome: the
    agent's proposal was steered, not rejected outright. The dial treats these
    very differently (a modify is far less of a trust hit than a reject).
    """
    if discussed and decision == "deny":
        return "modified"
    return _DECISION_TO_OUTCOME.get(decision)


# --- Bash sub-classing (the auto-allow hard blocker) -------------------------
#
# `action_category` is the raw tool name for every tool EXCEPT Bash. Bash is too
# coarse to ever auto-allow — it lumps `ls` in with `rm -rf` — so we sub-class a
# Bash command into one of read / write / net / vcs (plus a conservative `other`
# catch-all) and key the dial on `Bash:<class>`. The SAME derived category is
# used to BOTH train (calibrate) and gate (autonomy_check), so the loop closes
# per-subclass rather than for "Bash" as an undifferentiated whole.
#
# Safety principle: the only unacceptable misclassification is a mutating or
# network command leaking into `read` (the bucket most likely to earn an
# auto-allow). So every ambiguity resolves UPWARD in severity, and anything we
# cannot confidently classify as read becomes `other` — which simply keeps
# asking the human. Over-classifying is safe; under-classifying is not.

BASH_TOOL = "Bash"
_BASH_CLASSES = ("read", "write", "net", "vcs", "other")

# A compound command (`a && b`, `a | b`, `a; b`) takes the MAX severity of its
# parts: `ls && rm -rf x` is `write`, not `read`. `other` is the top of the
# order because "we couldn't tell" must never be treated as safe.
_CATEGORY_SEVERITY = {"read": 0, "vcs": 1, "write": 2, "net": 3, "other": 4}

# Leading command words trusted as read-only. Deliberately tight — anything not
# here (and not matched by the special-cased tools below) falls through to
# `other`, which keeps it asking.
_READ_COMMANDS = frozenset({
    "ls", "cat", "head", "tail", "less", "more", "bat", "pwd", "echo", "printf",
    "wc", "stat", "file", "which", "type", "whoami", "id", "groups", "hostname",
    "uname", "date", "cal", "df", "du", "tree", "basename", "dirname",
    "realpath", "readlink", "ps", "top", "htop", "uptime", "free", "lscpu",
    "grep", "egrep", "fgrep", "rg", "ag", "ack", "fd", "locate",
    "sort", "uniq", "cut", "tr", "column", "comm", "join", "paste", "nl",
    "diff", "cmp", "md5sum", "sha1sum", "sha256sum", "shasum", "cksum",
    "jq", "yq", "true", "false", "test", "sleep", "seq", "tac", "rev", "fold",
    "tldr", "man", "help", "history",
})

# Local filesystem mutations.
_WRITE_COMMANDS = frozenset({
    "cp", "mv", "rm", "rmdir", "mkdir", "touch", "chmod", "chown", "chgrp",
    "ln", "dd", "truncate", "install", "tee", "shred", "unlink", "rename",
    "patch", "zip", "unzip", "gunzip", "gzip", "bzip2", "xz",
})

# Network access (fetch and/or push over the wire). Package and cloud CLIs land
# here too — they pull from the network and usually mutate as a side effect.
_NET_COMMANDS = frozenset({
    "curl", "wget", "nc", "ncat", "netcat", "ssh", "scp", "sftp", "rsync",
    "telnet", "ftp", "dig", "nslookup", "host", "ping", "traceroute", "mtr",
    "http", "https", "gh", "aws", "gcloud", "az", "kubectl",
    "apt", "apt-get", "yum", "dnf", "pacman", "apk", "brew", "port",
    "pip", "pip3", "pipx", "npm", "pnpm", "yarn", "gem", "cargo", "go",
    "poetry", "uv", "uvx", "conda", "mvn", "gradle",
})

# Arbitrary-code surfaces — these can do ANYTHING, so they are never read.
# Interpreters, eval-likes, and process spawners all collapse to `other`.
_OTHER_COMMANDS = frozenset({
    "sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh",
    "python", "python3", "perl", "ruby", "node", "deno", "bun", "php", "lua",
    "awk", "gawk", "mawk", "eval", "exec", "source", ".",
    "xargs", "parallel", "make", "cmake", "ninja",
    "docker", "podman", "systemctl", "service", "crontab", "at", "kill",
    "killall", "pkill", "tar", "open",
})

# git read-only subcommands; any other git subcommand is a mutating `vcs` op.
_GIT_READ_SUBCOMMANDS = frozenset({
    "status", "log", "diff", "show", "blame", "reflog", "shortlog", "describe",
    "rev-parse", "ls-files", "ls-tree", "cat-file", "whatchanged",
    "grep", "fsck", "count-objects", "var", "help", "version",
})
# NB: `ls-remote` is deliberately NOT a read subcommand — it contacts the network
# (and the URL is arbitrary: `git ls-remote https://attacker/…`), so it must never
# classify as read. It falls through to `vcs`.

# Benign command wrappers — strip them and classify what they actually run.
_WRAPPERS = frozenset({
    "time", "nice", "ionice", "nohup", "timeout", "stdbuf", "command",
    "builtin", "env", "setsid", "chrt",
})
# Privilege escalation — force `other`; an escalated command must never silently
# auto-allow regardless of what it runs.
_PRIV_ESCALATION = frozenset({"sudo", "doas", "su", "runuser"})

_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")  # FOO=bar env-assignment
_DURATION_RE = re.compile(r"^\d+(\.\d+)?[smhd]?$")     # timeout/sleep arg, e.g. 5 / 5s
# Redirection to a file target (`> f`, `>> f`, `2> f`). The capture excludes
# fd-dup forms like `2>&1` (target would start with `&`) — those don't write a
# file — and writes to /dev/null are treated as no-ops below.
_REDIRECT_RE = re.compile(r"\d*>>?\s*([^\s&|;>]+)")
_REDIRECT_NOOP_TARGETS = frozenset({"/dev/null"})
# Command substitution: $(...), `...`, and process substitution <(...) / >(...).
# Inner commands are classified too — a read command can hide a `$(rm -rf x)` or
# `<(rm -rf x)` in an argument.
_SUBST_RE = re.compile(r"\$\(([^()]*)\)|`([^`]*)`|[<>]\(([^()]*)\)")
# Split a command line into sequenced/piped/backgrounded segments. A bare `&`
# (background operator) IS a splitter — `cmd1 & cmd2` runs both — but NOT when
# it's part of `&&` or an fd-dup redirect (`2>&1`, `>&2`, `&>file`): the
# lookarounds exclude any `&` adjacent to `>` or another `&`.
_SEGMENT_SPLIT_RE = re.compile(r"\|\||&&|(?<![>&])&(?![>&])|[|;\n]")
# git global options that consume a SEPARATE following value (so we skip both
# when hunting for the subcommand): `git -C /path status` is still a read.
_GIT_VALUE_OPTS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"})

# Dangerous flags that flip an otherwise-read tool into a mutation/other.
_FIND_WRITE_FLAGS = frozenset({"-delete", "-fprint", "-fprintf", "-fls"})
_FIND_EXEC_FLAGS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
# sed is not merely a stream editor: its script can WRITE files (`w`/`W` commands,
# `s///w` flag) and EXECUTE shell (GNU `e` command, `s///e` flag) with NO -i flag.
# So sed is classified read ONLY when its script is provably free of those actions.
# _SED_S_FLAGS_RE matches an `s`/`y` command with an arbitrary single-char delimiter
# and captures its trailing flags (so `s/word/x/` — w inside the pattern — is benign,
# but `s/a/b/e` and `s/x/y/w f` are not).
_SED_S_FLAGS_RE = re.compile(
    r"(?<![A-Za-z0-9])s([^\sA-Za-z0-9\\])(?:\\.|(?!\1).)*\1(?:\\.|(?!\1).)*\1([A-Za-z0-9]*)",
    re.DOTALL,
)
# _SED_CMD_RE matches a w/W/e command in command position — start or separator,
# past any address (line no., `$`, `/regex/`, range, `!`) — so addresses like
# `/where/d` don't false-trigger on the `w`.
_SED_CMD_RE = re.compile(
    r"(?:^|[;{}\n])\s*(?:[0-9]+|\$|/(?:\\.|[^/])*/|,|!|\s)*([ewW])(?![A-Za-z0-9])"
)


def _has_file_redirect(segment: str) -> bool:
    """True if the segment redirects to a real file (not an fd-dup or /dev/null)."""
    for m in _REDIRECT_RE.finditer(segment):
        target = m.group(1)
        if target and target not in _REDIRECT_NOOP_TARGETS:
            return True
    return False


def _classify_segment(segment: str) -> str:
    """Classify a single (already split-out) command segment into a Bash class.

    Best-effort and conservative: anything we can't confidently read-classify
    returns `other`. Never raises.
    """
    redirected = "write" if _has_file_redirect(segment) else None
    try:
        tokens = shlex.split(segment, comments=True, posix=True)
    except ValueError:
        # Unbalanced quotes / unparseable → we can't see what it does → conservative.
        return "other"
    if not tokens:
        return redirected or "read"  # bare redirection (`> f`) is a write; empty is benign

    # Strip leading env-assignments and benign wrappers to find the real command.
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low in _PRIV_ESCALATION:
            return "other"  # sudo/su anything → never auto-allow
        if _ASSIGN_RE.match(tok):
            i += 1
            continue
        if low in _WRAPPERS:
            i += 1
            # Consume wrapper option/duration/assignment args (e.g. `timeout 5`,
            # `env FOO=bar`, `nice -n 10`) so the next real word is the command.
            while i < len(tokens) and (
                tokens[i].startswith("-")
                or _DURATION_RE.match(tokens[i])
                or _ASSIGN_RE.match(tokens[i])
            ):
                i += 1
            continue
        break
    if i >= len(tokens):
        # Nothing but wrappers/assignments (e.g. bare `env`) → read.
        return redirected or "read"

    cmd = tokens[i].lower()
    args = tokens[i + 1 :]
    base = _classify_command(cmd, args)
    return _max_category(base, redirected) if redirected else base


def _classify_command(cmd: str, args: list[str]) -> str:
    """Classify a resolved (command, args) pair. Conservative; never raises."""
    # Path-qualified commands (./foo, /usr/bin/foo) → reduce to the basename, but
    # an unknown local script is still `other`.
    if "/" in cmd:
        cmd = cmd.rsplit("/", 1)[-1]

    if cmd in _PRIV_ESCALATION:
        return "other"
    if cmd in _OTHER_COMMANDS:
        return "other"
    if cmd in _NET_COMMANDS:
        return "net"
    if cmd in _WRITE_COMMANDS:
        return "write"

    if cmd == "git":
        return _classify_git(args)
    if cmd in ("hg", "svn", "bzr"):
        return "vcs"  # non-git VCS: classify as vcs without sub-parsing (conservative)

    if cmd == "find":
        if any(a in _FIND_EXEC_FLAGS for a in args):
            return "other"  # -exec runs arbitrary commands
        if any(a in _FIND_WRITE_FLAGS for a in args):
            return "write"
        return "read"
    if cmd == "sed":
        return _classify_sed(args)

    if cmd in _READ_COMMANDS:
        return "read"
    return "other"  # unknown command → never assume read


def _classify_git(args: list[str]) -> str:
    """Read-only git subcommand → read; any mutating subcommand → vcs."""
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("-"):
            # Skip global options; if the option takes a SEPARATE value (-C path),
            # skip that too so we don't mistake the value for the subcommand.
            i += 2 if a in _GIT_VALUE_OPTS else 1
            continue
        return "read" if a in _GIT_READ_SUBCOMMANDS else "vcs"
    return "read"  # bare `git` prints help


def _sed_script_action(script: str) -> str | None:
    """'other' if a sed script can EXEC (e), 'write' if it WRITES (w/W), else None."""
    risk: str | None = None
    for m in _SED_S_FLAGS_RE.finditer(script):
        flags = m.group(2)
        if "e" in flags:
            risk = _max_category(risk, "other")
        if "w" in flags:
            risk = _max_category(risk, "write")
    for m in _SED_CMD_RE.finditer(script):
        risk = _max_category(risk, "other" if m.group(1) == "e" else "write")
    return risk


def _classify_sed(args: list[str]) -> str:
    """sed is read ONLY if its script provably can't write (`w`/`W`) or exec (`e`).

    -i/--in-place → write; an external `-f` script (contents unseen) → other (can't
    prove benign); inline scripts (positional or -e/--expression) are scanned for
    the w/W/e actions. Highest severity wins; nothing dangerous → read.

    Short options cluster the GNU way — `-ne'w f'` is `-n -e 'w f'`, `-nf x` is
    `-n -f x` — so the option-taking flags (e/f, plus the i-suffix and l-arg) are
    parsed *out of* clusters. A hidden `-e`/`-f` buried in a cluster must never be
    mistaken for a benign flag, or a write/exec script leaks in as `read`.
    """
    inplace = external = saw_script = False
    scripts: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":  # end of options; the rest are file operands
            i += 1
            continue
        if a.startswith("--"):  # long options
            if a == "--in-place" or a.startswith("--in-place="):
                inplace = True
            elif a == "--expression" and i + 1 < len(args):
                scripts.append(args[i + 1])
                saw_script = True
                i += 2
                continue
            elif a.startswith("--expression="):
                scripts.append(a.split("=", 1)[1])
                saw_script = True
            elif a == "--file" and i + 1 < len(args):
                external = True
                i += 2
                continue
            elif a.startswith("--file="):
                external = True
            # else: --quiet/--silent/--null-data/--regexp-extended/--sandbox/… benign
            i += 1
            continue
        if a.startswith("-") and len(a) > 1:  # single-dash short cluster
            consumed_next = False
            j = 1
            while j < len(a):
                c, rest = a[j], a[j + 1 :]
                if c == "e":  # expression: rest of the cluster, else the next arg
                    if rest:
                        scripts.append(rest)
                    elif i + 1 < len(args):
                        scripts.append(args[i + 1])
                        consumed_next = True
                    saw_script = True
                    break
                if c == "f":  # external script file — contents unseen → conservative
                    external = True
                    consumed_next = not rest and i + 1 < len(args)
                    break
                if c == "i":  # in-place; any rest is the backup suffix, not a flag
                    inplace = True
                    break
                if c == "l":  # -l N (line-wrap length) takes an arg
                    consumed_next = not rest and i + 1 < len(args)
                    break
                j += 1  # n/s/z/E/r/u and unknowns: benign no-arg flags, keep scanning
            i += 2 if consumed_next else 1
            continue
        if not saw_script and not external:  # first bare operand is the script
            scripts.append(a)
            saw_script = True
        i += 1
    risks = ["other"] if external else []
    risks += [r for s in scripts if (r := _sed_script_action(s))]
    if inplace:
        risks.append("write")
    return _max_category(*risks)


def _max_category(*cats: str | None) -> str:
    """Return the highest-severity category among the args (ignoring None)."""
    best = "read"
    for c in cats:
        if c is not None and _CATEGORY_SEVERITY[c] > _CATEGORY_SEVERITY[best]:
            best = c
    return best


def classify_bash_command(command: str) -> str:
    """Classify a full Bash command line into read / write / net / vcs / other.

    Splits on sequencing/pipe operators and command substitutions, classifies
    each part, and returns the MAX severity — so a single dangerous segment
    dominates. An empty/whitespace command is `other` (we can't see what it does).
    """
    if not command or not command.strip():
        return "other"
    parts = [p for p in _SEGMENT_SPLIT_RE.split(command) if p and p.strip()]
    # Also classify anything inside $(...) / backticks / process substitution
    # <(...) >(...) — a read command can hide a mutation in an argument.
    for m in _SUBST_RE.finditer(command):
        inner = m.group(1) or m.group(2) or m.group(3)
        if inner and inner.strip():
            parts.append(inner)
    if not parts:
        return "other"
    return _max_category(*(_classify_segment(p) for p in parts))


def derive_category(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Map a tool call to the Weft calibration category that gates/trains it.

    Every tool keys on its own name EXCEPT Bash, which is sub-classed by the
    command it runs (`Bash:read` / `Bash:write` / `Bash:net` / `Bash:vcs` /
    `Bash:other`). This is the SAME value used to both record calibration and
    look up the autonomy tier, so the dial trains and gates on identical keys.

    A Bash call with no visible command string → `Bash:other` (conservative).
    """
    if tool_name != BASH_TOOL:
        return tool_name
    command = tool_input.get("command") if isinstance(tool_input, dict) else None
    return f"{BASH_TOOL}:{classify_bash_command(command or '')}"


def summarize_tool_input(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Produce a short, human-readable description of a tool call for calibration.

    Prefers the most decision-relevant field per tool (the command for Bash, the
    path for file ops), falling back to a truncated JSON dump. Bounded length.
    """
    desc: str | None = None
    if isinstance(tool_input, dict):
        if tool_name == "Bash":
            desc = tool_input.get("command")
        elif tool_name in ("Edit", "Write", "Read", "NotebookEdit"):
            desc = tool_input.get("file_path") or tool_input.get("notebook_path")
        if desc is None and tool_input:
            try:
                desc = json.dumps(tool_input, default=str, sort_keys=True)
            except (TypeError, ValueError):
                desc = str(tool_input)
    else:
        desc = str(tool_input)
    desc = desc or ""
    if len(desc) > _DESCRIPTION_MAX:
        desc = desc[: _DESCRIPTION_MAX - 1] + "…"
    return f"{tool_name}: {desc}" if desc else tool_name


class WeftCalibrationClient:
    """Minimal Weft MCP client that records calibration events. Best-effort."""

    def __init__(
        self,
        url: str = "",
        token: str = "",
        *,
        project: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        transport: str = "http",
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self._transport = transport
        self._url = url
        self._token = token
        self._command = command
        self._args = args or []
        self._env = env or {}
        self._project = project or os.environ.get(WEFT_PROJECT_ENV) or DEFAULT_CALIBRATE_PROJECT
        self._timeout = timeout
        self._session_id: str | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_env_or_config(cls, **kwargs: Any) -> "WeftCalibrationClient | None":
        """Construct from env/global config, or None if Weft is not configured.

        Prefers an HTTP endpoint (env WEFT_MCP_URL+WEFT_MCP_TOKEN, or a `weft`
        MCP server with a `url` in ~/.claude.json). Falls back to a stdio MCP
        server (a `weft` entry with a `command` — the standard local install),
        spawned per request. Returns None only when neither is configured — with
        an actionable log line, so a stdio-only Weft no longer no-ops silently.
        """
        http = _load_weft_config()
        if http is not None:
            url, token = http
            return cls(url, token, **kwargs)
        stdio = _load_weft_stdio_config()
        if stdio is not None:
            command, args, env = stdio
            return cls(transport="stdio", command=command, args=args, env=env, **kwargs)
        logger.info(
            "Weft tee disabled — no Weft MCP endpoint configured. Set "
            "WEFT_MCP_URL+WEFT_MCP_TOKEN (HTTP), or add a `weft` MCP server to "
            "~/.claude.json (a `url` for HTTP, or a `command` for stdio)."
        )
        return None

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }

    @staticmethod
    def _parse_sse(text: str) -> dict[str, Any] | None:
        """Parse an MCP streamable-HTTP body: SSE `data:` line or plain JSON."""
        for line in text.splitlines():
            if line.startswith("data:"):
                try:
                    return json.loads(line[5:].strip())
                except ValueError:
                    return None
        text = text.strip()
        if text:
            try:
                return json.loads(text)
            except ValueError:
                return None
        return None

    async def _handshake(self, session: aiohttp.ClientSession) -> str | None:
        """Run initialize + notifications/initialized; return a session id."""
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "claude-discord-bridge", "version": "0.0.1"},
            },
        }
        async with session.post(self._url, headers=self._headers, json=init_payload) as resp:
            if resp.status >= 400:
                logger.warning("Weft initialize HTTP %d", resp.status)
                return None
            await resp.read()
            sid = resp.headers.get("mcp-session-id")
        if not sid:
            logger.warning("Weft initialize returned no session id")
            return None
        # The server expects an initialized notification before tools/call.
        notify = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        headers = {**self._headers, "mcp-session-id": sid}
        async with session.post(self._url, headers=headers, json=notify) as resp:
            await resp.read()
        return sid

    async def _call_tool(
        self, session: aiohttp.ClientSession, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Single tools/call against the cached session. Caller handles retry."""
        sid = self._session_id
        if sid is None:
            return None
        payload = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        headers = {**self._headers, "mcp-session-id": sid}
        async with session.post(self._url, headers=headers, json=payload) as resp:
            text = await resp.text()
            if resp.status >= 400:
                # 400 with a session error means our cached id went stale → signal retry.
                if "session" in text.lower():
                    self._session_id = None
                    raise _SessionExpired
                logger.warning("Weft tools/call %s HTTP %d: %s", name, resp.status, text[:200])
                return None
        return self._parse_sse(text)

    @staticmethod
    def _extract_structured(result: dict[str, Any]) -> dict[str, Any] | None:
        """Pull the tool's structured payload out of a JSON-RPC tools/call result.

        Weft returns both `structuredContent` and a `content[].text` JSON string;
        prefer the former, fall back to parsing the latter.
        """
        inner = result.get("result", {})
        structured = inner.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        for block in inner.get("content", []):
            if block.get("type") == "text":
                try:
                    return json.loads(block["text"])
                except (ValueError, KeyError, TypeError):
                    return None
        return None

    async def _request(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """Dispatch a tools/call over the configured transport. Never raises."""
        if self._transport == "stdio":
            return await self._request_stdio(name, arguments)
        return await self._request_http(name, arguments)

    async def _request_stdio(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """tools/call over a freshly-spawned stdio MCP subprocess. Best-effort.

        Spawns the configured Weft server, runs initialize → initialized →
        tools/call, then tears the process down. A fresh process per call keeps
        lifecycle trivial (no reconnect/health logic) at the cost of spawn
        overhead — fine for the low calibration cadence. Never raises.
        """
        proc = None
        try:
            async with self._lock:
                proc = await asyncio.create_subprocess_exec(
                    self._command,
                    *self._args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    env={**os.environ, **self._env},
                )
                return await asyncio.wait_for(
                    self._stdio_exchange(proc, name, arguments), timeout=self._timeout
                )
        except asyncio.TimeoutError:
            logger.warning("Weft %s (stdio) timed out after %ss", name, self._timeout)
            return None
        except Exception:  # noqa: BLE001 — Weft calls must never break the approval path
            logger.exception("Weft %s (stdio) error", name)
            return None
        finally:
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except (asyncio.TimeoutError, ProcessLookupError):
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()

    async def _stdio_exchange(
        self, proc: asyncio.subprocess.Process, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any] | None:
        """initialize → initialized → tools/call over the subprocess's stdio.

        MCP stdio framing is newline-delimited JSON-RPC (one object per line);
        server logs go to stderr (discarded), so stdout carries only protocol
        messages. Returns the tools/call response dict — same shape the HTTP path
        yields, so `_extract_structured` handles both.
        """
        await self._stdio_send(proc, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "claude-discord-bridge", "version": "0.0.1"},
            },
        })
        if await self._stdio_read(proc, expect_id=1) is None:
            return None
        await self._stdio_send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        await self._stdio_send(proc, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        return await self._stdio_read(proc, expect_id=2)

    @staticmethod
    async def _stdio_send(proc: asyncio.subprocess.Process, msg: dict[str, Any]) -> None:
        assert proc.stdin is not None
        proc.stdin.write((json.dumps(msg) + "\n").encode())
        await proc.stdin.drain()

    @staticmethod
    async def _stdio_read(
        proc: asyncio.subprocess.Process, *, expect_id: int
    ) -> dict[str, Any] | None:
        """Read newline-delimited JSON-RPC from stdout until the message with
        `expect_id` arrives. Skips notifications / log lines / unparseable noise;
        returns None on EOF (process died or closed stdout)."""
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                return None
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict) and msg.get("id") == expect_id:
                return msg

    async def _request_http(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """tools/call with lazy handshake + one stale-session retry.

        Returns the parsed JSON-RPC response dict, or None on any failure.
        Best-effort: never raises — callers must tolerate None.
        """
        try:
            timeout = aiohttp.ClientTimeout(total=self._timeout)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with self._lock:
                    if self._session_id is None:
                        self._session_id = await self._handshake(session)
                    if self._session_id is None:
                        return None
                    try:
                        return await self._call_tool(session, name, arguments)
                    except _SessionExpired:
                        # Cached session went stale → re-handshake once and retry.
                        self._session_id = await self._handshake(session)
                        if self._session_id is None:
                            return None
                        return await self._call_tool(session, name, arguments)
        except asyncio.TimeoutError:
            logger.warning("Weft %s timed out after %ss", name, self._timeout)
            return None
        except aiohttp.ClientError:
            logger.warning("Weft %s HTTP client error", name, exc_info=True)
            return None
        except Exception:  # noqa: BLE001 — Weft calls must never break the approval path
            logger.exception("Weft %s unexpected error", name)
            return None

    async def calibrate(
        self,
        *,
        action_category: str,
        action_description: str,
        outcome: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Record one calibration event in Weft.

        Returns Weft's structured calibrate payload (keys: `success`, `record`,
        `tier_evaluation`) on success, or None on any failure. The
        `tier_evaluation` carries Weft's promote/demote/no_change recommendation
        — feed it to apply_recommendation() to actually close the autonomy loop
        (weft_calibrate only *recommends*; it never persists a tier change).

        Best-effort: any failure is logged and swallowed — never raises. Safe to
        fire-and-forget via asyncio.create_task from the approval path.
        """
        arguments: dict[str, Any] = {
            "action_category": action_category,
            "action_description": action_description,
            "outcome": outcome,
        }
        if self._project:
            arguments["project_id"] = self._project
        if context:
            arguments["context"] = context

        result = await self._request("weft_calibrate", arguments)
        if result is None or "error" in result:
            logger.warning(
                "Weft calibrate did not succeed (category=%s outcome=%s): %s",
                action_category,
                outcome,
                json.dumps(result, default=str)[:300] if result else "no result",
            )
            return None
        payload = self._extract_structured(result)
        if payload is None:
            logger.warning(
                "Weft calibrate returned no structured payload (category=%s)", action_category
            )
            return None
        logger.debug("Weft calibrate ok: %s -> %s", action_category, outcome)
        return payload

    async def autonomy_check(self, action: str) -> dict[str, Any] | None:
        """Look up the autonomy tier for an action (e.g. a tool name).

        Returns the structured payload — keys include `tier` (never/earned/always),
        `permitted`, `requires_approval`, `blocked` — or None if Weft is unreachable
        or returns an error. None means "couldn't decide" → callers should fall back
        to asking the human (fail-safe, never fail-open).
        """
        result = await self._request("weft_autonomy_check", {"action": action})
        if result is None or "error" in result:
            return None
        return self._extract_structured(result)

    async def autonomy_set(
        self, action: str, tier: str, *, description: str | None = None
    ) -> dict[str, Any] | None:
        """Create a new autonomy policy for an action at the given tier.

        Used when no policy exists yet (autonomy_check returned policy_id=null):
        Weft's create_policy is INSERT-only, so callers must check first to avoid
        piling up duplicate rows. Returns the structured payload (with `policy`)
        or None. Best-effort — never raises.
        """
        arguments: dict[str, Any] = {"action": action, "tier": tier}
        if description:
            arguments["description"] = description
        if self._project:
            arguments["project_id"] = self._project
        result = await self._request("weft_autonomy_set", arguments)
        if result is None or "error" in result:
            logger.warning("Weft autonomy_set failed (action=%s tier=%s)", action, tier)
            return None
        return self._extract_structured(result)

    async def autonomy_calibrate(
        self, policy_id: str, new_tier: str, *, reason: str | None = None
    ) -> dict[str, Any] | None:
        """Update an EXISTING policy's tier in place (no duplicate row).

        Used when a policy already exists. NEVER-tier policies are immutable hard
        stops on the Weft side and will be rejected. Returns the structured
        payload or None. Best-effort — never raises.
        """
        arguments: dict[str, Any] = {"policy_id": policy_id, "new_tier": new_tier}
        if reason:
            arguments["reason"] = reason
        result = await self._request("weft_autonomy_calibrate", arguments)
        if result is None or "error" in result:
            logger.warning(
                "Weft autonomy_calibrate failed (policy=%s tier=%s)", policy_id, new_tier
            )
            return None
        return self._extract_structured(result)

    async def apply_recommendation(
        self, action: str, recommendation: str, *, reason: str | None = None
    ) -> str | None:
        """Persist a promote/demote recommendation as an autonomy tier change.

        This is the step weft_calibrate does NOT do. Without it, recommendations
        are never applied, weft_autonomy_check never returns 'always', and the
        loop-closer can never fire. promote→'always', demote→'earned'.

        Idempotent and safe by construction:
        - Reads the current tier first; no-ops if already at the target (so
          repeated promotes don't spam duplicate policy rows).
        - Creates a policy when none exists (autonomy_set), updates in place when
          one does (autonomy_calibrate).
        - Leaves NEVER-tier hard stops untouched — never auto-promotes a forbidden
          action.
        - A demote with no existing policy is a no-op (the effective tier is
          already the 'earned' default).

        Returns the applied tier on success, else None. Best-effort — never raises.
        """
        target = _RECOMMENDATION_TO_TIER.get(recommendation)
        if target is None:
            return None  # no_change / unknown → nothing to do
        info = await self.autonomy_check(action)
        if info is None:
            return None  # couldn't read current state → don't guess
        current = info.get("tier")
        if info.get("blocked") or current == "never":
            logger.info("Weft apply_recommendation: %s is never-tier — leaving untouched", action)
            return None
        if current == target:
            return None  # already there → idempotent no-op
        policy_id = info.get("policy_id")
        if policy_id:
            applied = await self.autonomy_calibrate(policy_id, target, reason=reason)
        elif target == "always":
            applied = await self.autonomy_set(action, target, description=reason)
        else:
            return None  # demote with no policy → nothing persisted to demote
        if applied is None:
            return None
        logger.info("Weft autonomy: %s %s -> %s", action, recommendation, target)
        return target

    async def force_demote(self, action: str, *, reason: str | None = None) -> str | None:
        """Unconditionally pull an auto-allowed action back to 'earned' NOW,
        bypassing Weft's promote/demote thresholds.

        Weft only *recommends* a demote at total>=3 AND rejection_rate>=0.5, so a
        single regret on an auto-allowed tool would not revoke it. The post-hoc
        veto and demote-on-single-deny safety paths need an immediate revoke; that
        is what this does — it is path-independent and only ever demotes (toward
        conservative), so it can never widen trust.

        Only acts on an existing 'always' policy — the only tier auto-allow can
        fire from. never-tier is an immutable hard stop (left untouched);
        earned/no-policy is already at or below target (no-op). Returns 'earned'
        if it actually demoted, else None. Best-effort — never raises.
        """
        info = await self.autonomy_check(action)
        if info is None:
            return None  # couldn't read current state → don't guess
        if info.get("blocked") or info.get("tier") == "never":
            return None  # immutable hard stop
        if info.get("tier") != "always":
            return None  # already earned-or-lower → nothing to pull back
        policy_id = info.get("policy_id")
        if not policy_id:
            return None  # 'always' with no policy row → can't calibrate; bail safe
        applied = await self.autonomy_calibrate(
            policy_id, "earned", reason=reason or "force-demote (single regret)"
        )
        if applied is None:
            return None
        logger.info("Weft autonomy: %s force-demoted always -> earned (%s)", action, reason)
        return "earned"


class _SessionExpired(Exception):
    """Internal: signals the cached MCP session id is stale and needs re-handshake."""

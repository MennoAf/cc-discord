"""Test, install and verify one immutable bridge wheel, with local rollback.

Run with uv run python scripts/deploy-macos.py from the intended checkout.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from bridge.build_info import build_id


def wait_for_build(url: str, expected: str, timeout: float = 60) -> dict:
    """Require both delivery readiness and the expected running build."""
    deadline = time.monotonic() + timeout
    last_observation = "unreachable"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/v1/health", timeout=2) as response:
                health = json.load(response)
            last_observation = (
                f"build={health.get('build_id')} healthy={health.get('healthy')}"
            )
            if health.get("build_id") == expected and health.get("healthy") is True:
                return health
        except urllib.error.HTTPError as exc:
            last_observation = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_observation = type(exc).__name__
        time.sleep(0.5)
    raise RuntimeError(f"Running bridge did not verify: {last_observation}")


def deploy(*, skip_tests: bool = False) -> None:
    source = Path(__file__).resolve().parents[1]
    expected = build_id(source / "src/bridge")
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required")
    tool = Path.home() / ".local/share/uv/tools/claude-discord-bridge"
    entrypoint = Path.home() / ".local/bin/claude-discord-bridge"
    if not tool.is_dir() or not entrypoint.exists():
        raise RuntimeError("Expected an existing uv tool installation for rollback")
    url = os.environ.get("BRIDGE_URL", "http://127.0.0.1:8787")
    label = f"gui/{os.getuid()}/" + os.environ.get(
        "BRIDGE_LAUNCHD_LABEL", "local.claude-discord-bridge"
    )
    environment = dict(os.environ, PYTHONPATH=str(source / "src"))
    installed_environment = dict(os.environ)
    installed_environment.pop("PYTHONPATH", None)
    installed_environment.pop("PYTHONHOME", None)
    if not skip_tests:
        subprocess.run(
            [uv, "run", "--locked", "python", "-m", "pytest", "tests/", "-q"],
            cwd=source, env=environment, check=True,
        )
    if build_id(source / "src/bridge") != expected:
        raise RuntimeError("Source changed during validation; test the new code first")

    # Keep the prior uv receipt, dependencies and console entry point together.
    backup = Path.home() / ".local/state/claude-discord-bridge/deployments" / (
        datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    backup.mkdir(parents=True, mode=0o700)
    shutil.copytree(tool, backup / "tool", symlinks=True)
    shutil.copy2(entrypoint, backup / "entrypoint", follow_symlinks=False)
    (backup / "manifest.json").write_text(json.dumps({"expected_build_id": expected}))

    with tempfile.TemporaryDirectory(prefix="bridge-wheel-") as build_dir:
        constraints = Path(build_dir) / "constraints.txt"
        subprocess.run(
            [uv, "export", "--frozen", "--no-dev", "--no-emit-project", "--no-hashes",
             "--output-file", str(constraints)],
            cwd=source, stdout=subprocess.DEVNULL, check=True,
        )
        subprocess.run(
            [uv, "build", "--wheel", "--out-dir", build_dir], cwd=source, check=True,
        )
        wheels = list(Path(build_dir).glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError("Expected exactly one built wheel")
        if build_id(source / "src/bridge") != expected:
            raise RuntimeError("Source changed during wheel build")
        try:
            subprocess.run(
                [uv, "tool", "install", "--force", "--python", "3.12",
                 "--constraints", str(constraints), str(wheels[0])], check=True,
            )
            installed = subprocess.run(
                [str(entrypoint), "build-id"], capture_output=True, text=True,
                env=installed_environment, check=True,
            ).stdout.strip()
            if installed != expected:
                raise RuntimeError(f"Installed build {installed} differs from tested {expected}")
            subprocess.run(["launchctl", "kickstart", "-k", label], check=True)
            health = wait_for_build(url, expected)
        except (subprocess.CalledProcessError, RuntimeError, OSError):
            # Preserve failed deployment for diagnosis, then restore prior tool.
            if tool.exists():
                tool.rename(backup / "failed-tool")
            (backup / "tool").rename(tool)
            entrypoint.unlink(missing_ok=True)
            shutil.copy2(backup / "entrypoint", entrypoint, follow_symlinks=False)
            subprocess.run(["launchctl", "kickstart", "-k", label], check=True)
            print(f"Deployment failed; restored previous installation from {backup}", flush=True)
            raise
    print(
        f"Verified running build {expected}; "
        f"backend sessions={len(health['backend_sessions'])}; rollback backup={backup}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-tests", action="store_true",
        help="Use only immediately after this exact checkout passed its full suite",
    )
    deploy(skip_tests=parser.parse_args().skip_tests)

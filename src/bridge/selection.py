"""Polytoken metadata used by Discord's model, effort, and facet pickers.

No provider/model catalog lives here. Model capabilities come from the daemon
or CLI, and facet names come from the installed binary and its config layers.
"""

from __future__ import annotations

import asyncio
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

import json5
import yaml


class SelectionError(ValueError):
    """Selection metadata could not be read safely."""


@dataclass(frozen=True)
class ModelOption:
    name: str
    efforts: tuple[str, ...] = ()


def model_options_from_state(raw: object) -> list[ModelOption]:
    """Validate the daemon's available_models wire projection."""
    if not isinstance(raw, list):
        raise SelectionError("available_models is not a list")
    result: dict[str, ModelOption] = {}
    for entry in raw:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise SelectionError("invalid available_models entry")
        name = entry["name"]
        reasoning = entry.get("reasoning")
        if not name or not isinstance(reasoning, dict):
            raise SelectionError("model name or reasoning metadata missing")
        levels: list[str] = []
        kind = reasoning.get("type")
        if kind == "effort":
            raw_levels = reasoning.get("levels")
            if not isinstance(raw_levels, list) or not all(
                isinstance(level, str) and level for level in raw_levels
            ):
                raise SelectionError("invalid reasoning levels")
            levels.extend(raw_levels)
        elif kind not in ("thinking", "no_reasoning"):
            raise SelectionError("unknown reasoning capability")
        if kind != "no_reasoning" and reasoning.get("can_disable") is True:
            levels.append("none")
        result[name] = ModelOption(name, tuple(dict.fromkeys(levels)))
    return list(result.values())


def _facet_config(directory: Path) -> dict[str, object] | None:
    paths = [
        directory / f"config.{ext}" for ext in ("json", "json5", "toml", "yaml", "yml")
    ]
    paths = [path for path in paths if path.is_file()]
    if not paths:
        return {}
    if len(paths) != 1:
        raise SelectionError(f"multiple Polytoken config files in {directory}")
    path = paths[0]
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".toml":
            config = tomllib.loads(text)
        elif path.suffix in {".yaml", ".yml"}:
            config = yaml.safe_load(text)
        else:
            config = json5.loads(text)
    except (OSError, UnicodeError, ValueError, yaml.YAMLError):
        # Parser errors can include source lines containing credentials.
        raise SelectionError(f"cannot parse Polytoken config at {path}") from None
    if not isinstance(config, dict):
        raise SelectionError(f"Polytoken config at {path} is not an object")
    facets = config.get("facets", {})
    if facets is not None and not isinstance(facets, dict):
        raise SelectionError(f"facets at {path} is not an object")
    return facets


def discover_local_facets(global_config: Path, project: Path) -> list[str]:
    """Discover file names and explicit aliases; daemon validates on selection.

    Config is parsed only for facet keys, without evaluating environment or
    command substitutions. Project nulls delete global explicit overrides.
    """
    names: set[str] = set()
    overrides: dict[str, object] = {}
    for directory in (global_config, project / ".polytoken"):
        facet_dir = directory / "facets"
        for path in facet_dir.glob("*.md"):
            if path.is_file():
                names.add(path.stem)
        config = _facet_config(directory)
        if config is None:
            overrides.clear()
        else:
            for name, value in config.items():
                if value is None:
                    overrides.pop(name, None)
                elif isinstance(name, str) and isinstance(value, dict):
                    overrides[name] = value
                else:
                    raise SelectionError("invalid facet definition in Polytoken config")
    names.update(overrides)
    return sorted(names)


async def list_facets(cwd: str, *, binary: str = "polytoken") -> list[str]:
    """Read shipped facets and the task's standard global/project config layers."""
    process = await asyncio.create_subprocess_exec(
        binary,
        "vfs",
        "ls",
        "polytoken://facets",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, _ = await process.communicate()
    except asyncio.CancelledError:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass  # Exited before kill; still reap below.
        await process.communicate()
        raise
    if process.returncode != 0:
        raise SelectionError(f"polytoken facet discovery exited {process.returncode}")
    shipped = {
        line.strip().removesuffix(".md")
        for line in output.decode("utf-8").splitlines()
        if line.strip().endswith(".md") and "/" not in line.strip()
    }
    global_config = (
        Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
        / "polytoken"
    )
    local = await asyncio.to_thread(discover_local_facets, global_config, Path(cwd))
    return sorted(shipped | set(local))

import asyncio
from types import SimpleNamespace

import pytest

from bridge import commands, selection
from bridge.commands import build_tree
from bridge.selection import (
    SelectionError,
    discover_local_facets,
    model_options_from_state,
)
from bridge.tasks import Task, TaskRegistry
from tests.fakes import FakeBot, FakeZellij
from tests.test_commands import FakeInteraction
from tests.test_task_backend_integration import FakeBackend


class CatalogBackend(FakeBackend):
    def __init__(self, cwd):
        super().__init__(cwd)
        self.catalogs = {}

    async def state(self, session):
        return self.catalogs[session.session_id]


async def make_registry(db, tmp_path):
    backend = CatalogBackend(str(tmp_path))
    bot = FakeBot()
    registry = TaskRegistry(db, bot, FakeZellij(), backend=backend)
    for number in (1, 2):
        task = Task(
            str(number),
            number,
            None,
            str(tmp_path),
            "running",
            str(number),
            None,
            0,
            0,
            provider="polytoken",
            backend_endpoint="http://127.0.0.1:4123",
            backend_credential_file="/unused",
        )
        await registry._index(task)
        await registry._persist(task)
        backend.catalogs[str(number)] = {
            "active_model": "first",
            "available_models": [
                model("first", ["low", "high"]),
                model("second", ["minimal", "ultra"]),
                model("plain"),
            ],
        }
    return registry, backend, build_tree(bot, registry)


async def autocomplete(tree, name, field, interaction, current=""):
    choices = (
        await tree.get_command(name)._params[field].autocomplete(interaction, current)
    )
    return [choice.value for choice in choices]


async def test_models_refresh_and_remain_session_scoped(in_memory_db, tmp_path):
    _reg, backend, tree = await make_registry(in_memory_db, tmp_path)
    inter = FakeInteraction(1, 1)
    assert await autocomplete(tree, "model", "model", inter) == [
        "first",
        "second",
        "plain",
    ]
    backend.catalogs["1"]["available_models"] = [model("new")]
    assert await autocomplete(tree, "model", "model", inter) == ["new"]
    inter.channel_id = 2
    assert await autocomplete(tree, "model", "model", inter) == [
        "first",
        "second",
        "plain",
    ]


async def test_efforts_follow_active_or_selected_model(in_memory_db, tmp_path):
    _reg, _backend, tree = await make_registry(in_memory_db, tmp_path)
    inter = FakeInteraction(1, 1)
    inter.namespace = SimpleNamespace(model="second")
    assert await autocomplete(tree, "effort", "level", inter) == ["low", "high"]
    assert await autocomplete(tree, "model", "effort", inter) == ["minimal", "ultra"]
    assert await autocomplete(tree, "model", "effort", inter, "ULT") == ["ultra"]
    inter.namespace.model = "plain"
    assert await autocomplete(tree, "model", "effort", inter) == []


async def test_discord_limits_search_before_cap(in_memory_db, tmp_path):
    _reg, backend, tree = await make_registry(in_memory_db, tmp_path)
    names = [f"custom-{i:02}" for i in range(40)] + ["z" * 101]
    backend.catalogs["1"]["available_models"] = [model(name) for name in names]
    inter = FakeInteraction(1, 1)
    assert await autocomplete(tree, "model", "model", inter) == names[:25]
    assert await autocomplete(tree, "model", "model", inter, "CUSTOM-39") == [
        "custom-39"
    ]
    assert await autocomplete(tree, "model", "model", inter, "zzz") == []


async def test_no_wrong_provider_or_missing_task_suggestions(in_memory_db, tmp_path):
    reg, _backend, tree = await make_registry(in_memory_db, tmp_path)
    reg.get_by_task_id("1").provider = "claude"
    assert await autocomplete(tree, "model", "model", FakeInteraction(1, 1)) == []
    assert await autocomplete(tree, "model", "model", FakeInteraction(999, 1)) == []


async def test_failed_or_slow_discovery_is_logged(
    in_memory_db, tmp_path, monkeypatch, caplog
):
    _reg, backend, tree = await make_registry(in_memory_db, tmp_path)
    backend.catalogs["1"]["available_models"] = {"bad": "shape"}
    assert await autocomplete(tree, "model", "model", FakeInteraction(1, 1)) == []
    assert "autocomplete unavailable" in caplog.text

    async def slow(cwd):
        await asyncio.sleep(1)
        return ["late"]

    monkeypatch.setattr(selection, "list_facets", slow)
    monkeypatch.setattr(commands, "_AUTOCOMPLETE_TIMEOUT", 0.01)
    assert await autocomplete(tree, "facet", "facet", FakeInteraction(1, 1)) == []


async def test_facet_discovery_uses_binary_and_config_files(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    binary = tmp_path / "fixture-cli"
    binary.write_text('#!/bin/sh\nprintf "plan.md\\nexecute.md\\n"\n')
    binary.chmod(0o755)
    facets = tmp_path / ".polytoken" / "facets"
    facets.mkdir(parents=True)
    (facets / "review.md").write_text("---\nname: review\n---")
    assert await selection.list_facets(str(tmp_path), binary=str(binary)) == [
        "execute",
        "plan",
        "review",
    ]
    (facets / "another.md").write_text("---\nname: another\n---")
    assert "another" in await selection.list_facets(str(tmp_path), binary=str(binary))


def model(name, levels=None, *, can_disable=False):
    reasoning = (
        {"type": "no_reasoning"}
        if levels is None
        else {
            "type": "effort",
            "levels": levels,
            "can_disable": can_disable,
        }
    )
    return {"name": name, "label": f"provider/{name}", "reasoning": reasoning}


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        [None],
        [{"name": 123}],
        [model("broken", "high")],
        [{"name": "broken", "reasoning": {"type": "new-type"}}],
        [{"name": "broken", "reasoning": {"type": {}}}],
    ],
)
def test_malformed_live_catalog_rejected(raw):
    with pytest.raises(SelectionError):
        model_options_from_state(raw)


def test_live_capabilities_do_not_invent_levels():
    options = model_options_from_state(
        [
            model("custom", ["minimal", "ultra"], can_disable=True),
            model("plain"),
            {
                "name": "thinking",
                "reasoning": {"type": "thinking", "can_disable": False},
            },
        ]
    )
    assert [m.efforts for m in options] == [("minimal", "ultra", "none"), (), ()]


@pytest.mark.parametrize(
    ("suffix", "contents"),
    [
        ("json", '{"facets":{"alias":{"source":"custom.md"}}}'),
        ("json5", '{facets: {alias: {source: "custom.md",},},}'),
        ("toml", '[facets.alias]\nsource="custom.md"'),
        ("yaml", "facets:\n  alias:\n    source: custom.md\n"),
        ("yml", "facets:\n  alias:\n    source: custom.md\n"),
    ],
)
def test_facet_file_and_explicit_alias_discovery(tmp_path, suffix, contents):
    global_dir = tmp_path / "global"
    global_dir.mkdir()
    (global_dir / f"config.{suffix}").write_text(contents)
    facets = tmp_path / "project" / ".polytoken" / "facets"
    facets.mkdir(parents=True)
    (facets / "review.md").write_text("---\nname: review\n---\nReview.")
    (facets / "ignored.txt").write_text("not a facet")
    assert discover_local_facets(global_dir, tmp_path / "project") == [
        "alias",
        "review",
    ]


def test_facet_project_null_removes_global_alias_but_keeps_discovered_file(tmp_path):
    global_dir = tmp_path / "global"
    global_dir.mkdir()
    (global_dir / "config.json").write_text(
        '{"facets":{"alias":{"source":"custom.md"}}}'
    )
    project_config = tmp_path / "project" / ".polytoken"
    project_config.mkdir(parents=True)
    (project_config / "config.yaml").write_text("facets:\n  alias: null\n")
    assert discover_local_facets(global_dir, project_config.parent) == []


def test_config_error_does_not_expose_contents(tmp_path):
    (tmp_path / "config.yaml").write_text("secret: [SENSITIVE_VALUE\n")
    with pytest.raises(SelectionError) as error:
        discover_local_facets(tmp_path, tmp_path / "project")
    assert "SENSITIVE_VALUE" not in str(error.value)

"""Tests for pre_trust_cwd — seeding Claude Code's per-folder trust flag so a
bridged spawn doesn't hang on the invisible trust dialog (Brandon WSL2 Finding 3).

The dialog renders only inside the zellij pane, so without this the first /start
in a never-trusted cwd blocks forever. pre_trust_cwd writes
projects[cwd].hasTrustDialogAccepted=true into ~/.claude.json before spawn.
"""

import json
from pathlib import Path

from bridge.tasks import pre_trust_cwd


def _trusted(config_path: Path, cwd: Path) -> bool:
    data = json.loads(config_path.read_text())
    return data["projects"][str(cwd.resolve())]["hasTrustDialogAccepted"] is True


class TestPreTrustCwd:
    def test_creates_flag_when_config_absent(self, tmp_path):
        cfg = tmp_path / ".claude.json"  # does not exist yet
        cwd = tmp_path / "proj"
        cwd.mkdir()
        assert pre_trust_cwd(str(cwd), config_path=cfg) is True
        assert cfg.exists()
        assert _trusted(cfg, cwd)

    def test_preserves_existing_keys(self, tmp_path):
        cfg = tmp_path / ".claude.json"
        cwd = tmp_path / "proj"
        cwd.mkdir()
        cfg.write_text(
            json.dumps(
                {
                    "numStartups": 7,
                    "projects": {"/other": {"hasTrustDialogAccepted": True, "foo": 1}},
                }
            )
        )
        assert pre_trust_cwd(str(cwd), config_path=cfg) is True
        data = json.loads(cfg.read_text())
        assert data["numStartups"] == 7
        assert data["projects"]["/other"] == {"hasTrustDialogAccepted": True, "foo": 1}
        assert _trusted(cfg, cwd)

    def test_idempotent_no_rewrite_when_already_trusted(self, tmp_path):
        cfg = tmp_path / ".claude.json"
        cwd = tmp_path / "proj"
        cwd.mkdir()
        key = str(cwd.resolve())
        cfg.write_text(json.dumps({"projects": {key: {"hasTrustDialogAccepted": True}}}))
        mtime_before = cfg.stat().st_mtime_ns
        assert pre_trust_cwd(str(cwd), config_path=cfg) is True
        assert cfg.stat().st_mtime_ns == mtime_before  # not rewritten

    def test_disabled_via_env_is_noop(self, tmp_path, monkeypatch):
        cfg = tmp_path / ".claude.json"
        cwd = tmp_path / "proj"
        cwd.mkdir()
        monkeypatch.setenv("BRIDGE_PRETRUST_CWD", "0")
        assert pre_trust_cwd(str(cwd), config_path=cfg) is False
        assert not cfg.exists()  # never touched the config

    def test_non_dict_config_is_safe_noop(self, tmp_path):
        cfg = tmp_path / ".claude.json"
        cwd = tmp_path / "proj"
        cwd.mkdir()
        cfg.write_text(json.dumps(["not", "an", "object"]))
        assert pre_trust_cwd(str(cwd), config_path=cfg) is False
        assert json.loads(cfg.read_text()) == ["not", "an", "object"]  # uncorrupted

    def test_malformed_json_is_safe_noop(self, tmp_path):
        cfg = tmp_path / ".claude.json"
        cwd = tmp_path / "proj"
        cwd.mkdir()
        cfg.write_text("{not valid json")
        assert pre_trust_cwd(str(cwd), config_path=cfg) is False

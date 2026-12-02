from __future__ import annotations

from doubao_agent.config import load_config


def test_load_config_prefers_cwd_agent_yaml(tmp_path, monkeypatch) -> None:
    """在项目目录里跑 CLI 时必须吃项目 agent.yaml，不能静默降级成默认配置。"""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "agent.yaml").write_text("workspace: /tmp/from-cwd\n", encoding="utf-8")

    monkeypatch.chdir(project)
    monkeypatch.setenv("AGENT_WORKSPACE", str(tmp_path / "state"))
    monkeypatch.delenv("DOUBAO_AGENT_CONFIG", raising=False)

    cfg = load_config()

    assert cfg.config_path == project / "agent.yaml"
    assert str(cfg.workspace) == "/tmp/from-cwd"


def test_load_config_explicit_path_wins(tmp_path, monkeypatch) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "agent.yaml").write_text("workspace: /tmp/from-cwd\n", encoding="utf-8")
    explicit = tmp_path / "other.yaml"
    explicit.write_text("workspace: /tmp/explicit\n", encoding="utf-8")

    monkeypatch.chdir(project)

    cfg = load_config(explicit)

    assert cfg.config_path == explicit
    assert str(cfg.workspace) == "/tmp/explicit"

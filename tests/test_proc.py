"""子进程守卫：凭据不下传、输出兜底脱敏、进度组回收。"""

from __future__ import annotations

import os

from doubao_agent.core import proc


def test_child_env_drops_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-should-not-leak-123456")
    monkeypatch.setenv("AGENT_AUTH_TOKEN", "tok-should-not-leak-abcdef")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_leak")
    monkeypatch.setenv("DB_PASSWORD", "pw")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("HOME", "/root")

    env = proc.child_env()

    assert "OPENAI_API_KEY" not in env
    assert "AGENT_AUTH_TOKEN" not in env
    assert "GITHUB_TOKEN" not in env
    assert "DB_PASSWORD" not in env
    assert env["PATH"] == "/usr/bin:/bin"
    assert env["HOME"] == "/root"


def test_child_env_keeps_benign_and_merges_extra(monkeypatch):
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.setenv("PYTHONPATH", "/tmp/pkgs")

    env = proc.child_env({"SKILL_NAME": "demo", "SKILL_DIR": "/tmp/demo"})

    assert env["LANG"] == "C.UTF-8"
    assert env["PYTHONPATH"] == "/tmp/pkgs"
    assert env["SKILL_NAME"] == "demo"
    assert env["SKILL_DIR"] == "/tmp/demo"
    assert all(isinstance(v, str) for v in env.values())


def test_allowlist_overrides_scrub(monkeypatch):
    monkeypatch.setenv("SPECIAL_INTERNAL_TOKEN", "needed-by-one-tool")
    env = proc.child_env(allow=("SPECIAL_INTERNAL_TOKEN",))
    assert env["SPECIAL_INTERNAL_TOKEN"] == "needed-by-one-tool"


def test_scrub_text_redacts_env_values(monkeypatch):
    monkeypatch.setenv("AGENT_AUTH_TOKEN", "abcdef0123456789abcdef")
    out = proc.scrub_text("token=abcdef0123456789abcdef done")
    assert "abcdef0123456789abcdef" not in out
    assert "<redacted:AGENT_AUTH_TOKEN>" in out
    assert proc.scrub_text("plain output") == "plain output"


def test_cpu_guard_disabled_and_enabled():
    assert proc.cpu_guard(0) is None
    assert proc.cpu_guard(-1) is None
    guard = proc.cpu_guard(30)
    assert callable(guard)


def test_shell_env_does_not_expose_secrets(monkeypatch):
    """端到端：run_shell 里 `env` 拿不到 agent 的凭据。"""
    import asyncio

    from doubao_agent.sources.script import ScriptSource
    from doubao_agent.types import ToolCall

    monkeypatch.setenv("AGENT_AUTH_TOKEN", "super-secret-token-value")
    src = ScriptSource(workspace=os.getenv("TMPDIR", "/tmp"))

    result = asyncio.run(src.call_tool(ToolCall(call_id="c1", name="run_shell", arguments={"command": "env"})))

    assert result.ok
    content = result.content or ""
    assert "AGENT_AUTH_TOKEN" not in content
    assert "super-secret-token-value" not in content
    assert "PATH=" in content

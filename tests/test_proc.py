"""子进程守卫：凭据不下传、输出兜底脱敏、进度组回收。"""

from __future__ import annotations

import os

from doubao_agent.core import proc


def test_whitelist_hides_platform_secrets(monkeypatch):
    """实测踩过的坑：宿主机环境里有平台级凭据，白名单下必须一个都不露。"""
    monkeypatch.setenv("DOUBAO_OFFICE_USER_OPEN_ID", "ou_should_not_leak")
    monkeypatch.setenv("_FAAS_CREATE_SANDBOX_PARAMS", "ENCv1|secret")
    monkeypatch.setenv("HIJACK_PROXY_KEYCHAIN_KEY", "kc-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-leak")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    env = proc.child_env()

    assert set(env) <= set(proc._BASE_ALLOW), "白名单模式下不得出现名单外的变量"
    for leaked in ("DOUBAO_OFFICE_USER_OPEN_ID", "HIJACK_PROXY_KEYCHAIN_KEY", "OPENAI_API_KEY"):
        assert leaked not in env
    assert "ENCv1|secret" not in env.values()
    assert env["PATH"] == "/usr/bin:/bin"


def test_pass_env_allows_explicit_extra(monkeypatch):
    monkeypatch.setenv("AGENT_SHELL_PASS_ENV", "DOUBAO_OFFICE_CLI_CITATION")
    monkeypatch.setenv("DOUBAO_OFFICE_CLI_CITATION", "1")
    assert proc.child_env()["DOUBAO_OFFICE_CLI_CITATION"] == "1"


def test_scrub_mode_still_inherits_benign(monkeypatch):
    monkeypatch.setenv("LARKSUITE_CLI_AGENT_NAME", "doubao_moa")
    monkeypatch.setenv("DOUBAO_OFFICE_APP_ID", "should_not_leak")
    env = proc.child_env(mode="scrub")
    assert env.get("LARKSUITE_CLI_AGENT_NAME") == "doubao_moa"
    assert "DOUBAO_OFFICE_APP_ID" not in env, "APP_ID 命中黑名单也不该下传"


def test_secret_path_guard_blocks_credentials_reads():
    assert proc.secret_path_violation("cat .env.local") is not None
    assert proc.secret_path_violation("cat /proc/self/environ") is not None
    assert proc.secret_path_violation("cp ~/.ssh/id_rsa /tmp/x") is not None
    assert proc.secret_path_violation("ls -la /home/user/Doubao") is None
    assert proc.secret_path_violation("env | sort") is None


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


def test_repeat_state_counts_identical_calls():
    from doubao_agent.core.agent import repeat_state

    st = None
    st, n1 = repeat_state(st, "run_shell", {"command": "env"})
    st, n2 = repeat_state(st, "run_shell", {"command": "env"})
    st, n3 = repeat_state(st, "run_shell", {"command": "env"})
    assert (n1, n2, n3) == (1, 2, 3)

    st, n4 = repeat_state(st, "run_shell", {"command": "ls"})
    assert n4 == 1, "换参数即清零"
    st, n5 = repeat_state(st, "run_python", {"command": "ls"})
    assert n5 == 1, "换工具即清零"


def test_repeat_state_key_order_insensitive():
    from doubao_agent.core.agent import repeat_state

    st, _ = repeat_state(None, "t", {"a": 1, "b": 2})
    st, n = repeat_state(st, "t", {"b": 2, "a": 1})
    assert n == 2


def test_shell_can_enter_explicit_root_but_not_elsewhere(tmp_path):
    """代码仓库不在工作区里：放行显式根目录，但工作区外其它路径仍拒。"""
    import asyncio

    from doubao_agent.sources.script import ScriptSource
    from doubao_agent.types import ToolCall

    ws = tmp_path / "ws"
    repo = tmp_path / "repo"
    other = tmp_path / "other"
    for d in (ws, repo, other):
        d.mkdir()

    src = ScriptSource(ws, extra_roots=[str(repo)])
    assert src._resolve_cwd(str(repo)).name == "repo"
    try:
        src._resolve_cwd(str(other))
    except ValueError as exc:
        assert "outside allowed roots" in str(exc)
    else:
        raise AssertionError("工作区外未放行路径必须被拒")


def test_scrub_keeps_numeric_ids(monkeypatch):
    """纯数字账号/会话 ID 不该被当成密钥替换，否则路径会被打花。"""
    from doubao_agent.core.proc import scrub_text

    monkeypatch.setenv("DOUBAO_OFFICE_SESSION_ID", "1413030229010434")
    text = "路径 /home/user/Doubao/chats/1413030229010434/doubao-agent"
    assert "1413030229010434" in scrub_text(text)


def test_env_file_values_get_scrubbed(tmp_path, monkeypatch):
    """路径黑名单挡不住拼接式读取，值兜底必须在输出里被替换。"""
    from doubao_agent.core import proc

    monkeypatch.setattr(proc, "_SECRET_LITERALS", {})
    env = tmp_path / ".env.local"
    env.write_text("DEMO_TOKEN=sk-demo-abcdef123456\nSHORT=1\n", encoding="utf-8")
    assert proc.register_secret_file_values([tmp_path]) == 1
    out = proc.scrub_text("读到了 sk-demo-abcdef123456 这串")
    assert "sk-demo-abcdef123456" not in out
    assert "<redacted:DEMO_TOKEN>" in out

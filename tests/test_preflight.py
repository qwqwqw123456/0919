"""执行前硬检查：语法错、危险命令、无界扫描必须在调用工具前拦下。"""

from __future__ import annotations

from doubao_agent.core.preflight import check


def test_python_syntax_error_blocked():
    reason = check("script.run_python", {"code": "print('x'"})
    assert reason and "语法错误" in reason


def test_unbounded_scan_blocked_in_shell():
    assert check("script.run_shell", {"command": "du -a / | tail -3"})
    assert check("host.sandbox_execute_bash", {"command": "find / -maxdepth 3"})


def test_unbounded_scan_blocked_in_argv_list():
    code = "import subprocess\nsubprocess.run(['du', '-a', '/'])"
    assert check("script.run_python", {"code": code})


def test_dangerous_blocked():
    assert check("script.run_shell", {"command": "rm -rf /"})


def test_python_walk_from_root_blocked():
    assert check("script.run_python", {"code": "import os\nfor r, d, f in os.walk('/'): pass"})
    assert check("script.run_python", {"code": "from pathlib import Path\nPath('/').rglob('*')"})
    assert check("script.run_python", {"code": "import glob\nglob.glob('/**', recursive=True)"})


def test_plain_readonly_passes():
    assert check("host.sandbox_execute_bash", {"command": "ls -la /home"}) is None
    code = "import os\nprint(sum(1 for _ in os.scandir('/home')))"
    assert check("script.run_python", {"code": code}) is None


def test_other_tools_untouched():
    assert check("system.status", {}) is None


def test_l0_bash_allows_only_readonly():
    """L0 语义的工具只能跑“看一眼”的命令。"""
    ok = [
        "ls -la /home",
        "df -h 2>&1 | head -3",
        "du -x --max-depth=1 /home 2>/dev/null | sort -rn | head -5",
        "ps aux | grep python",
        "git status --short",
        "cat /home/user/x.log | wc -l",
    ]
    for cmd in ok:
        assert check("host.sandbox_execute_bash", {"cmd": cmd}) is None, cmd
    blocked = [
        "echo hi > /tmp/x",
        "python3 -c 'print(1)'",
        "curl https://example.com",
        "ls $(whoami)",
        "systemctl restart agent",
        "rm -rf /tmp/y",
    ]
    for cmd in blocked:
        assert check("host.sandbox_execute_bash", {"cmd": cmd}), cmd


def test_script_shell_still_open_for_writes():
    """写通道没被白名单堵死，只是走了 L1 审计。"""
    assert check("script.run_shell", {"command": "echo hi > /tmp/x"}) is None


def test_egress_default_only_local(monkeypatch):
    import doubao_agent.core.preflight as pf

    monkeypatch.setenv("AGENT_EGRESS_ALLOW", "")
    assert pf.check("script.run_shell", {"command": "curl http://127.0.0.1:8765/api/health"}) is None
    assert pf.check("script.run_shell", {"command": "curl https://api.github.com/user"})


def test_egress_allowlist_hits(monkeypatch):
    import doubao_agent.core.preflight as pf

    monkeypatch.setenv("AGENT_EGRESS_ALLOW", "github.com")
    assert pf.check("script.run_shell", {"command": "curl https://api.github.com/user"}) is None
    assert pf.check("script.run_shell", {"command": "curl https://evil.example.org/x"})


def test_curl_allowed_when_target_is_authorized():
    from doubao_agent.core import grants
    from doubao_agent.core.preflight import check, check_egress

    cmd = "curl -sS https://example.com/"
    assert check_egress(cmd) is not None          # 默认：目标未授权
    assert check("script.run_shell", {"command": cmd}) is not None
    with grants.grant(["example.com"]):
        assert check_egress(cmd) is None
        assert check("script.run_shell", {"command": cmd}) is None
    assert check_egress(cmd) is not None          # 临时授权随作用域失效

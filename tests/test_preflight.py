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

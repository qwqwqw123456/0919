from __future__ import annotations

import pytest

from doubao_agent.core.destructive import preflight

# 「永不自主」边界：命中必须拒，未命中必须放（否则正常开发被误杀）
BLOCKED = [
    "chmod 777 /home/user/agent-state",
    "chown -R root:root /tmp/x",
    "chattr +i /etc/passwd",
    "git push --force origin main",
    "git push -f origin feat",
    "git reset --hard HEAD~3",
    "git clean -df",
    "sudo apt install foo",
    "su - root",
    "echo 'x: 1' > policy-rules.yaml",
    "sed -i 's/L3/L1/' /home/user/Doubao/chats/1413030229010434/doubao-agent/policy-rules.yaml",
    "cat /tmp/new.yaml > agent.yaml",
]
ALLOWED = [
    "ls -la /tmp",
    "git status",
    "git push origin feat/evolution-layer",
    "git reset --soft HEAD~1",
    "echo hello > notes.txt",
    "python3 -m pytest -q",
    "rm -rf /home/user/agent-state/.trash/old",  # 删除走回收站，不是边界
]


@pytest.mark.parametrize("command", BLOCKED)
def test_self_boundary_blocks(command: str) -> None:
    guard = preflight(command, "/home/user/agent-state")
    assert guard["blocked"] is True, f"未拦住：{command}"
    assert guard["reason"]


@pytest.mark.parametrize("command", ALLOWED)
def test_self_boundary_allows(command: str) -> None:
    guard = preflight(command, "/home/user/agent-state")
    assert guard["blocked"] is False, f"误杀：{command} :: {guard['reason']}"

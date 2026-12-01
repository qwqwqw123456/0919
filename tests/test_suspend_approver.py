"""无人值守入口的审批人：daemon 曾经没有 approver，需要审批的动作被静默硬拒。

后果链：需要审批 → Decision(False, "未配置审批人，已拒绝") → 任务做不完 →
autopilot 换个新会话重开 → 又撞同一个门 → 25 次循环，进程里攒 87 个没收尾的会话。
"""

import sqlite3

import pytest

from doubao_agent.core.permissions import PermissionMode, PermissionPolicy
from doubao_agent.core.suspend import PendingTaskStore, SuspendApprover, SuspendHalt
from doubao_agent.types import Risk


class FakeSpec:
    def __init__(self, name="script.run_shell", risk=Risk.IRREVERSIBLE):
        self.name = name
        self.risk = risk
        self.tags = ()
        self.description = ""


class FakeCall:
    def __init__(self, arguments=None):
        self.arguments = arguments or {"command": "rm -f /tmp/x"}


def _rows(db):
    con = sqlite3.connect(str(db))
    try:
        return con.execute("SELECT id, tool, status FROM pending_tasks ORDER BY id").fetchall()
    finally:
        con.close()


@pytest.mark.asyncio
async def test_suspend_instead_of_hard_deny(tmp_path):
    db = tmp_path / "agent.db"
    policy = PermissionPolicy(PermissionMode.MANUAL, SuspendApprover(db))
    with pytest.raises(SuspendHalt) as exc:
        await policy.authorize(FakeSpec(), FakeCall())
    assert exc.value.pending["id"] >= 1
    rows = _rows(db)
    assert len(rows) == 1 and rows[0][2] == "pending"


@pytest.mark.asyncio
async def test_same_action_reuses_open_pending(tmp_path):
    """无人值守会一轮一轮重开同一个任务，不能每轮刷一条新待办。"""
    db = tmp_path / "agent.db"
    approver = SuspendApprover(db)
    policy = PermissionPolicy(PermissionMode.MANUAL, approver)
    first = second = None
    with pytest.raises(SuspendHalt) as e1:
        await policy.authorize(FakeSpec(), FakeCall())
    first = e1.value.pending["id"]
    with pytest.raises(SuspendHalt) as e2:
        await policy.authorize(FakeSpec(), FakeCall())
    second = e2.value.pending["id"]
    assert first == second
    assert len(_rows(db)) == 1


@pytest.mark.asyncio
async def test_different_args_new_pending(tmp_path):
    db = tmp_path / "agent.db"
    policy = PermissionPolicy(PermissionMode.MANUAL, SuspendApprover(db))
    with pytest.raises(SuspendHalt) as e1:
        await policy.authorize(FakeSpec(), FakeCall({"command": "a"}))
    with pytest.raises(SuspendHalt):
        await policy.authorize(FakeSpec(), FakeCall({"command": "b"}))
    assert len(_rows(db)) == 2
    assert e1.value.pending["id"] == 1


@pytest.mark.asyncio
async def test_no_approver_still_hard_denies(tmp_path):
    """没配审批人仍然是拒绝：不能因为这次修复就默认放行。"""
    db = tmp_path / "agent.db"
    PendingTaskStore(db).close()
    policy = PermissionPolicy(PermissionMode.MANUAL, None)
    decision = await policy.authorize(FakeSpec(), FakeCall())
    assert decision.allowed is False
    assert decision.needs_approval is True
    assert _rows(db) == []

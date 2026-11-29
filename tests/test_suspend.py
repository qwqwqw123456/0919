from __future__ import annotations

import asyncio
import time

import pytest

from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.suspend import PendingTaskStore, SuspendHalt, parse_decision
from doubao_agent.core.trust import TrustStore, scope_of
from doubao_agent.types import Risk, ToolCall, ToolSpec


@pytest.fixture()
def store(tmp_path):
    store = PendingTaskStore(tmp_path / "agent.db")
    yield store
    store.close()


def _spec(risk: Risk = Risk.SENIOR) -> ToolSpec:
    # 新口径下唯一会挂起的是付费动作
    return ToolSpec(name="billing.pay_order", description="创建支付订单", risk=risk)


def _call(args: dict | None = None) -> ToolCall:
    return ToolCall(name="billing.pay_order", arguments=args or {"amount": 9.9})


def test_parse_decision_words():
    assert parse_decision("同意")["allow"] is True
    # 「不同意」必须先判，否则会被「同意」吃掉
    assert parse_decision("不同意")["allow"] is False
    assert parse_decision("拒绝")["allow"] is False
    assert parse_decision("放行 3")["pending_id"] == 3
    assert parse_decision("同意，以后这个目录不用问我")["remember"] is True
    assert parse_decision("帮我看下今天的日程") is None
    assert parse_decision("") is None


def test_create_and_list(store):
    pending = store.create("host.sandbox_write_file", "L2 不可逆", arguments={"path": "/home/user/a.md"}, risk="L2", task="整理笔记")
    assert pending["id"] >= 1
    assert pending["args_key"]
    rows = store.list("pending")
    assert [row["id"] for row in rows] == [pending["id"]]
    assert rows[0]["task"] == "整理笔记"


def test_only_latest_open_is_returned(store):
    older = store.create("t.a", "L2", arguments={"path": "/a"})
    newer = store.create("t.b", "L3", arguments={"path": "/b"})
    assert store.latest_open()["id"] == newer["id"]
    store.decide(newer["id"], True)
    assert store.latest_open()["id"] == older["id"]


def test_expired_is_swept_and_not_decidable(store):
    pending = store.create("t.a", "L3", arguments={"path": "/x"}, timeout=60, now=time.time() - 120)
    assert store.sweep() == 1
    assert store.get(pending["id"])["status"] == "expired"
    again = store.decide(pending["id"], True)
    assert again["status"] == "expired"
    assert store.latest_open() is None


def test_approve_issues_single_use_permit(store):
    pending = store.create("t.a", "L2", arguments={"path": "/x/y"})
    store.decide(pending["id"], True, by="chat")
    assert store.get(pending["id"])["status"] == "approved"
    assert store.consume("t.a", {"path": "/x/y"}) is True
    assert store.consume("t.a", {"path": "/x/y"}) is False  # 用后即焚
    assert store.consume("t.a", {"path": "/other"}) is False  # 参数指纹不同不认


def test_suspend_then_resume_goes_through_policy(store):
    """真实链路：L3 触发挂起 → 批准 → 同一调用在恢复轮被放行。"""
    policy_1 = PermissionPolicy("guarded", None)

    async def approver(spec, call, reason):
        pending = store.create(spec.name, reason, arguments=dict(call.arguments), risk=spec.risk.value, task="清理数据")
        raise SuspendHalt(pending)

    policy_1.approver = approver
    with pytest.raises(SuspendHalt) as halted:
        asyncio.run(policy_1.authorize(_spec(), _call()))

    pending_id = halted.value.pending["id"]
    store.decide(pending_id, True, by="chat")

    policy_2 = PermissionPolicy("guarded", None, permits=store)
    decision = asyncio.run(policy_2.authorize(_spec(), _call()))
    assert decision.allowed is True
    assert "一次性授权" in decision.reason
    # 第二遍没有额度了，回到要人确认
    again = asyncio.run(policy_2.authorize(_spec(), _call()))
    assert again.allowed is False


def test_deny_blocks_and_no_permit(store):
    pending = store.create("t.a", "L3", arguments={"path": "/x"})
    store.decide(pending["id"], False, by="chat")
    assert store.get(pending["id"])["status"] == "denied"
    assert store.consume("t.a", {"path": "/x"}) is False


def test_decide_is_idempotent(store):
    pending = store.create("t.a", "L3", arguments={"path": "/x"})
    store.decide(pending["id"], True, by="first")
    again = store.decide(pending["id"], False, by="second")
    assert again["status"] == "approved"
    assert again["decided_by"] == "first"


def test_remember_pins_scope(tmp_path):
    """「以后不用问」= 把范围钉进信任分，只影响 L2。"""
    trust = TrustStore(tmp_path / "agent.db", threshold=0.99, min_samples=50)
    try:
        args = {"path": "/home/user/notes/a.md"}
        scope = scope_of(args)
        allowed, _ = trust.allow("host.sandbox_write_file", scope)
        assert allowed is False
        trust.pin("host.sandbox_write_file", scope)
        allowed, why = trust.allow("host.sandbox_write_file", scope)
        assert allowed is True
        assert "钉过" in why
        # 别的范围不受影响
        assert trust.allow("host.sandbox_write_file", "path:/etc")[0] is False
        assert trust.unpin("host.sandbox_write_file", scope) == 1
    finally:
        trust.close()


async def test_agent_suspends_then_resumes_end_to_end(tmp_path) -> None:
    """真实链路：Agent 撞 L3 → 挂起退出（session=suspended）→ 对话批准 → 重跑通过。"""
    from conftest import FakeSource, _registry

    from doubao_agent.core.agent import Agent
    from doubao_agent.core.audit import AuditLog
    from doubao_agent.core.memory import MemoryStore
    from doubao_agent.core.session import SessionStore
    from doubao_agent.providers.mock import MockProvider

    db = tmp_path / "agent.db"
    registry = await _registry(FakeSource(risk=Risk.SENIOR))
    tasks = PendingTaskStore(db)
    sessions = SessionStore(db)
    audit = AuditLog(tmp_path / "runs")

    async def approver(spec, call, reason):
        ctx = __import__("doubao_agent.core.suspend", fromlist=["CURRENT_TASK"]).CURRENT_TASK.get() or {}
        pending = tasks.create(
            spec.name, reason, arguments=dict(call.arguments or {}), risk=spec.risk.value,
            task=str(ctx.get("task") or ""), session_id=str(ctx.get("session_id") or ""),
        )
        raise SuspendHalt(pending)

    script = [
        {"content": None, "tool_calls": [{"id": "c1", "name": "fake.ping", "arguments": {"x": 1, "amount": 9.9}}]},
        {"content": "完成", "tool_calls": []},
    ]
    agent_1 = Agent(
        registry=registry,
        provider=MockProvider(script=list(script)),
        policy=PermissionPolicy("guarded", approver),
        sessions=sessions,
        audit=audit,
        memory=MemoryStore(db),
        max_steps=3,
    )
    halted = await agent_1.run("清一下数据")
    assert halted["status"] == "suspended"
    assert "安全拦截" in halted["answer"]
    suspended_session = halted["session_id"]
    assert sessions.get(suspended_session)["status"] == "suspended"
    assert tasks.list("pending"), "挂起必须落库，否则进程退出就丢了"

    pending = tasks.latest_open()
    tasks.decide(pending["id"], True, by="chat")

    source = FakeSource(risk=Risk.SENIOR)
    registry_2 = await _registry(source)
    agent_2 = Agent(
        registry=registry_2,
        provider=MockProvider(script=list(script)),
        policy=PermissionPolicy("guarded", None, permits=tasks),
        sessions=sessions,
        audit=audit,
        memory=MemoryStore(db),
        max_steps=3,
    )
    resumed = await agent_2.run("清一下数据")
    assert resumed["status"] == "completed"
    assert source.calls, "批准后同一调用必须真的执行"
    tasks.close()

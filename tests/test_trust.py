from __future__ import annotations

import asyncio

import pytest

from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.trust import TrustStore, scope_of
from doubao_agent.types import Risk, ToolCall, ToolSpec


@pytest.fixture()
def store(tmp_path):
    store = TrustStore(tmp_path / "agent.db", threshold=0.75, min_samples=4)
    yield store
    store.close()


def test_score_rises_with_success(store):
    for _ in range(6):
        store.record("tool.a", "path:/home/user", True)
    entry = store.get("tool.a", "path:/home/user")
    assert entry["samples"] == 6
    assert entry["score"] > 0.75


def test_not_enough_samples(store):
    for _ in range(3):
        store.record("tool.a", "path:/x", True)
    allowed, why = store.allow("tool.a", "path:/x")
    assert not allowed
    assert "样本不足" in why


def test_allow_after_enough_success(store):
    for _ in range(6):
        store.record("tool.a", "path:/x", True)
    allowed, why = store.allow("tool.a", "path:/x")
    assert allowed, why
    assert "信任分" in why


def test_any_failure_resets_streak(store):
    for _ in range(6):
        store.record("tool.a", "path:/x", True)
    store.record("tool.a", "path:/x", False)
    allowed, why = store.allow("tool.a", "path:/x")
    assert not allowed
    assert "连续失败" in why
    store.record("tool.a", "path:/x", True)
    assert store.get("tool.a", "path:/x")["streak_fail"] == 0


def test_scope_of_path_and_command():
    assert scope_of({"path": "/home/user/project/a.txt"}) == "path:/home/user"
    assert scope_of({"command": "ls -la /tmp"}) == "cmd:ls"
    assert scope_of({"url": "https://example.com/api"}) == "url:example.com"
    assert scope_of({}) == "any"


def test_policy_l2_passes_without_any_trust(store):
    """新口径：L1/L2 直接放行，不需要先攒信任分。"""
    policy = PermissionPolicy("guarded", approver=None, trust=store)
    spec = ToolSpec(name="tool.write", description="写文件", risk=Risk.IRREVERSIBLE, input_schema={})
    call = ToolCall(name="tool.write", arguments={"path": "/home/user/a.txt"})
    decision = asyncio.run(policy.authorize(spec, call))
    assert decision.allowed
    assert "直接放行" in decision.reason


def test_policy_nonpaid_l3_also_passes(store):
    """系统级但非付费：按用户口径不再拦，直接放行（L3 只留给付费）。"""
    policy = PermissionPolicy("guarded", approver=None, trust=store)
    spec = ToolSpec(name="host.sudo_install", description="系统安装", risk=Risk.SENIOR, input_schema={})
    call = ToolCall(name="host.sudo_install", arguments={"path": "/usr/local/bin"})
    decision = asyncio.run(policy.authorize(spec, call))
    assert decision.allowed
    assert "直接放行" in decision.reason


def test_policy_paid_always_asks(store):
    """唯一必须人点头的：付费。信任分再高也不放行。"""
    for _ in range(10):
        store.record("pay.order", "any", True)
    policy = PermissionPolicy("guarded", approver=None, trust=store)
    spec = ToolSpec(name="pay.order", description="支付订单", risk=Risk.READ, input_schema={})
    call = ToolCall(name="pay.order", arguments={"amount": 1})
    decision = asyncio.run(policy.authorize(spec, call))
    assert not decision.allowed
    assert "付费" in decision.reason

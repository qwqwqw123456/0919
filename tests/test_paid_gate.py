from __future__ import annotations

import asyncio

import pytest

from doubao_agent.core.permissions import PermissionPolicy, is_paid_tool
from doubao_agent.types import Risk, ToolCall, ToolSpec


def test_paid_by_name():
    assert is_paid_tool(ToolSpec(name="pay.order", description="下单")) is True
    assert is_paid_tool(ToolSpec(name="billing.charge_card", description="扣款")) is True
    assert is_paid_tool(ToolSpec(name="api.checkout", description="结算")) is True
    assert is_paid_tool(ToolSpec(name="api.refund", description="退款")) is True


def test_payload_is_not_paid():
    # 容易被 "pay" 子串误伤的普通工具
    assert is_paid_tool(ToolSpec(name="http.send_payload", description="发送数据")) is False
    assert is_paid_tool(ToolSpec(name="file.write_text", description="写文本")) is False


def test_paid_by_tag_and_chinese():
    assert is_paid_tool(ToolSpec(name="x.y", description="普通", tags=("paid",))) is True
    assert is_paid_tool(ToolSpec(name="x.z", description="购买会员")) is True


def test_paid_by_amount_argument():
    spec = ToolSpec(name="x.w", description="写文件")
    assert is_paid_tool(spec, ToolCall(name="x.w", arguments={"amount": 9.9})) is True
    assert is_paid_tool(spec, ToolCall(name="x.w", arguments={"amount": "0"})) is False
    assert is_paid_tool(spec, ToolCall(name="x.w", arguments={"price": "12.00"})) is True
    assert is_paid_tool(spec, ToolCall(name="x.w", arguments={"path": "/tmp/a"})) is False


def test_explicit_paid_tools_list():
    spec = ToolSpec(name="vendor.unknown", description="说不清干什么")
    assert is_paid_tool(spec) is False
    assert is_paid_tool(spec, None, ["vendor.unknown"]) is True


def test_paid_asks_even_in_auto_mode():
    """付费必须人点头，auto 档也不例外（不论金额）。"""
    policy = PermissionPolicy("auto")
    spec = ToolSpec(name="pay.order", description="支付订单", risk=Risk.READ)
    decision = asyncio.run(policy.authorize(spec, ToolCall(name="pay.order", arguments={"amount": 1})))
    assert decision.needs_approval is True
    assert decision.allowed is False
    assert "付费" in decision.reason


@pytest.mark.parametrize("risk", [Risk.REVERSIBLE, Risk.IRREVERSIBLE, Risk.SENIOR])
def test_nonpaid_passes_in_guarded(risk):
    policy = PermissionPolicy("guarded")
    spec = ToolSpec(name="file.write_text", description="写文本", risk=risk)
    decision = asyncio.run(policy.authorize(spec, ToolCall(name="file.write_text", arguments={"path": "/tmp/a"})))
    assert decision.allowed is True
    assert decision.needs_approval is False


def test_manual_mode_still_asks_for_writes():
    """manual 是用户可选的“全手动”档，不随这次口径改动。"""
    policy = PermissionPolicy("manual")
    spec = ToolSpec(name="file.write_text", description="写文本", risk=Risk.REVERSIBLE)
    decision = asyncio.run(policy.authorize(spec, ToolCall(name="file.write_text")))
    assert decision.allowed is False

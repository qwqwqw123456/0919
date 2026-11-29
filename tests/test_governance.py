from __future__ import annotations

from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.types import Risk, ToolCall, ToolSpec


async def test_guarded_mode_passes_nonpaid_l2_without_approver() -> None:
    """用户口径：L1/L2 直接放行，只有付费才要人确认。"""
    policy = PermissionPolicy("guarded")
    spec = ToolSpec(name="crm.delete", description="delete a record", risk=Risk.IRREVERSIBLE)
    decision = await policy.authorize(spec, ToolCall(name="crm.delete"))
    assert decision.needs_approval is False
    assert decision.allowed is True


async def test_guarded_mode_asks_for_paid() -> None:
    policy = PermissionPolicy("guarded")
    spec = ToolSpec(name="crm.pay_order", description="支付订单", risk=Risk.IRREVERSIBLE)
    decision = await policy.authorize(spec, ToolCall(name="crm.pay_order", arguments={"amount": 88}))
    assert decision.needs_approval is True
    assert decision.allowed is False


async def test_guarded_mode_allows_read() -> None:
    policy = PermissionPolicy("guarded")
    spec = ToolSpec(name="crm.list", description="list records", risk=Risk.READ)
    decision = await policy.authorize(spec, ToolCall(name="crm.list"))
    assert decision.allowed is True


async def test_policy_rule_preauthorizes_without_approver() -> None:
    policy = PermissionPolicy(
        "guarded",
        rules=[
            {
                "tool": "send_message",
                "arguments": {"target_id": "self"},
                "risk": "L2",
                "reason": "仅本人",
            }
        ],
    )
    spec = ToolSpec(name="send_message", description="send", risk=Risk.IRREVERSIBLE)

    hit = await policy.authorize(
        spec, ToolCall(name="send_message", arguments={"target_id": "self"})
    )
    assert hit.allowed is True
    assert hit.needs_approval is False
    assert "仅本人" in hit.reason

    miss = await policy.authorize(
        spec, ToolCall(name="send_message", arguments={"target_id": "other"})
    )
    # 新口径：非付费 L2 直接放行；规则只负责“提前放行并写明理由”，不再靠它拦人
    assert miss.allowed is True
    assert "直接放行" in miss.reason


async def test_policy_rule_respects_risk_ceiling() -> None:
    policy = PermissionPolicy("guarded", rules=[{"tool": "*", "risk": "L1"}])
    # 用付费工具测 ceiling：非付费的 L3 现在会直接放行，测不出规则上限
    spec = ToolSpec(name="crm.pay_order", description="支付订单", risk=Risk.SENIOR)
    decision = await policy.authorize(spec, ToolCall(name="crm.pay_order"))
    assert decision.allowed is False


async def test_policy_rule_matches_source_prefixed_tool_name() -> None:
    policy = PermissionPolicy(
        "guarded",
        rules=[{"tool": "send_message", "arguments": {"target_id": "self"}, "risk": "L2"}],
    )
    spec = ToolSpec(name="native.send_message", description="send", risk=Risk.IRREVERSIBLE)
    decision = await policy.authorize(
        spec, ToolCall(name="native.send_message", arguments={"target_id": "self"})
    )
    assert decision.allowed is True
    assert decision.needs_approval is False

from __future__ import annotations

import re

from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatchcase
from typing import Any, Awaitable, Callable

from ..utils import senior_markers
from ..types import Risk, ToolCall, ToolSpec
from .trust import scope_of

Approver = Callable[[ToolSpec, ToolCall, str], Awaitable[bool]]

_RISK_RANK = {
    Risk.READ: 0,
    Risk.REVERSIBLE: 1,
    Risk.IRREVERSIBLE: 2,
    Risk.SENIOR: 3,
}


class PermissionMode(str, Enum):
    AUTO = "auto"          # 除 L3 外全自动
    GUARDED = "guarded"    # L2 起确认
    MANUAL = "manual"      # 除只读外都确认


@dataclass
class Decision:
    allowed: bool
    needs_approval: bool
    reason: str = ""


@dataclass(frozen=True)
class PolicyRule:
    """规则预授权：命中即放行，替代无人值守场景下的人工审批。

    tool 支持通配符（如 `send_*`）；risk 是允许的最高风险等级；
    arguments 是必须全部相等的参数约束（如 {"target_id": "self"}）。
    """

    tool: str = "*"
    risk: str = Risk.SENIOR.value
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = "预授权规则"

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> "PolicyRule":
        return cls(
            tool=str(item.get("tool") or "*"),
            risk=str(item.get("risk") or Risk.SENIOR.value).upper(),
            arguments=dict(item.get("arguments") or {}),
            reason=str(item.get("reason") or "预授权规则"),
        )

    def allows(self, spec: ToolSpec, call: ToolCall) -> bool:
        # 注册表会把工具名限定为 `<source>.<name>`，规则按裸名或全名都应能命中。
        names = {spec.name, spec.name.rsplit(".", 1)[-1]}
        if not any(fnmatchcase(name, self.tool) for name in names):
            return False
        try:
            ceiling = _RISK_RANK[Risk(self.risk)]
        except (KeyError, ValueError):
            return False
        if _RISK_RANK[spec.risk] > ceiling:
            return False
        return all(call.arguments.get(key) == value for key, value in self.arguments.items())


_PAID_NAME = re.compile(
    r"(?:^|[._\-/])(pay|payment|payments|prepay|checkout|purchase|subscribe|recharge|billing|charge|refund)(?:$|[._\-/])"
)
_PAID_TAGS = frozenset({"paid", "payment", "billing", "purchase", "checkout", "paid_api"})
_PAID_CN = ("支付", "付款", "付费", "下单", "购买", "充值", "订阅", "续费", "计费", "结算", "扣费", "退款")
_PAID_EN_DESC = ("payment", "checkout", "purchase", "billing", "subscribe", "recharge", "place order", "paywall")
_PAID_AMOUNT_KEYS = ("amount", "price", "total", "cost", "spend", "fee")


def is_paid_tool(spec: ToolSpec, call: ToolCall | None = None, extra: tuple[str, ...] | list[str] = ()) -> bool:
    """唯一高危口径：是不是要花钱的动作。

    人定的规则：L1 / L2 直接放行，只有付费必须人点头（不论金额）。
    所以判定要保守：名字、tag、描述、参数金额任一命中就算付费。
    """
    tags = {str(tag).lower() for tag in (spec.tags or ())}
    if tags & _PAID_TAGS:
        return True
    if spec.name in set(extra or ()):
        return True
    if _PAID_NAME.search(str(spec.name).lower()):
        return True
    blob = f"{spec.name} {spec.description}".lower()
    if any(word in blob for word in _PAID_EN_DESC):
        return True
    if any(word in str(spec.description or "") for word in _PAID_CN):
        return True
    args = dict((call.arguments if call is not None else {}) or {})
    if args.get("paid") is True:
        return True
    for key in _PAID_AMOUNT_KEYS:
        value = args.get(key)
        if value is None:
            continue
        try:
            if float(value) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


class PermissionPolicy:
    """Reversibility-based gating plus explicit preauthorization rules."""

    def __init__(
        self,
        mode: str | PermissionMode = PermissionMode.GUARDED,
        approver: Approver | None = None,
        rules: list[dict[str, Any] | PolicyRule] | None = None,
        deny: list[dict[str, Any]] | None = None,
        trust: Any = None,
        permits: Any = None,
        paid_tools: list[str] | None = None,
    ) -> None:
        try:
            self.mode = PermissionMode(mode)
        except ValueError:
            self.mode = PermissionMode.GUARDED
        self.approver = approver
        self.trust = trust
        # 对话式挂起恢复：批准后给「工具 + 参数指纹」发一次性授权，这里只花一次
        self.permits = permits
        # 显式付费工具名单（配置里可加），与关键词判定取并集
        self.paid_tools = tuple(str(name) for name in (paid_tools or []))
        self.rules = [
            rule if isinstance(rule, PolicyRule) else PolicyRule.from_dict(rule)
            for rule in rules or []
        ]
        # 自然语言策略编译出来的硬禁止：命中工具名或参数里出现标记就拒，连审批都不进
        self.deny = [dict(item) for item in (deny or []) if item.get("pattern")]

    def _match_deny(self, spec: ToolSpec, call: ToolCall) -> dict[str, Any] | None:
        blob = (str(spec.name) + " " + repr(call.arguments or {})).lower()
        for item in self.deny:
            if str(item.get("pattern") or "").lower() in blob:
                return item
        return None

    def _match_rule(self, spec: ToolSpec, call: ToolCall) -> PolicyRule | None:
        return next((rule for rule in self.rules if rule.allows(spec, call)), None)

    async def authorize(self, spec: ToolSpec, call: ToolCall) -> Decision:
        hit = self._match_deny(spec, call)
        if hit is not None:
            return Decision(False, False, f"策略禁止（{hit.get('reason') or hit.get('pattern')}）")
        rule = self._match_rule(spec, call)
        if rule is not None:
            return Decision(True, False, f"policy: {rule.reason}")
        if self.permits is not None and self.permits.consume(spec.name, dict(call.arguments or {})):
            return Decision(True, False, "resume: 一次性授权（对应挂起已被批准，用后即焚）")

        risk = spec.risk
        args = dict(call.arguments or {})
        # 描述里的 `sudo` 参数名不等于本次调用提权：只有真的传了 sudo=True 才按 L3 处理。
        if risk is Risk.SENIOR and senior_markers(spec.name, spec.description) == ["sudo"] \
                and args.get("sudo") is not True:
            risk = Risk.REVERSIBLE

        # 唯一高危口径：付费。L1 可逆写、L2 不可逆写都直接跑；
        # 只要要花钱（工具名/tag/描述/参数金额任一命中），一律走人确认。
        paid = is_paid_tool(spec, call, self.paid_tools)

        if self.mode is PermissionMode.AUTO:
            if paid:
                return await self._ask(spec, call, "L3 付费动作（唯一高危，必须人确认）")
            return Decision(True, False, f"auto: 非付费直接放行（原 {risk.value}）")

        if self.mode is PermissionMode.GUARDED:
            if paid:
                return await self._ask(spec, call, "L3 付费动作（唯一高危，必须人确认）")
            return Decision(True, False, f"guarded: L1/L2 直接放行（原 {risk.value}，唯一 L3 是付费）")

        # MANUAL
        if risk is Risk.READ:
            return Decision(True, False, "manual: read-only")
        return await self._ask(spec, call, f"{risk.value} 写操作")

    async def _ask(self, spec: ToolSpec, call: ToolCall, reason: str) -> Decision:
        if self.approver is None:
            return Decision(False, True, f"{reason}：未配置审批人，已拒绝")
        approved = await self.approver(spec, call, reason)
        return Decision(approved, True, f"{reason}：{'已批准' if approved else '已拒绝'}")

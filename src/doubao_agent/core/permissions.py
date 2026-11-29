from __future__ import annotations

import re

from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from ..utils import senior_markers
from ..types import Risk, ToolCall, ToolSpec
from .scope import TIER_AUTHORIZED, extract_targets, is_active_tool, is_exploit_call, looks_offensive
from .trust import scope_of

if TYPE_CHECKING:
    from .policy_rules import RuleFile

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


_ACTION_KEYS = (
    "command", "cmd", "script", "shell", "action", "op", "operation",
    "tool", "tool_name", "name", "target", "url", "query", "path", "pattern",
)
# 命令行类参数常以列表给出：拼成一行再判词边界，才不会漏掉 toolbox.run 这种转发调用
_LIST_KEYS = ("args", "argv", "params", "arguments")
_ASCII_WORD = re.compile(r"[a-z0-9_.-]+")


def _token_hit(word: str, haystack: str) -> bool:
    """英文词按独立词边界命中：rm 不命中 format，cat 不命中 concatenate。"""
    if not word or not haystack:
        return False
    boundary = r"[a-z0-9_-]"
    return re.search(rf"(?<!{boundary}){re.escape(word)}(?!{boundary})", haystack) is not None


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
        scope: Any = None,
        scope_enforce: bool = True,
        rules_file: RuleFile | None = None,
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
        # 授权范围：传了 store 才启用；范围内执行期全自动，越界只拒这一步
        self.scope = scope
        self.scope_enforce = bool(scope_enforce)
        self.rules = [
            rule if isinstance(rule, PolicyRule) else PolicyRule.from_dict(rule)
            for rule in rules or []
        ]
        # 自然语言策略编译出来的硬禁止：命中工具名或参数里出现标记就拒，连审批都不进
        self.deny = [dict(item) for item in (deny or []) if item.get("pattern")]
        # 独立规则文件（路径前缀 / 命令白名单 / 金额上限 / 工具参数规则）
        self.rules_file = rules_file

    def _match_deny(self, spec: ToolSpec, call: ToolCall) -> dict[str, Any] | None:
        """硬禁止匹配：按词边界 + 只判「动作值」，不判整段 repr。

        以前把 `name + repr(args)` 整块小写做子串匹配，参数里只要**提到**某个词就拒
        （例如说明文本写「删除前先备份」也会命中「删除」），历史上一共误伤 115 次。
        现在：英文词要求独立词边界（rm 不会命中 format），中文词只看命令/动作类字段的值。
        """
        args = dict(call.arguments or {})
        name = str(spec.name).lower()
        values = [
            str(args.get(key) or "").lower()
            for key in _ACTION_KEYS
            if isinstance(args.get(key), (str, int, float))
        ]
        values += [
            " ".join(str(part) for part in args[key]).lower()
            for key in _LIST_KEYS
            if isinstance(args.get(key), (list, tuple))
        ]
        for item in self.deny:
            pattern = str(item.get("pattern") or "").lower().strip()
            if not pattern:
                continue
            if _ASCII_WORD.fullmatch(pattern):
                if _token_hit(pattern, name) or any(_token_hit(pattern, value) for value in values):
                    return item
                continue
            # 中文或短语：只对动作值判，避免说明文字误伤
            if pattern in name or any(pattern in value for value in values):
                return item
        return None

    def _match_rule(self, spec: ToolSpec, call: ToolCall) -> PolicyRule | None:
        return next((rule for rule in self.rules if rule.allows(spec, call)), None)

    def _match_rules_file(self, spec: ToolSpec, call: ToolCall) -> str | None:
        """独立规则文件命中：路径前缀 / 命令白名单 / 工具参数规则，且金额未超上限。

        超上限不预授权，落到后面的常规闸；规则文件只做预授权，不能放开付费闸与 scope 闸。
        """
        rf = self.rules_file
        if rf is None:
            return None
        args = dict(call.arguments or {})
        if not rf.within_cap(args):
            return None
        if rf.path_hit(args) or rf.command_hit(args):
            return rf.source or "rules file"
        if any(rule.allows(spec, call) for rule in rf.rules):
            return rf.source or "rules file"
        return None

    def _scope_gate(self, spec: ToolSpec, call: ToolCall) -> Decision | None:
        """授权范围闸：只管主动对外的手，普通读写/检索一律不碰。

        判定口径：声明式主动工具（tags 含 active/scan/exploit 等，或工具名带 scan 语义）
        以及参数里出现 nmap/sqlmap 这类主动工具标记的调用，必须落在生效 scope 的目标集合内。
        越界只拒本次调用（needs_approval=False），调用方接着跑别的步骤。
        """
        if self.scope is None or not self.scope_enforce:
            return None
        args = dict(call.arguments or {})
        if not (is_active_tool(spec) or looks_offensive(args, spec.name)):
            return None

        current = self.scope.active()
        targets = extract_targets(args)
        if not targets:
            return Decision(
                False, False,
                "scope: 主动工具必须显式给出目标（host / IP / URL），目标为空一律不跑",
            )
        if current is None:
            return Decision(
                False, False,
                "scope: 没有生效的授权范围，先 `doubao-agent scope issue --tier loopback`（本机靶场免签）",
            )
        if not current.allows_tool(spec.name):
            return Decision(
                False, False, f"scope: #{current.id}（{current.label}）不含工具 {spec.name}",
            )
        outside = [t for t in targets if not current.allows_target(t)]
        if outside:
            return Decision(
                False, False,
                f"scope: 目标 {', '.join(outside[:3])} 不在 #{current.id}（{current.label}）的授权范围内"
                f"（本步已拒，其余步骤继续）",
            )
        if current.tier != TIER_AUTHORIZED and is_exploit_call(spec, args):
            return Decision(
                False, False,
                "scope: 利用类动作（sqlmap/爆破/反弹/凭证窃取）不在侦察档内，"
                "要做就签 authorized 并给目标清单",
            )
        return None

    async def authorize(self, spec: ToolSpec, call: ToolCall) -> Decision:
        hit = self._match_deny(spec, call)
        if hit is not None:
            return Decision(False, False, f"策略禁止（{hit.get('reason') or hit.get('pattern')}）")
        # 授权范围先于规则：范围内全自动，越界就是越界，规则不能替它开路
        scope_decision = self._scope_gate(spec, call)
        if scope_decision is not None:
            return scope_decision
        rule = self._match_rule(spec, call)
        if rule is not None:
            return Decision(True, False, f"policy: {rule.reason}")
        file_hit = self._match_rules_file(spec, call)
        if file_hit is not None:
            return Decision(True, False, f"rules file: {file_hit}")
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

"""独立预授权规则文件：路径前缀 / 命令白名单 / 金额上限 / 工具参数规则。

规则从 `agent.yaml` 抽到单独的 YAML 文件（默认 `<workspace>/policy-rules.yaml`）：
改规则只动这个文件，不需要改 `agent.yaml`；`agent.yaml` 里只留一个路径指针
（`rules_file`，或环境变量 `AGENT_RULES_FILE` 覆盖）。

文件缺失或损坏时回退空规则，不拖垮启动；兼容历史写在 `agent.yaml:auto_approve`
里的工具参数规则（`PermissionPolicy.rules`），两套规则在授权层合并生效。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .permissions import PolicyRule

PATH_KEYS = ("path", "file", "target", "dest", "src", "directory", "dir")
COMMAND_KEYS = ("command", "cmd", "script", "shell")
AMOUNT_KEYS = ("amount", "price", "total", "cost", "spend", "fee")


def _str_values(args: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    values: list[str] = []
    for key in keys:
        value = args.get(key)
        if isinstance(value, (str, int, float)):
            values.append(str(value))
        elif isinstance(value, (list, tuple)):
            values.append(" ".join(str(v) for v in value))
    return values


@dataclass
class RuleFile:
    """独立规则文件的解析结果。

    - `path_prefixes`：路径类参数前缀命中即预授权；
    - `commands`：命令首词或整行前缀命中即预授权；
    - `amount_cap`：金额上限，调用带金额参数且超过上限时不预授权（落到常规闸）；
    - `rules`：与 `agent.yaml:auto_approve` 同构的工具/参数规则。
    """

    path_prefixes: list[str] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)
    amount_cap: float | None = None
    rules: list[PolicyRule] = field(default_factory=list)
    source: str = ""

    def path_hit(self, args: dict[str, Any]) -> str | None:
        for value in _str_values(args, PATH_KEYS):
            for prefix in self.path_prefixes:
                if value.startswith(prefix):
                    return prefix
        return None

    def command_hit(self, args: dict[str, Any]) -> str | None:
        for value in _str_values(args, COMMAND_KEYS):
            tokens = value.split()
            head = tokens[0] if tokens else ""
            for entry in self.commands:
                if value == entry or head == entry or value.startswith(entry + " "):
                    return entry
        return None

    def amount(self, args: dict[str, Any]) -> float | None:
        for key in AMOUNT_KEYS:
            value = args.get(key)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    def within_cap(self, args: dict[str, Any]) -> bool:
        """金额未超上限才允许被规则预授权；不带金额参数视为不触发上限。"""
        if self.amount_cap is None:
            return True
        amount = self.amount(args)
        return amount is None or amount <= self.amount_cap


def load_rules_file(path: str | Path | None) -> RuleFile:
    """加载独立规则文件。

    路径为空、文件缺失、YAML 损坏或结构不对都回退空规则，并把来源路径记进
    `source` 便于审计解释；只有显式给出的可解析文件才填规则本体。
    """
    if not path:
        return RuleFile()
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        return RuleFile(source=str(file_path))
    try:
        data = yaml.safe_load(file_path.read_text("utf-8")) or {}
    except (yaml.YAMLError, OSError):
        return RuleFile(source=str(file_path))
    if not isinstance(data, dict):
        return RuleFile(source=str(file_path))

    prefixes = [str(x) for x in (data.get("path_prefixes") or []) if str(x).strip()]
    commands = [str(x) for x in (data.get("commands") or []) if str(x).strip()]

    amount_cap: float | None = None
    raw_cap = data.get("amount_cap")
    if raw_cap is not None:
        try:
            amount_cap = float(raw_cap)
        except (TypeError, ValueError):
            amount_cap = None

    rules = [
        PolicyRule.from_dict(item)
        for item in (data.get("auto_approve") or [])
        if isinstance(item, dict)
    ]
    return RuleFile(
        path_prefixes=prefixes,
        commands=commands,
        amount_cap=amount_cap,
        rules=rules,
        source=str(file_path),
    )

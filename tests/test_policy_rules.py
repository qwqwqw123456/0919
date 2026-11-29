"""独立预授权规则文件单测：路径前缀 / 命令白名单 / 金额上限 / 解耦加载。

验收口径：规则写在单独的 YAML 文件里，策略层只认文件路径；改规则不需要碰
agent.yaml。测试全程不读任何 agent.yaml，只构造临时规则文件。
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.policy_rules import RuleFile, load_rules_file
from doubao_agent.types import Risk, ToolCall, ToolSpec


def _rules_yaml(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "policy-rules.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def _authorize(policy: PermissionPolicy, spec: ToolSpec, call: ToolCall):
    return asyncio.run(policy.authorize(spec, call))


# ---------------- 解析 ----------------

def test_loads_three_rule_kinds_and_tool_rule(tmp_path):
    rules = load_rules_file(_rules_yaml(tmp_path, """
path_prefixes:
  - /home/user/agent-state/
commands:
  - ls
  - pwd
amount_cap: 100
auto_approve:
  - tool: send_message
    risk: L2
    arguments:
      target_id: self
    reason: 仅允许发送给本人
"""))
    assert rules.path_prefixes == ["/home/user/agent-state/"]
    assert rules.commands == ["ls", "pwd"]
    assert rules.amount_cap == 100.0
    assert len(rules.rules) == 1
    assert rules.rules[0].tool == "send_message"
    assert rules.rules[0].arguments == {"target_id": "self"}


def test_missing_file_returns_empty_rules(tmp_path):
    rules = load_rules_file(tmp_path / "nope.yaml")
    assert rules.path_prefixes == [] and rules.commands == []
    assert rules.amount_cap is None and rules.rules == []


def test_bad_yaml_falls_back_empty(tmp_path):
    p = _rules_yaml(tmp_path, "path_prefixes: [\n  - : :\n")
    rules = load_rules_file(p)
    assert rules.path_prefixes == [] and rules.source == str(p)


# ---------------- 匹配 ----------------

def test_path_prefix_hit():
    rf = RuleFile(path_prefixes=["/home/user/agent-state/"])
    assert rf.path_hit({"path": "/home/user/agent-state/runs/x.log"}) == "/home/user/agent-state/"
    assert rf.path_hit({"path": "/etc/passwd"}) is None


def test_command_whitelist_hit():
    rf = RuleFile(commands=["ls", "pwd"])
    assert rf.command_hit({"command": "ls -la /tmp"}) == "ls"
    assert rf.command_hit({"cmd": "pwd"}) == "pwd"
    assert rf.command_hit({"command": "cat /etc/passwd"}) is None


def test_amount_cap_within_or_over():
    rf = RuleFile(amount_cap=100)
    assert rf.within_cap({"amount": 50}) is True
    assert rf.within_cap({"amount": "120"}) is False
    assert rf.within_cap({"path": "/tmp/a"}) is True
    assert RuleFile(amount_cap=None).within_cap({"amount": 99999}) is True


# ---------------- 策略层接线 ----------------

def _shell_spec() -> ToolSpec:
    return ToolSpec(name="script.run_shell", description="本地 shell", risk=Risk.REVERSIBLE)


def test_path_prefix_preauthorizes_via_file(tmp_path):
    rules = load_rules_file(_rules_yaml(tmp_path, """
path_prefixes:
  - /home/user/agent-state/
"""))
    policy = PermissionPolicy("guarded", None, None, rules_file=rules)
    hit = _authorize(policy, _shell_spec(),
                     ToolCall(name="script.run_shell", arguments={"command": "cat runs/x", "path": "/home/user/agent-state/runs/x"}))
    assert hit.allowed is True and "rules file" in hit.reason


def test_command_whitelist_preauthorizes_via_file(tmp_path):
    rules = load_rules_file(_rules_yaml(tmp_path, "commands:\n  - ls\n"))
    policy = PermissionPolicy("manual", None, None, rules_file=rules)
    call = ToolCall(name="script.run_shell", arguments={"command": "ls -la /tmp"})
    decision = _authorize(policy, _shell_spec(), call)
    assert decision.allowed is True and "rules file" in decision.reason


def test_over_cap_command_is_not_preauthorized(tmp_path):
    rules = load_rules_file(_rules_yaml(tmp_path, "commands:\n  - ls\namount_cap: 100\n"))
    policy = PermissionPolicy("manual", None, None, rules_file=rules)
    call = ToolCall(name="script.run_shell", arguments={"command": "ls /tmp", "amount": 200})
    decision = _authorize(policy, _shell_spec(), call)
    assert "rules file" not in decision.reason
    assert decision.allowed is False


def test_file_tool_rule_matches_arguments(tmp_path):
    rules = load_rules_file(_rules_yaml(tmp_path, """
auto_approve:
  - tool: send_message
    risk: L2
    arguments:
      target_id: self
"""))
    policy = PermissionPolicy("manual", None, None, rules_file=rules)
    spec = ToolSpec(name="send_message", description="发消息", risk=Risk.IRREVERSIBLE)
    hit = _authorize(policy, spec, ToolCall(name="send_message", arguments={"target_id": "self"}))
    assert hit.allowed is True and "rules file" in hit.reason
    miss = _authorize(policy, spec, ToolCall(name="send_message", arguments={"target_id": "other"}))
    assert miss.allowed is False


# ---------------- 解耦：改文件即生效，不碰 agent.yaml ----------------

def test_reload_rules_file_changes_decision_without_config(tmp_path):
    rules_path = _rules_yaml(tmp_path, "commands:\n  - ls\n")
    policy = PermissionPolicy("manual", None, None, rules_file=load_rules_file(rules_path))
    call = ToolCall(name="script.run_shell", arguments={"command": "ls /tmp"})
    assert _authorize(policy, _shell_spec(), call).allowed is True

    # 只改规则文件：撤掉 ls 白名单；全程没有 agent.yaml 参与
    rules_path.write_text("commands: []\n", encoding="utf-8")
    policy2 = PermissionPolicy("manual", None, None, rules_file=load_rules_file(rules_path))
    again = _authorize(policy2, _shell_spec(), call)
    assert again.allowed is False and "rules file" not in again.reason


def test_legacy_config_rules_still_merge_with_file(tmp_path):
    rules = load_rules_file(_rules_yaml(tmp_path, "commands:\n  - pwd\n"))
    legacy = [{"tool": "send_message", "risk": "L2", "arguments": {"target_id": "self"}}]
    policy = PermissionPolicy("manual", None, legacy, rules_file=rules)
    msg_spec = ToolSpec(name="send_message", description="发消息", risk=Risk.IRREVERSIBLE)
    msg = _authorize(policy, msg_spec, ToolCall(name="send_message", arguments={"target_id": "self"}))
    assert msg.allowed is True and msg.reason.startswith("policy:")
    shell = _authorize(policy, _shell_spec(), ToolCall(name="script.run_shell", arguments={"command": "pwd"}))
    assert shell.allowed is True and "rules file" in shell.reason

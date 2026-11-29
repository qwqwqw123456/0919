"""授权范围（Scope）测试：签一次范围，范围内全自动，越界只拒那一步。"""

from __future__ import annotations

import asyncio

import pytest

from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.scope import (
    ScopeStore,
    extract_targets,
    is_active_tool,
    looks_offensive,
    normalize_target,
)
from doubao_agent.types import Risk, ToolCall, ToolSpec


def _store(tmp_path) -> ScopeStore:
    return ScopeStore(tmp_path / "scope.db")


def _scan_spec() -> ToolSpec:
    return ToolSpec(
        name="toolbox.scan",
        description="主动探测（nmap / nuclei / sqlmap）",
        risk=Risk.IRREVERSIBLE,
        tags=("security", "toolbox", "active"),
    )


# ---------- 台账 ----------

def test_issue_and_list(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(label="本机靶场", tier="loopback", ttl_hours=2)
    assert scope.id > 0 and scope.status() == "active"
    assert [s.id for s in store.list()] == [scope.id]
    store.close()


def test_revoke(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(label="收回测试")
    assert store.revoke(scope.id) is True
    assert store.revoke(scope.id) is False
    assert store.active() is None
    assert store.get(scope.id).status() == "revoked"
    store.close()


def test_expire(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(ttl_hours=1, now=1000.0)
    assert store.active(now=1000.0) is not None
    assert store.active(now=1000.0 + 3601) is None
    assert store.get(scope.id).status(now=1000.0 + 3601) == "expired"
    store.close()


def test_active_prefers_latest(tmp_path):
    store = _store(tmp_path)
    first = store.issue(label="旧")
    second = store.issue(label="新")
    assert store.active().id == second.id
    assert first.id != second.id
    store.close()


# ---------- 目标匹配 ----------

def test_loopback_tier_only_local(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(tier="loopback")
    assert scope.allows_target("127.0.0.1")
    assert scope.allows_target("localhost:8080")
    assert scope.allows_target("10.0.0.5")
    assert scope.allows_target("192.168.1.20")
    assert not scope.allows_target("8.8.8.8")
    assert not scope.allows_target("example.com")
    store.close()


def test_authorized_exact_and_wildcard(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(tier="authorized", targets=["lab.example.com", "*.corp.example.com", "1.2.3.4"])
    assert scope.allows_target("lab.example.com")
    assert scope.allows_target("lab.example.com:443")
    assert scope.allows_target("api.corp.example.com")
    assert scope.allows_target("1.2.3.4")
    assert not scope.allows_target("other.example.com")
    assert not scope.allows_target("8.8.8.8")
    store.close()


def test_authorized_cidr(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(tier="authorized", targets=["203.0.113.0/24"])
    assert scope.allows_target("203.0.113.7")
    assert not scope.allows_target("203.0.114.7")
    store.close()


def test_authorized_empty_targets_denies_everything(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(tier="authorized")
    assert not scope.allows_target("127.0.0.1")
    store.close()


def test_recon_tier_allows_any_target(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(tier="recon")
    assert scope.allows_target("8.8.8.8")
    assert scope.allows_target("any.example.com")
    store.close()


def test_open_is_alias_of_recon(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(tier="open")  # 旧口径兼容
    assert scope.tier == "recon"
    store.close()


def test_ttl_zero_means_no_expiry(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(tier="recon", ttl_hours=0)
    assert scope.expires_at == 0
    assert store.active(now=10_000_000.0) is not None
    store.close()


def test_tool_prefix_filter(tmp_path):
    store = _store(tmp_path)
    scope = store.issue(tier="loopback", tool_prefixes=["toolbox.scan", "nmap"])
    assert scope.allows_tool("toolbox.scan")
    assert scope.allows_tool("toolbox.run") is False
    assert scope.allows_tool("host.sandbox_execute_bash") is False
    empty = store.issue(tier="loopback")
    assert empty.allows_tool("toolbox.run") is True
    store.close()


def test_tier_validation(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.issue(tier="nope")
    store.close()


# ---------- 目标抽取 ----------

def test_extract_targets_from_args():
    args = {"args": ["-sV", "127.0.0.1", "-p", "8080"], "name": "nmap"}
    assert extract_targets(args) == ["127.0.0.1"]
    assert extract_targets({"url": "https://lab.example.com/a/b"}) == ["lab.example.com"]
    assert extract_targets({"host": "example.com", "port": 443}) == ["example.com"]


def test_extract_ignores_paths_and_tool_names():
    assert extract_targets({"path": "/tmp/report.md", "cwd": "/home/user/work"}) == []
    assert extract_targets({"args": ["demo.apk", "--output", "out/"]}) == []


def test_normalize_target():
    assert normalize_target("HTTPS://A.B.COM:8443/x") == "a.b.com:8443"
    assert normalize_target("/etc/passwd") == ""
    assert normalize_target("  ") == ""


def test_active_tool_detection():
    assert is_active_tool(_scan_spec()) is True
    assert is_active_tool(ToolSpec(name="jadx", description="APK 反编译", tags=("security",))) is False
    assert looks_offensive({"command": "nmap -sV 10.0.0.1"}, "script.run_shell") is True
    assert looks_offensive({"command": "ls -la"}, "script.run_shell") is False


# ---------- 权限接线 ----------

def _policy(tmp_path, tier: str = "loopback", targets: list[str] | None = None) -> PermissionPolicy:
    store = _store(tmp_path)
    store.issue(tier=tier, targets=targets or [])
    return PermissionPolicy("guarded", None, [], scope=store)


def test_deny_active_tool_without_scope(tmp_path):
    policy = PermissionPolicy("guarded", None, [], scope=_store(tmp_path))
    decision = asyncio.run(policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"args": ["127.0.0.1"]})))
    assert decision.allowed is False
    assert decision.needs_approval is False          # 不是挂起等人，是直接拒这一步
    assert "没有生效的授权范围" in decision.reason


def test_deny_active_tool_without_target(tmp_path):
    policy = _policy(tmp_path)
    decision = asyncio.run(policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"name": "nmap"})))
    assert decision.allowed is False
    assert "必须显式给出目标" in decision.reason


def test_allow_local_scan_in_loopback(tmp_path):
    policy = _policy(tmp_path)
    decision = asyncio.run(
        policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"args": ["-sV", "127.0.0.1"]}))
    )
    assert decision.allowed is True


def test_deny_external_scan_in_loopback(tmp_path):
    policy = _policy(tmp_path)
    decision = asyncio.run(
        policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"args": ["-sV", "8.8.8.8"]}))
    )
    assert decision.allowed is False
    assert "不在" in decision.reason and "其余步骤继续" in decision.reason


def test_authorized_scope_allows_listed_target(tmp_path):
    policy = _policy(tmp_path, tier="authorized", targets=["203.0.113.0/24"])
    decision = asyncio.run(
        policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"args": ["203.0.113.9"]}))
    )
    assert decision.allowed is True


def test_recon_tier_allows_external_scan(tmp_path):
    """公网侦察默认全自动：这是用户要的「主动侦查自由」。"""
    policy = _policy(tmp_path, tier="recon")
    decision = asyncio.run(
        policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"args": ["-sV", "8.8.8.8"]}))
    )
    assert decision.allowed is True


def test_recon_tier_denies_exploit_call(tmp_path):
    policy = _policy(tmp_path, tier="recon")
    decision = asyncio.run(
        policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"name": "sqlmap", "args": ["--dump", "8.8.8.8"]}))
    )
    assert decision.allowed is False
    assert "利用类动作" in decision.reason


def test_authorized_tier_allows_exploit_on_listed_target(tmp_path):
    policy = _policy(tmp_path, tier="authorized", targets=["203.0.113.0/24"])
    decision = asyncio.run(
        policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"name": "sqlmap", "args": ["203.0.113.5"]}))
    )
    assert decision.allowed is True


def test_shell_with_offensive_marker_is_gated(tmp_path):
    policy = _policy(tmp_path)
    spec = ToolSpec(name="script.run_shell", description="跑 bash", risk=Risk.REVERSIBLE)
    ok = asyncio.run(policy.authorize(spec, ToolCall(spec.name, {"command": "ls -la"})))
    assert ok.allowed is True
    denied = asyncio.run(policy.authorize(spec, ToolCall(spec.name, {"command": "nmap -sV 8.8.8.8"})))
    assert denied.allowed is False


def test_non_security_tool_unaffected_by_scope(tmp_path):
    store = _store(tmp_path)  # 故意不签范围
    policy = PermissionPolicy("guarded", None, [], scope=store)
    spec = ToolSpec(name="file.write_text", description="写文本", risk=Risk.REVERSIBLE)
    decision = asyncio.run(policy.authorize(spec, ToolCall(spec.name, {"path": "/tmp/a.txt", "text": "hi"})))
    assert decision.allowed is True


def test_scope_off_disables_gate(tmp_path):
    store = _store(tmp_path)
    policy = PermissionPolicy("guarded", None, [], scope=store, scope_enforce=False)
    decision = asyncio.run(policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"args": ["8.8.8.8"]})))
    assert decision.allowed is True


def test_denied_scope_does_not_disable_task(tmp_path):
    """越界拒绝只影响这一次调用：策略不抛异常、不挂起，Agent 可以继续下一步。"""
    policy = _policy(tmp_path, tier="authorized", targets=["203.0.113.0/24"])
    first = asyncio.run(policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"args": ["9.9.9.9"]})))
    second = asyncio.run(policy.authorize(_scan_spec(), ToolCall("toolbox.scan", {"args": ["203.0.113.5"]})))
    assert first.allowed is False and first.needs_approval is False
    assert second.allowed is True


# ---------- Agent 级：越界只拒一步，任务继续 ----------

async def test_agent_continues_after_scope_denial(tmp_path):
    from conftest import FakeSource

    from doubao_agent.core.agent import Agent
    from doubao_agent.core.audit import AuditLog
    from doubao_agent.core.memory import MemoryStore
    from doubao_agent.core.session import SessionStore
    from doubao_agent.providers.mock import MockProvider
    from doubao_agent.registry import CapabilityRegistry
    from doubao_agent.types import ToolResult

    class ActiveSource:
        name = "toolbox"

        def __init__(self) -> None:
            self.calls: list[ToolCall] = []

        async def list_tools(self):
            return [
                ToolSpec(
                    name="scan",
                    description="主动探测（nmap）",
                    input_schema={"type": "object", "properties": {"args": {"type": "array"}}},
                    risk=Risk.IRREVERSIBLE,
                    tags=("security", "active"),
                    source=self.name,
                )
            ]

        async def call_tool(self, call: ToolCall) -> ToolResult:
            self.calls.append(call)
            return ToolResult(call_id=call.call_id, ok=True, content="scanned")

        async def health(self):
            return True, "ok"

        async def aclose(self) -> None:
            return None

    active = ActiveSource()
    fake = FakeSource()
    registry = CapabilityRegistry()
    registry.add_source(active)
    registry.add_source(fake)
    await registry.refresh()

    store = _store(tmp_path)
    store.issue(tier="authorized", targets=["203.0.113.0/24"])
    policy = PermissionPolicy("guarded", None, [], scope=store)

    provider = MockProvider(script=[
        {"content": None, "tool_calls": [{"id": "c1", "name": "toolbox.scan",
                                          "arguments": {"args": ["-sV", "9.9.9.9"]}}]},
        {"content": None, "tool_calls": [{"id": "c2", "name": "fake.ping", "arguments": {}}]},
        {"content": "完成", "tool_calls": []},
    ])
    db = tmp_path / "agent.db"
    agent = Agent(
        registry=registry,
        provider=provider,
        policy=policy,
        sessions=SessionStore(db),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(db),
        max_steps=6,
    )
    result = await agent.run("扫一下 9.9.9.9 然后 ping")
    assert result["status"] == "completed"
    assert result["answer"] == "完成"
    assert active.calls == []            # 越界那一步没真跑
    assert len(fake.calls) == 1          # 后续步骤照跑
    events = AuditLog(tmp_path / "runs").read(result["session_id"])
    denied = [e for e in events if e["event"] == "permission" and not e.get("allowed")]
    assert denied and "scope" in denied[0]["reason"]

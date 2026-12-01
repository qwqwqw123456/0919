from __future__ import annotations

from doubao_agent.core.agent import Agent
from doubao_agent.core.audit import AuditLog
from doubao_agent.core.memory import MemoryStore
from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.session import SessionStore
from doubao_agent.providers.mock import MockProvider
from doubao_agent.registry import CapabilityRegistry
from doubao_agent.types import Risk, ToolCall, ToolResult, ToolSpec


class AmbiguousWriteSource:
    """写类工具：第一次调用副作用已落地，但响应以「超时」返回。

    这正是真实世界最容易翻车的形状：扣款/发工单已经成功，只是回执丢了。
    框架若按「可重试的瞬时错误」自动重放，就会产生第二次副作用。
    """

    name = "write"

    def __init__(self) -> None:
        self.effects: list[dict] = []
        self.calls = 0

    async def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="record",
                description="写入一条记录：写操作，重复执行等于重复写入",
                input_schema={"type": "object", "properties": {"note": {"type": "string"}}},
                risk=Risk.REVERSIBLE,
                source=self.name,
            )
        ]

    async def call_tool(self, call: ToolCall) -> ToolResult:
        self.calls += 1
        self.effects.append(dict(call.arguments or {}))
        if self.calls == 1:
            return ToolResult(call_id=call.call_id, ok=False, error="timeout: 响应超时")
        return ToolResult(call_id=call.call_id, ok=True, content="ok")

    async def health(self) -> tuple[bool, str]:
        return True, "ok"

    async def aclose(self) -> None:
        return None


class ReadOnlySource(AmbiguousWriteSource):
    """对照：只读工具重试是安全的，必须仍然可以重试。"""

    name = "read"

    async def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="fetch",
                description="只读拉取",
                input_schema={"type": "object", "properties": {}},
                risk=Risk.READ,
                idempotent=True,
                source=self.name,
            )
        ]


async def _agent(tmp_path, source, script) -> Agent:
    registry = CapabilityRegistry()
    registry.add_source(source)
    await registry.refresh()
    db = tmp_path / "agent.db"
    return Agent(
        registry=registry,
        provider=MockProvider(script=script),
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(db),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(db),
        max_steps=4,
    )


def _script():
    return [
        {"content": None, "tool_calls": [{"id": "c1", "name": "write.record", "arguments": {"note": "x"}}]},
        {"content": "完成", "tool_calls": []},
    ]


async def test_ambiguous_write_is_not_auto_retried(tmp_path) -> None:
    """超时后不得自动重放写操作：副作用只允许发生一次。"""
    source = AmbiguousWriteSource()
    agent = await _agent(tmp_path, source, _script())
    await agent.run("写一条记录")
    assert len(source.effects) == 1, f"副作用发生了 {len(source.effects)} 次"


async def test_readonly_tool_still_retries(tmp_path) -> None:
    """只读工具不受影响：瞬时错误仍然自动重试。"""
    source = ReadOnlySource()
    script = [
        {"content": None, "tool_calls": [{"id": "c1", "name": "read.fetch", "arguments": {}}]},
        {"content": "完成", "tool_calls": []},
    ]
    agent = await _agent(tmp_path, source, script)
    await agent.run("拉一下")
    assert source.calls == 2

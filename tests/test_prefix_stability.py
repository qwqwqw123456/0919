from __future__ import annotations

import json

from doubao_agent.core.agent import SYSTEM_PROMPT, Agent
from doubao_agent.core.audit import AuditLog
from doubao_agent.core.memory import MemoryStore
from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.session import SessionStore
from doubao_agent.registry import CapabilityRegistry


class Capture:
    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    async def complete(self, messages, tools):
        self.calls.append([dict(m) for m in messages])
        return {"content": "好", "tool_calls": []}

    async def aclose(self) -> None:
        return None


async def _run_once(tmp_path, provider, memory, task: str) -> None:
    agent = Agent(
        registry=CapabilityRegistry(),
        provider=provider,
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(tmp_path / "agent.db"),
        audit=AuditLog(tmp_path / "runs"),
        memory=memory,
        max_steps=1,
    )
    await agent.run(task)


async def test_static_prefix_byte_identical_across_sessions(tmp_path) -> None:
    """不同任务、不同时间：第一条 system 必须逐字节一致，否则跨会话缓存全废。"""
    memory = MemoryStore(tmp_path / "agent.db")
    memory.remember("回答尽量用表格", kind="preference")
    provider = Capture()

    await _run_once(tmp_path, provider, memory, "统计季度销售额")
    await _run_once(tmp_path, provider, memory, "把日志按小时归类")

    first, second = provider.calls[0][0], provider.calls[1][0]
    assert first["content"] == SYSTEM_PROMPT
    assert second["content"] == SYSTEM_PROMPT
    assert json.dumps(first, ensure_ascii=False) == json.dumps(second, ensure_ascii=False)
    assert first["role"] == "system"


async def test_dynamic_section_is_separate_message(tmp_path) -> None:
    """画像/偏好/召回另起一条，不混进稳定前缀。"""
    memory = MemoryStore(tmp_path / "agent.db")
    memory.remember("回答尽量用表格", kind="preference")
    provider = Capture()

    await _run_once(tmp_path, provider, memory, "整理数据")

    messages = provider.calls[0]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["role"] == "system"
    assert "回答尽量用表格" in messages[1]["content"]
    assert "回答尽量用表格" not in messages[0]["content"]
    assert messages[2]["role"] == "user"

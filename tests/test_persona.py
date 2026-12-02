from __future__ import annotations

from conftest import FakeSource, _registry

from doubao_agent.config import load_config
from doubao_agent.core.agent import Agent
from doubao_agent.core.audit import AuditLog
from doubao_agent.core.memory import MemoryStore
from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.session import SessionStore
from doubao_agent.providers.mock import MockProvider


def test_persona_file_loaded(tmp_path) -> None:
    """人设文件按配置目录解析，读不到就回退空串，不拖垮启动。"""
    (tmp_path / "p.md").write_text("【身份】资深全栈",
                                    encoding="utf-8")
    (tmp_path / "agent.yaml").write_text("persona_file: p.md\n", encoding="utf-8")
    cfg = load_config(tmp_path / "agent.yaml")
    assert cfg.persona == "【身份】资深全栈"

    (tmp_path / "agent.yaml").write_text("persona_file: missing.md\n", encoding="utf-8")
    assert load_config(tmp_path / "agent.yaml").persona == ""


async def test_persona_injected_into_system_prompt(tmp_path) -> None:
    """人设必须进系统提示的附加段，并排在运行目录之后、任务上下文之前。"""
    registry = await _registry(FakeSource())
    agent = Agent(
        registry=registry,
        provider=MockProvider(script=[]),
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(tmp_path / "a.db"),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(tmp_path / "a.db"),
        persona="【身份】资深全栈工程师",
    )
    text = agent._system_prompt_for("任意任务")
    assert "【身份】资深全栈工程师" in text
    # 静态段保持不动：人设只出现在其后
    assert text.startswith("你是运行在豆包云电脑上的通用 AI Agent")

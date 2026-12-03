from __future__ import annotations

import json

from conftest import FakeSource, _registry

from doubao_agent.core.agent import Agent
from doubao_agent.core.audit import AuditLog
from doubao_agent.core.memory import MemoryStore
from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.session import SessionStore
from doubao_agent.providers.mock import MockProvider
from doubao_agent.registry import CapabilityRegistry


class PlanProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0

    async def complete(self, messages, tools):
        self.calls += 1
        return {"content": self.content, "tool_calls": []}

    async def aclose(self) -> None:
        return None


def test_parse_plan_accepts_fenced_json_and_rejects_noise() -> None:
    from doubao_agent.core.planner import parse_plan

    plan = parse_plan('```json\n{"mode":"tools","steps":[{"tool":"a.b","arguments":{"x":1}}]}\n```')
    assert plan is not None
    assert plan.mode == "tools"
    assert plan.steps[0]["tool"] == "a.b"

    assert parse_plan("抱歉，我无法完成") is None
    assert parse_plan('{"mode":"script"}') is None


async def test_entry_planning_executes_script_with_single_model_call(tmp_path) -> None:
    from doubao_agent.core.planner import Planner
    from doubao_agent.sources.script import ScriptSource

    registry = CapabilityRegistry()
    registry.add_source(ScriptSource(tmp_path))
    await registry.refresh()

    provider = PlanProvider(
        json.dumps({"mode": "script", "language": "python", "code": "print(6 * 7)"})
    )
    db = tmp_path / "agent.db"
    agent = Agent(
        registry=registry,
        provider=provider,
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(db),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(db),
        max_steps=4,
        planner=Planner(provider),
    )

    result = await agent.run("先算一下 6 乘 7，然后把结果整理成一句话给我")
    # 入口规划只对多步任务触发，短问答走主循环（见 test_stream 的 _needs_plan 用例）

    assert result["status"] == "completed"
    assert "42" in result["answer"]
    assert result["planned"] is True
    assert provider.calls == 1


async def test_invalid_plan_falls_back_to_normal_loop(tmp_path) -> None:
    from doubao_agent.core.planner import Planner

    registry = await _registry(FakeSource())
    provider = MockProvider(
        script=[
            {"content": "我先想一想（不是 JSON）", "tool_calls": []},
            {"content": "完成", "tool_calls": []},
        ]
    )
    db = tmp_path / "agent.db"
    agent = Agent(
        registry=registry,
        provider=provider,
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(db),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(db),
        max_steps=4,
        planner=Planner(provider),
    )

    result = await agent.run("随便看看")
    assert result["status"] == "completed"
    assert result.get("planned") is None


def test_validate_plan_catches_bad_scripts_and_tools() -> None:
    """执行前就知道计划会失败，别等跑完烧钱。"""
    from doubao_agent.core.planner import Plan, validate_plan
    from conftest import FakeSource, _registry

    import asyncio

    async def build():
        return await _registry(FakeSource())

    registry = asyncio.run(build())
    tools = registry.list_tools()

    bad_syntax = Plan(mode="script", code="print('oops'")
    assert validate_plan(bad_syntax, tools)
    unbounded = Plan(mode="script", code="import subprocess\nsubprocess.run(['du','-a','/'])")
    assert validate_plan(unbounded, tools)
    dangerous = Plan(mode="script", code="import os\nos.system('rm -rf /')")
    assert validate_plan(dangerous, tools)
    unknown_tool = Plan(mode="tools", steps=[{"tool": "no.such_tool", "arguments": {}}])
    assert validate_plan(unknown_tool, tools)
    good = Plan(mode="script", code="print(6 * 7)")
    assert validate_plan(good, tools) is None


def test_agent_refuses_writable_recipe(tmp_path):
    """含写操作（非 L0）工具的配方不自动重放，必须回落正常流程。"""
    import asyncio

    from conftest import FakeSource, _registry
    from doubao_agent.core.agent import Agent
    from doubao_agent.core.audit import AuditLog
    from doubao_agent.core.memory import MemoryStore
    from doubao_agent.core.permissions import PermissionPolicy
    from doubao_agent.core.recipe import RecipeStore
    from doubao_agent.core.session import SessionStore
    from doubao_agent.providers.mock import MockProvider

    calls = []

    class SpyProvider(MockProvider):
        async def complete(self, messages, tools):  # type: ignore[override]
            calls.append(1)
            return await super().complete(messages, tools)

    async def build():
        registry = await _registry(FakeSource())
        db = tmp_path / "agent.db"
        recipes = RecipeStore(db)
        recipes.save(
            "看一下磁盘占用，找出最大的目录",
            [{"tool": "host.sandbox_execute_bash", "arguments": {"cmd": "ls /home > /tmp/x"}}],
        )
        agent = Agent(
            registry=registry,
            provider=SpyProvider(),
            policy=PermissionPolicy("auto"),
            sessions=SessionStore(db),
            audit=AuditLog(tmp_path / "runs"),
            memory=MemoryStore(db),
            recipes=recipes,
            max_steps=2,
        )
        return agent, recipes

    agent, recipes = asyncio.run(build())
    asyncio.run(agent.run("看一下磁盘占用，找出最大的目录"))
    assert calls, "写操作配方不该被重放，应回落模型"
    assert recipes.find("看一下磁盘占用，找出最大的目录", allowed=agent._recipe_replayable) is None


def test_agent_reuses_recipe_without_model(tmp_path):
    """配方命中时零模型调用直接重放，并记一次复用。"""
    import json
    import asyncio

    from conftest import FakeSource, _registry
    from doubao_agent.core.agent import Agent
    from doubao_agent.core.audit import AuditLog
    from doubao_agent.core.memory import MemoryStore
    from doubao_agent.core.permissions import PermissionPolicy
    from doubao_agent.core.recipe import RecipeStore
    from doubao_agent.core.session import SessionStore
    from doubao_agent.providers.mock import MockProvider

    class FailProvider(MockProvider):
        async def complete(self, messages, tools):  # type: ignore[override]
            raise AssertionError("命中配方时不该调用模型")

    async def build():
        registry = await _registry(FakeSource())
        db = tmp_path / "agent.db"
        recipes = RecipeStore(db)
        recipes.save("看一下磁盘占用，找出最大的目录", [{"tool": "fake.ping", "arguments": {}}])
        agent = Agent(
            registry=registry,
            provider=FailProvider(),
            policy=PermissionPolicy("auto"),
            sessions=SessionStore(db),
            audit=AuditLog(tmp_path / "runs"),
            memory=MemoryStore(db),
            recipes=recipes,
            max_steps=2,
        )
        return agent, recipes

    agent, recipes = asyncio.run(build())
    result = asyncio.run(agent.run("看一下磁盘占用，找出最大的目录"))
    assert result["status"] == "completed"
    assert recipes.find("看一下磁盘占用，找出最大的目录")["uses"] >= 1


async def test_script_plan_without_artifact_falls_back_to_real_work(tmp_path) -> None:
    """规划给的是"只检查文件存在"的脚本：退出码 0 不算完成，必须回落主循环把产物真写出来。"""
    from doubao_agent.core.planner import Planner
    from doubao_agent.sources.script import ScriptSource

    target = tmp_path / "out.py"
    registry = CapabilityRegistry()
    registry.add_source(ScriptSource(tmp_path))
    await registry.refresh()

    plan_json = json.dumps(
        {
            "mode": "script",
            "language": "python",
            "code": f"import os\nprint('exists:', os.path.exists({str(target)!r}))",
        }
    )
    write_code = f"open({str(target)!r}, 'w').write('def f():\\n    return 1\\n')"
    provider = MockProvider(
        script=[
            {"content": plan_json, "tool_calls": []},
            {
                "content": None,
                "tool_calls": [
                    {"id": "c1", "name": "script.run_python", "arguments": {"code": write_code}}
                ],
            },
            {"content": "已写入", "tool_calls": []},
        ]
    )
    db = tmp_path / "agent.db"
    agent = Agent(
        registry=registry,
        provider=provider,
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(db),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(db),
        max_steps=6,
        planner=Planner(provider),
    )

    result = await agent.run(f"在 {target} 写一个函数 f() 返回 1，并保存起来")
    assert result["status"] == "completed"
    assert target.is_file() and target.stat().st_size > 0
    # 规划被判"没落盘"，失败证据回灌主循环，而不是当结论交出去
    events = AuditLog(tmp_path / "runs").read(result["session_id"])
    assert any(e["event"] == "deliverable_missing" for e in events)
    transcript = SessionStore(db).messages(result["session_id"])
    assert any("没有通过验收" in str(m.get("content") or "") for m in transcript)
    assert any(e["event"] == "plan_retry" for e in events)


def test_plan_intent_only_is_not_an_answer():
    """实测事故：模型只回 `[计划] 调用 toolbox.probe`（12 token、0 次调用）被判 completed。"""
    from doubao_agent.core.agent import plan_intent_only

    assert plan_intent_only("[计划] 调用 toolbox.probe")
    assert plan_intent_only("  [计划] 调用 script.run_shell  ")
    # 真结论不能被误伤
    assert not plan_intent_only("[stdout] 1024\n\n已生成 /tmp/a.pdf，共 3 页。")
    assert not plan_intent_only("完成了。" + "这是一份很长的结论说明" * 5)
    assert not plan_intent_only("")


def test_planner_swallows_provider_failure_and_timeout():
    """规划失败只该回落单循环，不该让整个 run 抛 ReadTimeout 变 failed（实测 42s 崩、零消息）。"""
    import asyncio

    from doubao_agent.core.planner import Planner

    class Boom:
        async def complete(self, messages, tools):
            raise TimeoutError("read timeout")

    p = Planner(Boom(), timeout=1.0)
    assert asyncio.run(p.plan("随便一个任务", [])) is None
    assert "超时" in (p.last_error or "")

    class Slow:
        async def complete(self, messages, tools):
            await asyncio.sleep(5)
            return {"content": "{}"}

    p2 = Planner(Slow(), timeout=0.05)
    assert asyncio.run(p2.plan("慢任务", [])) is None

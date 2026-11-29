from __future__ import annotations

import argparse


def _cfg(tmp_path):
    from doubao_agent.config import Config

    return Config(
        workspace=tmp_path,
        runs_dir=tmp_path / "runs",
        db_path=tmp_path / "agent.db",
        skills_dir=tmp_path / "skills",
        scheduler_enabled=False,
    )


def test_autonomy_gate_config_parses(tmp_path) -> None:
    from doubao_agent.config import load_config

    cfg_file = tmp_path / "agent.yaml"
    cfg_file.write_text("autonomy_max_calls: 40\nautonomy_max_tokens: 200000\nautonomy_slim_tools: false\n", "utf-8")
    cfg = load_config(cfg_file)
    assert cfg.autonomy_max_calls == 40
    assert cfg.autonomy_max_tokens == 200_000
    assert cfg.autonomy_slim_tools is False


def test_spawn_agent_accepts_usage_meter(tmp_path) -> None:
    import asyncio

    from doubao_agent.core.usage import UsageMeter
    from doubao_agent.runtime import Runtime

    cfg = _cfg(tmp_path)
    cfg.model = {"provider": "mock"}

    async def _run():
        rt = await Runtime.build(cfg)
        try:
            meter = UsageMeter(max_calls=3, max_tokens=1000)
            agent = rt.spawn_agent(usage=meter)
            assert agent.usage is meter
            assert rt.spawn_agent().usage is not meter
        finally:
            await rt.aclose()

    asyncio.run(_run())


class _FakeRuntime:
    def __init__(self, cfg):
        self.config = cfg
        self.seen: dict = {}

    async def start_run(self, task, session_id=None, on_event=None, images=None, **kw):
        self.seen = {"task": task, **kw}
        return {"status": "completed", "answer": "ok", "session_id": "s1"}


async def _tick(runtime, tmp_path, **cfg_over):
    from doubao_agent.core.autonomy import GoalStore
    from doubao_agent.cli import _autonomy_command

    store = GoalStore(runtime.config.db_path)
    goal = store.add("演示目标", detail="x", priority=3, source="user")
    store.add_step(goal["id"], "第一步：写代码")
    store.close()

    args = argparse.Namespace(
        action="tick", execute=True, args=[], detail=None, priority=3, source=None,
        status=None, acceptance=None, verdict=None, summary=None, session=None,
        max_calls=None, max_tokens=None,
    )
    code = await _autonomy_command(runtime, args)
    return code


def test_tick_passes_budget_meter(tmp_path, capsys) -> None:
    from doubao_agent.core.usage import UsageMeter

    cfg = _cfg(tmp_path)
    cfg.autonomy_max_calls = 40
    cfg.autonomy_max_tokens = 200_000
    runtime = _FakeRuntime(cfg)

    import asyncio

    code = asyncio.run(_tick(runtime, tmp_path))
    assert code == 0
    meter = runtime.seen.get("usage")
    assert isinstance(meter, UsageMeter)
    assert meter.max_calls == 40
    assert meter.max_tokens == 200_000
    out = capsys.readouterr().out
    assert "闸：单轮上限 40 次 / 200000 token" in out


def test_budget_stop_does_not_block_goal(tmp_path) -> None:
    from doubao_agent.core.autonomy import GoalStore

    store = GoalStore(tmp_path / "a.db")
    try:
        goal = store.add("演示目标", priority=3)
        step = store.add_step(goal["id"], "第一步")
        # 连续两次触顶也不该被当成无进展卡死
        for _ in range(3):
            updated = store.record(goal["id"], "budget_stop", summary="调用预算已用尽", step_id=step["id"])
        assert updated["status"] == "active"
        assert updated["stall_count"] == 0
        # 步骤没有被判失败，仍可继续推进
        row = store.steps(goal["id"])[0]
        assert row["status"] in ("pending", "running")
    finally:
        store.close()


def test_mcp_prefix_filter_keeps_only_incremental_tools():
    """宿主 MCP 只挂白名单前缀，跳过与本地重复的 sandbox_*。"""
    from types import SimpleNamespace

    from doubao_agent.config import MCPServerConfig
    from doubao_agent.sources.mcp import MCPSource

    class _Session:
        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(name="browser_gui_screenshot", description="截图", inputSchema={}),
                    SimpleNamespace(name="sandbox_execute_bash", description="跑命令", inputSchema={}),
                ]
            )

    source = MCPSource(MCPServerConfig(name="host", tool_prefixes=["browser_"]))

    async def fake_ensure():
        return _Session()

    source._ensure = fake_ensure  # type: ignore[assignment]
    specs = __import__("asyncio").run(source.list_tools())
    assert [s.name for s in specs] == ["browser_gui_screenshot"]


def test_autonomy_mcp_prefixes_default_browser_only():
    from doubao_agent.config import Config

    assert Config().autonomy_mcp_prefixes == ["browser_"]

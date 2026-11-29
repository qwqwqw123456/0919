from __future__ import annotations

import asyncio


def _cfg(tmp_path, **over):
    from doubao_agent.config import Config

    base = dict(
        workspace=tmp_path,
        runs_dir=tmp_path / "runs",
        db_path=tmp_path / "agent.db",
        skills_dir=tmp_path / "skills",
        scheduler_enabled=False,
        planning_enabled=False,
        model={
            "provider": "mock",
            "script": [
                {"content": None, "tool_calls": [{"id": "c1", "name": "fs.ls", "arguments": {"path": "."}}]},
                {"content": "完成", "tool_calls": []},
            ],
        },
    )
    base.update(over)
    return Config(**base)


def test_budget_stops_run_without_pipeline_escalation(tmp_path) -> None:
    from doubao_agent.core.usage import UsageMeter
    from doubao_agent.runtime import Runtime

    cfg = _cfg(tmp_path, pipeline_enabled=True, pipeline_only_risk=False)

    async def _run():
        rt = await Runtime.build(cfg)
        try:
            meter = UsageMeter(max_calls=1)
            result = await rt.start_run("数一下目录", usage=meter)
            assert result["status"] != "completed"
            assert "预算" in result["answer"]
            assert meter.calls == 1
        finally:
            await rt.aclose()

    asyncio.run(_run())


def test_pipeline_returns_none_when_budget_exhausted(tmp_path) -> None:
    from doubao_agent.core.usage import UsageMeter
    from doubao_agent.runtime import Runtime

    cfg = _cfg(tmp_path, pipeline_enabled=True, pipeline_only_risk=False)

    async def _run():
        rt = await Runtime.build(cfg)
        try:
            agent = rt.spawn_agent(usage=UsageMeter(max_calls=1))
            agent.usage.calls = 1  # 已跑过一次，闸到顶
            assert await agent.pipeline.run("随便聊聊") is None
        finally:
            await rt.aclose()

    asyncio.run(_run())

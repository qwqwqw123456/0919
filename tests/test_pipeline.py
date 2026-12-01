from __future__ import annotations

from conftest import FakeSource, _registry

from doubao_agent.core.agent import Agent
from doubao_agent.core.audit import AuditLog
from doubao_agent.core.memory import MemoryStore
from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.pipeline import Pipeline, _parse_json
from doubao_agent.core.session import SessionStore
from doubao_agent.providers.mock import MockProvider

# 两条验收标准：确保不会走"单步 + 无工具 + 标准极简"的降级出口
PLAN = (
    '{"goal":"算 2+2","criteria":["结果是 4","结论里写明 4"],'
    '"steps":[{"id":"s1","objective":"只计算 2+2 的值"}]}'
)


def _reply(content: str) -> dict:
    return {"content": content, "tool_calls": []}


async def _agent(tmp_path, script: list[dict], **pipeline_kwargs) -> Agent:
    registry = await _registry(FakeSource())
    agent = Agent(
        registry=registry,
        provider=MockProvider(script=script),
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(tmp_path / "agent.db"),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(tmp_path / "agent.db"),
        max_steps=6,
        pipeline_only_risk=False,
    )
    agent.pipeline = Pipeline(agent, **pipeline_kwargs)
    return agent


def test_parse_json_tolerates_code_fence() -> None:
    assert _parse_json('```json\n{"pass": true}\n```') == {"pass": True}
    assert _parse_json("这不是 JSON") is None


async def test_pipeline_runs_atom_then_verifies(tmp_path) -> None:
    agent = await _agent(
        tmp_path,
        [_reply(PLAN), _reply("STEP_DONE: 4"), _reply('{"pass": true, "issues": []}')],
    )

    result = await agent.run("先算 2+2，然后核对结果并给结论")

    assert result["status"] == "completed"
    assert result["pipeline"]["verified"] is True
    assert result["pipeline"]["atoms"] == 1
    assert "核验：通过" in result["answer"]


async def test_pipeline_repairs_once_then_passes(tmp_path) -> None:
    agent = await _agent(
        tmp_path,
        [
            _reply(PLAN),
            _reply("STEP_DONE: 3"),
            _reply('{"pass": false, "issues": ["s1 结果错误：应为 4"]}'),
            _reply("STEP_DONE: 4"),
            _reply('{"pass": true, "issues": []}'),
        ],
    )

    result = await agent.run("先算 2+2，然后核对结果并给结论")

    assert result["status"] == "completed"
    assert result["pipeline"]["verified"] is True
    assert result["pipeline"]["atoms"] == 2  # 原步骤 + 一次修复


async def test_pipeline_reports_incomplete_when_verification_fails(tmp_path) -> None:
    agent = await _agent(
        tmp_path,
        [
            _reply(PLAN),
            _reply("STEP_DONE: 5"),
            _reply('{"pass": false, "issues": ["答案是 5，与 4 不符"]}'),
            _reply("STEP_DONE: 5"),
            _reply('{"pass": false, "issues": ["仍然是 5"]}'),
        ],
        repair_rounds=1,
    )

    result = await agent.run("先算 2+2，然后核对结果并给结论")

    assert result["status"] == "incomplete"  # 不许把没通过核验的结果标成完成
    assert result["pipeline"]["issues"] == ["仍然是 5"]
    assert "核验：未通过" in result["answer"]


async def test_invalid_plan_falls_back_to_react_loop(tmp_path) -> None:
    agent = await _agent(tmp_path, [_reply("我不会拆解"), _reply("4")])

    result = await agent.run("先算 2+2，然后核对结果并给结论")

    assert result["status"] == "completed"
    assert "pipeline" not in result


PLAN_WITH_OUTPUT = (
    '{"goal":"写结论文件","criteria":["结论文件存在且写有 4","回答里写明 4"],'
    '"steps":[{"id":"s1","objective":"写出结论文件","output":"%s"}]}'
)


async def test_claimed_write_that_left_no_file_fails(tmp_path) -> None:
    missing = tmp_path / "never" / "结论.md"
    missing.parent.mkdir(parents=True, exist_ok=True)
    plan = PLAN_WITH_OUTPUT % missing
    agent = await _agent(
        tmp_path,
        [
            _reply(plan),
            _reply(f"STEP_DONE: 已写入 {missing}"),
            _reply('{"pass": true, "issues": []}'),
            _reply('{"pass": true, "issues": []}'),
        ],
    )

    result = await agent.run("写结论文件，然后核对文件在不在")

    assert result["status"] == "incomplete"
    assert result["pipeline"]["verified"] is False
    assert any("不存在" in issue for issue in result["pipeline"]["issues"])


async def test_existing_declared_artifact_passes(tmp_path) -> None:
    target = tmp_path / "结论.md"
    target.write_text("结论：4", encoding="utf-8")
    plan = PLAN_WITH_OUTPUT % target
    agent = await _agent(
        tmp_path,
        [
            _reply(plan),
            _reply(f"STEP_DONE: 已写入 {target}"),
            _reply('{"pass": true, "issues": []}'),
            _reply('{"pass": true, "issues": []}'),
        ],
    )

    result = await agent.run("写结论文件，然后核对文件在不在")

    assert result["status"] == "completed"
    assert all(item["ok"] for item in result["pipeline"]["checks"])


async def test_blocked_atom_with_passing_verdict_counts_completed(tmp_path) -> None:
    plan = (
        '{"goal":"写结论","criteria":["结论里写明 4","结论与计算一致"],'
        '"steps":[{"id":"s1","objective":"先算 2+2"},{"id":"s2","objective":"补一句废话"}]}'
    )
    agent = await _agent(
        tmp_path,
        [
            _reply(plan),
            _reply("STEP_DONE: 4"),
            _reply("STEP_BLOCKED: 缺材料"),
            _reply('{"pass": true, "issues": []}'),
        ],
    )
    result = await agent.run("先算 2+2，然后核对结果并给结论")
    assert result["status"] == "completed"


async def test_verifier_uses_original_task_path_not_planner_rewrite(tmp_path) -> None:
    real = tmp_path / "compare.md"
    real.write_text("3^10=59049", encoding="utf-8")
    # 拆解器把路径改错（少了父目录段），但执行器写到了任务要求的真实路径
    plan = (
        '{"goal":"比较并写入 /tmp/wrong/compare.md","criteria":["结论写入 compare.md"],'
        '"steps":[{"id":"s1","objective":"计算并写入","output":"/tmp/wrong/compare.md"}]}'
    )
    agent = await _agent(
        tmp_path,
        [
            _reply(plan),
            _reply(f"STEP_DONE: 已写入 {real}"),
            _reply('{"pass": true, "issues": []}'),
            _reply('{"pass": true, "issues": []}'),
        ],
    )
    result = await agent.run(f"比较 3^10 和 2^15，把结论写入 {real}，再核对")
    assert result["status"] == "completed"


def test_anchor_paths_rewrites_mangled_plan_path() -> None:
    from doubao_agent.core.pipeline import anchor_paths

    task = "写入 /home/user/agent-state/eval-workspace/compare.md，再核对"
    plan = {
        "goal": "写入 /home/agentops-home/compare.md",
        "criteria": ["文件在 /home/agentops-home/compare.md"],
        "steps": [{"id": "s1", "objective": "写 /home/agentops-home/compare.md", "output": "/home/agentops-home/compare.md"}],
    }
    fixed = anchor_paths(plan, task)
    expected = "/home/user/agent-state/eval-workspace/compare.md"
    assert expected in fixed["goal"]
    assert expected in fixed["criteria"][0]
    assert expected in fixed["steps"][0]["objective"]
    assert fixed["steps"][0]["output"] == expected


def test_artifact_check_accepts_file_written_to_task_path_when_claim_mangled(tmp_path) -> None:
    from doubao_agent.core.pipeline import Pipeline

    real = tmp_path / "mem.md"
    real.write_text("总 100 KB 可用 80 KB", encoding="utf-8")
    pipe = Pipeline.__new__(Pipeline)
    outputs = [{"id": "s1", "objective": "写", "output": f"STEP_DONE: 已写入 /home/agent-state/x/{real.name}"}]
    checks = pipe._artifact_checks({"steps": []}, outputs, f"写入 {real}")
    assert checks and all(c["ok"] for c in checks), checks


PLAN_TWO = (
    '{"goal":"两步任务","criteria":["结论里写明 4"],'
    '"steps":[{"id":"s1","objective":"算 2+2"},{"id":"s2","objective":"补一句结论"}]}'
)


class _Clock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class _TickingProvider:
    """每次模型调用把假时钟推进 tick，用于确定性地测时限预算。"""

    def __init__(self, script: list[dict], clock: _Clock, tick: float = 0.0) -> None:
        self.script = list(script)
        self.clock = clock
        self.tick = tick

    async def complete(self, messages, tools):
        self.clock.t += self.tick
        if self.script:
            return self.script.pop(0)
        return {"content": "（mock 结束）", "tool_calls": []}

    async def aclose(self) -> None:
        return None


async def _clock_agent(tmp_path, script, clock, tick: float = 0.0, **pipeline_kwargs):
    registry = await _registry(FakeSource())
    agent = Agent(
        registry=registry,
        provider=_TickingProvider(script, clock, tick),
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(tmp_path / "agent.db"),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(tmp_path / "agent.db"),
        max_steps=6,
        pipeline_only_risk=False,
    )
    agent.pipeline = Pipeline(agent, clock=clock, **pipeline_kwargs)
    return agent


async def test_atom_timeshare_deadline_blocks_atom(tmp_path) -> None:
    clock = _Clock(0.0)
    agent = await _clock_agent(tmp_path, [], clock, deadline_seconds=10.0)
    out = await agent.pipeline._atom("任务", "算 2+2", [], "sid", 1, atom_deadline=0.0)
    assert out.startswith("STEP_BLOCKED")
    assert "份额" in out


async def test_reserve_stop_before_next_atom(tmp_path) -> None:
    clock = _Clock(0.0)
    agent = await _clock_agent(
        tmp_path,
        [_reply(PLAN_TWO), _reply("STEP_DONE: 4")],
        clock,
        tick=4.0,
        deadline_seconds=10.0,
        verify_reserve_ratio=0.25,
    )
    result = await agent.run("算 2+2 并补结论")
    assert result["status"] == "incomplete"
    assert result["pipeline"]["atoms"] == 1
    events = [r["event"] for r in agent.audit.read(result["session_id"])]
    assert "budget_reserve_stop" in events


async def test_atom_share_recomputed_per_remaining_atom(tmp_path) -> None:
    clock = _Clock(0.0)
    agent = await _clock_agent(
        tmp_path,
        [
            _reply(PLAN_TWO),
            _reply("STEP_DONE: 4"),
            _reply("STEP_DONE: 结论 4"),
            _reply('{"pass": true, "issues": []}'),
        ],
        clock,
        tick=1.0,
        deadline_seconds=10.0,
        verify_reserve_ratio=0.25,
    )
    result = await agent.run("算 2+2 并补结论")
    assert result["status"] == "completed"
    assert result["pipeline"]["atoms"] == 2

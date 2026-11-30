from __future__ import annotations

import types

import pytest

from doubao_agent.core.autopilot import judge, step_once
from doubao_agent.core.autonomy import GoalStore


def _runtime(tmp_path, answer: str = "done", status: str = "completed"):
    cfg = types.SimpleNamespace(
        db_path=str(tmp_path / "agent.db"),
        workspace=str(tmp_path),
        autonomy_max_calls=0,
        autonomy_max_tokens=0,
    )
    runs = []

    async def start_run(task, foreground=True, usage=None):
        runs.append(task)
        return {"status": status, "answer": answer, "session_id": "s-1"}

    return types.SimpleNamespace(config=cfg, start_run=start_run, runs=runs)


def test_judge_counts_missing_artifacts_as_no_progress(tmp_path):
    rt = _runtime(tmp_path, answer="已生成 /tmp/不存在-的-报告.md")
    out = judge({"status": "completed", "answer": "已生成 /tmp/不存在-的-报告.md"}, rt)
    assert out["verdict"] == "no_progress"
    assert out["claims"]["missing"]


def test_judge_real_file_is_advanced(tmp_path):
    f = tmp_path / "report.md"
    f.write_text("x", encoding="utf-8")
    rt = _runtime(tmp_path)
    out = judge({"status": "completed", "answer": f"报告写到 {f}"}, rt)
    assert out["verdict"] == "advanced"


def test_judge_failed_status_is_no_progress(tmp_path):
    rt = _runtime(tmp_path, status="failed")
    assert judge({"status": "failed", "answer": "x"}, rt)["verdict"] == "no_progress"


@pytest.mark.asyncio
async def test_step_once_skips_without_goal(tmp_path):
    rt = _runtime(tmp_path)
    assert await step_once(rt) == {"skip": "no_goal"}
    assert rt.runs == []


@pytest.mark.asyncio
async def test_step_once_runs_and_records(tmp_path):
    store = GoalStore(tmp_path / "agent.db")
    goal = store.add("落地自主推进", priority=5)
    store.add_step(goal["id"], "跑一步", acceptance="有产物")
    store.close()

    f = tmp_path / "out.txt"
    f.write_text("ok", encoding="utf-8")
    rt = _runtime(tmp_path, answer=f"产物在 {f}")
    out = await step_once(rt)
    assert out["verdict"] == "advanced"
    assert len(rt.runs) == 1

    store = GoalStore(tmp_path / "agent.db")
    assert store.get(goal["id"])["progress"] > 0
    store.close()

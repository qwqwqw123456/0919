from __future__ import annotations

import pytest

from doubao_agent.core.autonomy import GoalStore


@pytest.fixture()
def store(tmp_path):
    store = GoalStore(tmp_path / "agent.db")
    yield store
    store.close()


def test_add_and_get_goal(store):
    goal = store.add("把体系升级到全自主 Agent", detail="目标层落地", priority=5, source="user")
    assert goal["status"] == "active"
    assert goal["priority"] == 5
    assert store.get(goal["id"])["title"] == "把体系升级到全自主 Agent"
    with pytest.raises(ValueError):
        store.add("   ")


def test_priority_and_staleness_order(store):
    low = store.add("低优先", priority=2)
    high = store.add("高优先", priority=5)
    store.record(low["id"], "advanced", "推进了一点")
    rows = store.list("active")
    assert rows[0]["id"] == high["id"], "高优先级且没推进过的目标应排最前"


def test_next_task_uses_pending_steps_in_order(store):
    goal = store.add("目标层")
    first = store.add_step(goal["id"], "写 GoalStore 表结构", acceptance="三张表可读写")
    second = store.add_step(goal["id"], "接入 CLI", acceptance="autonomy list 有输出")
    task = store.next_task(goal["id"])
    assert task["step_id"] == first["id"]
    assert "验收标准：三张表可读写" in task["task"]
    assert task["seq"] == 1
    store.record(goal["id"], "advanced", "done", step_id=first["id"])
    assert store.next_task(goal["id"])["step_id"] == second["id"]


def test_goal_without_steps_gets_one_card(store):
    goal = store.add("对标下一代全自主 Agent", detail="找出目标层缺口")
    task = store.next_task(goal["id"])
    assert task["step_id"] is None
    assert "找出目标层缺口" in task["task"]


def test_advanced_resets_stall_and_verifies_step(store):
    goal = store.add("推进")
    step = store.add_step(goal["id"], "做一件事")
    store.record(goal["id"], "no_progress", "没做成", step_id=step["id"])
    assert store.get(goal["id"])["stall_count"] == 1
    store.record(goal["id"], "advanced", "做成", step_id=step["id"])
    goal_row = store.get(goal["id"])
    assert goal_row["stall_count"] == 0
    assert goal_row["progress"] >= 10
    assert store.get_step(step["id"])["status"] == "verified"


def test_two_stalls_block_goal_and_open_gap(store):
    goal = store.add("会卡住的目标")
    store.record(goal["id"], "no_progress", "第一次卡")
    store.record(goal["id"], "failed", "第二次卡")
    assert store.get(goal["id"])["status"] == "blocked"
    gaps = store.gaps()
    assert len(gaps) == 1
    assert "连续 2 轮无进展" in gaps[0]["symptom"]
    assert store.resolve_gap(gaps[0]["id"]) is True
    assert store.gaps() == []


def test_all_steps_verified_closes_goal(store):
    goal = store.add("小目标")
    step = store.add_step(goal["id"], "唯一的步骤")
    store.record(goal["id"], "advanced", "完成", step_id=step["id"])
    assert store.get(goal["id"])["status"] == "done"
    assert store.get(goal["id"])["progress"] == 100


def test_plan_skips_blocked_and_idle_when_empty(store):
    assert store.plan() is None
    blocked = store.add("卡住的目标")
    store.record(blocked["id"], "no_progress", "卡")
    store.record(blocked["id"], "no_progress", "又卡")
    healthy = store.add("能推进的目标", priority=1)
    plan = store.plan()
    assert plan["goal"]["id"] == healthy["id"]
    assert plan["task"]["task"].startswith("推进目标")


def test_status_counts(store):
    goal = store.add("统计")
    store.add_step(goal["id"], "步骤")
    store.record(goal["id"], "advanced", "推进", step_id=store.steps(goal["id"])[0]["id"])
    status = store.status()
    assert status["goals"]["done"] == 1
    assert status["runs_24h"] == 1


def test_drop_goal(store):
    goal = store.add("不要了")
    assert store.drop(goal["id"]) is True
    assert store.get(goal["id"])["status"] == "dropped"
    assert store.plan() is None


def test_cooling_skips_step_just_failed(tmp_path):
    """同一步骤刚判没进展，冷却窗口内不该原地重开。"""
    from doubao_agent.core.autonomy import GoalStore

    store = GoalStore(tmp_path / "a.db", dedupe_seconds=900)
    goal = store.add("修 cwd 限制", "让 shell 能进仓库")
    step = store.add_step(goal["id"], "放行根目录", "git status 通过") if hasattr(store, "add_step") else None
    if step is None:
        import pytest

        pytest.skip("GoalStore 无 add_step")
    store.record(goal["id"], "no_progress", summary="还是 outside workspace", step_id=step["id"])
    assert store.next_task(goal["id"]) is None
    store2 = GoalStore(tmp_path / "a.db", dedupe_seconds=0)
    assert store2.next_task(goal["id"]) is not None

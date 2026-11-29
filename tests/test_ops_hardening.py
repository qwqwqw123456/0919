"""本轮硬化改造的回归：预算软闸、漏跑补账、缓存前缀、禁止词精度、自造技能真需求闸。"""

from __future__ import annotations

import time
from pathlib import Path

from doubao_agent.core.agent import _compact
from doubao_agent.core.budget import DailyBudget, background_budget
from doubao_agent.core.forge import coverage_gate
from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.scheduler import ScheduleStore
from doubao_agent.skills import SkillManager
from doubao_agent.types import Risk, ToolCall, ToolSpec


def _spec(name: str = "toolbox.run") -> ToolSpec:
    return ToolSpec(name=name, description="", risk=Risk.READ)


def test_daily_budget_accumulates_and_blocks() -> None:
    store = DailyBudget(Path("/tmp") / f"budget-{time.time()}.db")
    assert store.today()["tokens"] == 0
    store.add(tokens=1200, calls=3)
    store.add(tokens=800, calls=2)
    day = store.today()
    assert day["tokens"] == 2000 and day["calls"] == 5
    assert store.remaining(5000) == 3000
    assert store.remaining(0) is None


def test_background_budget_uses_smaller_cap_and_blocks_when_dry() -> None:
    store = DailyBudget(Path("/tmp") / f"budget2-{time.time()}.db")
    cfg = type("C", (), {"background_token_budget": 600_000, "daily_token_budget": 3_000_000,
                         "background_max_calls": 40})()
    plan = background_budget(cfg, store)
    assert plan["blocked"] is False and plan["max_tokens"] == 600_000 and plan["max_calls"] == 40

    store.add(tokens=2_500_000)
    plan = background_budget(cfg, store)
    # 单轮上限和当天余额取小：余额只剩 50 万，这一轮就只给 50 万
    assert plan["max_tokens"] == 500_000

    store.add(tokens=600_000)
    plan = background_budget(cfg, store)
    assert plan["blocked"] is True and "额度已用完" in plan["reason"]


def test_scheduler_catch_up_records_misses_and_does_not_replay_forever() -> None:
    store = ScheduleStore(Path("/tmp") / f"skips-{time.time()}.db")
    sid = store.add("每 10 分钟", "*/10 * * * *", "巡检")
    now = float(int(time.time() // 600) * 600)

    # 假装过去 40 分钟停机：下一次触发被落在 4 个周期以前
    missed_at = now - 4 * 600 - 1
    with store._lock:
        store._conn.execute("UPDATE schedules SET next_run = ? WHERE id = ?", (missed_at, sid))
        store._conn.commit()

    caught = store.catch_up(now=now)
    assert len(caught) == 1
    assert caught[0]["missed"] >= 4
    assert len(store.skips()) == caught[0]["missed"]
    # next_run 已推到未来，再补一次不该重复补
    assert store.catch_up(now=now) == []
    assert len(store.skips()) == caught[0]["missed"]


def test_compaction_never_touches_second_system_message() -> None:
    header0 = {"role": "system", "content": "主提示词，必须逐字稳定"}
    header1 = {"role": "system", "content": "工具清单，也必须稳定"}
    messages = [header0, header1]
    for index in range(30):
        messages.append({"role": "user", "content": f"第 {index} 轮：把 memo-{index} 记下来再继续"})
        messages.append({"role": "assistant", "content": f"记住 memo-{index}"})

    out1, _ = _compact(messages, limit=10)
    out2, _ = _compact(messages, limit=10)
    assert out1[0] == header0 and out1[1] == header1
    # 两次压缩的前缀完全一致，缓存才不会每次都失效
    assert out1[:2] == out2[:2]
    assert len(out1) <= 10


def test_deny_word_boundary_avoids_mentioning_words_inside_other_words() -> None:
    policy = PermissionPolicy("auto", None, None, deny=[{"pattern": "rm", "reason": "禁止删除"}])
    harmless = ToolCall(name="toolbox.run", arguments={"command": "git format-patch HEAD~1"})
    assert policy._match_deny(_spec(), harmless) is None
    dangerous = ToolCall(name="toolbox.run", arguments={"command": "rm -rf /tmp/x"})
    assert policy._match_deny(_spec(), dangerous) is not None


def test_deny_chinese_pattern_ignores_explanatory_text() -> None:
    policy = PermissionPolicy("auto", None, None, deny=[{"pattern": "删除", "reason": "禁止删除"}])
    explain = ToolCall(
        name="toolbox.run",
        arguments={"command": "ls -la", "note": "删除前先备份，这里只是说明文字"},
    )
    assert policy._match_deny(_spec(), explain) is None
    real = ToolCall(name="toolbox.run", arguments={"command": "删除 ./old-data"})
    assert policy._match_deny(_spec(), real) is not None


def test_forge_coverage_gate_rejects_weaker_candidate(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    (root / "netscan-triage").mkdir(parents=True)
    (root / "netscan-triage" / "SKILL.md").write_text(
        "---\nname: netscan-triage\ndescription: 处置 netscan 扫描端口超时与扫描结果为空的问题\n"
        "tags: [netscan, 扫描]\n---\n正文\n",
        encoding="utf-8",
    )
    manager = SkillManager(root)
    manager.refresh()

    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "SKILL.md").write_text(
        "---\nname: gap-9\ndescription: 处置能力缺口「通用问题」\ntags: [forged]\n---\n正文\n",
        encoding="utf-8",
    )
    ok, issues = coverage_gate(draft, manager, "netscan 扫描端口超时，扫描结果为空")
    assert ok is False and "自我召回不足" in issues[0]

    strong = tmp_path / "strong"
    strong.mkdir()
    (strong / "SKILL.md").write_text(
        "---\nname: gap-10\ndescription: 处置 netscan 扫描端口超时、扫描结果为空\n"
        "tags: [netscan, 扫描]\n---\n正文\n",
        encoding="utf-8",
    )
    ok, issues = coverage_gate(strong, manager, "netscan 扫描端口超时，扫描结果为空")
    assert ok is True and issues == []


def test_destructive_preflight_blocks_root_and_backs_up_single_file(tmp_path: Path) -> None:
    from doubao_agent.core.destructive import preflight

    (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
    assert preflight("rm -rf /", tmp_path)["blocked"] is True

    single = preflight("rm -rf a.txt", tmp_path)
    assert single["blocked"] is False
    assert single["backed_up"] == [str(tmp_path / "a.txt")]
    assert (Path(single["trash"]) / "manifest.json").is_file()
    assert (Path(single["trash"]) / "a.txt").read_text(encoding="utf-8") == "hi"

    (tmp_path / "b.txt").write_text("keep", encoding="utf-8")
    overwrite = preflight("echo x > b.txt", tmp_path)
    assert overwrite["backed_up"] == [str(tmp_path / "b.txt")]

    outside = preflight("rm /etc/hosts", tmp_path)
    assert outside["blocked"] is True and "工作区与家目录之外" in outside["reason"]


def test_budget_defaults_are_unlimited_and_never_block() -> None:
    """默认口径：0 = 不限。记了多少 token 都不该被拦、被跳过。"""
    store = DailyBudget(Path("/tmp") / f"budget3-{time.time()}.db")
    cfg = type("C", (), {"background_token_budget": 0, "daily_token_budget": 0,
                         "background_max_calls": 0})()
    store.add(tokens=10_000_000, calls=200)
    plan = background_budget(cfg, store)
    assert plan["blocked"] is False
    assert plan["max_tokens"] == 0 and plan["max_calls"] == 0

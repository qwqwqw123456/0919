"""自主推进的续跑提示：失败一次不要重开，要带着断点续。

背景：runs 目录里 87 个会话没有收尾事件，其中 25 个是同一个长任务反复重开。
根因是 step_once 只把原始任务文本丢给 start_run，上一轮走到哪、错在哪全丢了。
"""

import json

from doubao_agent.core.autopilot import _hint_text, _resume_hint

TASK = "推进目标：建付费识别回归集，≥20 个真实工具样本"


def _write(root, sid, events):
    d = root / sid
    d.mkdir(parents=True)
    with (d / "audit.jsonl").open("w", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    return d


def test_finds_dangling_same_task(tmp_path):
    _write(tmp_path, "sid_done", [
        {"event": "start", "task": TASK},
        {"event": "finish", "task": TASK},
    ])
    _write(tmp_path, "sid_dead", [
        {"event": "start", "task": TASK},
        {"event": "tool_call", "tool": "script.run_shell", "error": "timeout", "ok": False},
    ])
    hint = _resume_hint(TASK, tmp_path)
    assert hint["session"] == "sid_dead"
    assert hint["steps"] == 2
    assert hint["last_tool"] == "script.run_shell"
    assert "timeout" in hint["last_error"]


def test_ignores_other_task(tmp_path):
    _write(tmp_path, "sid_other", [
        {"event": "start", "task": "别的任务"},
        {"event": "tool_call", "tool": "x"},
    ])
    assert _resume_hint(TASK, tmp_path) == {}


def test_no_hint_keeps_prompt_verbatim(tmp_path):
    assert _hint_text({}, TASK) == TASK


def test_hint_text_marks_resume(tmp_path):
    _write(tmp_path, "sid_dead", [
        {"event": "start", "task": TASK},
        {"event": "permission", "tool": "script.run_shell"},
    ])
    hint = _resume_hint(TASK, tmp_path)
    text = _hint_text(hint, TASK)
    assert text.startswith("[续跑提示]")
    assert "sid_dead" in text
    assert TASK in text
    # 原任务必须完整保留，不能被提示吞掉
    assert text.endswith(TASK)


def test_start_only_is_no_noise(tmp_path):
    """只写了 start 的会话压根没开跑，续跑提示只会变成噪音。"""
    _write(tmp_path, "sid_empty", [{"event": "start", "task": TASK}])
    assert _resume_hint(TASK, tmp_path) == {}


def test_missing_runs_dir_is_silent(tmp_path):
    assert _resume_hint(TASK, tmp_path / "nope") == {}

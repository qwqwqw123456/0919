from __future__ import annotations

import time

from doubao_agent.core.audit import AuditLog


def test_dangling_detects_start_only_session(tmp_path) -> None:
    log = AuditLog(tmp_path / "runs")
    log.append("deadbeef", "start", task="半路断掉")
    log.append("normal", "start", task="正常")
    log.append("normal", "finish", answer="完成")

    # 让两个会话都"老"过阈值
    for sid in ("deadbeef", "normal"):
        path = log._path(sid)
        old = time.time() - 3600
        import os

        os.utime(path, (old, old))

    got = {item["session"] for item in log.dangling(min_age_sec=600)}
    assert "deadbeef" in got
    assert "normal" not in got


def test_dangling_ignores_recent_sessions(tmp_path) -> None:
    log = AuditLog(tmp_path / "runs")
    log.append("running", "start", task="刚起")
    # 刚起不到 10 分钟的不算断线，避免把正在跑的任务误报成僵尸
    assert log.dangling(min_age_sec=600) == []

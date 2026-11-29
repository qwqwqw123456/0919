"""预算账簿：把「花多少」变成看得见的数字，并且只卡无人值守那一半。

口径（用户原话：预算上限哪有不超的）：
- 超了不算失败，算「停下来等你一句话」：检查点已存，回一句 resume 就接着跑；
- 手动跑不设硬上限（你要干活），只记账；
- 只对无人值守（cron / 自主推进）按日限额，用完就跳过并留痕，第二天自动恢复。
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .db import connect as connect_db

_SCHEMA = """
CREATE TABLE IF NOT EXISTS budget_days (
    day TEXT PRIMARY KEY,
    tokens INTEGER NOT NULL DEFAULT 0,
    calls INTEGER NOT NULL DEFAULT 0,
    updated REAL NOT NULL DEFAULT 0
);
"""


def _day_key(now: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(now))


class DailyBudget:
    """按自然日记账的 token / 调用累计。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection = connect_db(self.db_path)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def add(self, tokens: int = 0, calls: int = 0, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        day = _day_key(now)
        with self._lock:
            self._conn.execute(
                "INSERT INTO budget_days(day, tokens, calls, updated) VALUES (?,?,?,?) "
                "ON CONFLICT(day) DO UPDATE SET tokens = tokens + ?, calls = calls + ?, updated = ?",
                (day, int(tokens), int(calls), now, int(tokens), int(calls), now),
            )
            self._conn.commit()
        return self.today(now=now)

    def today(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else float(now)
        day = _day_key(now)
        with self._lock:
            row = self._conn.execute(
                "SELECT tokens, calls, updated FROM budget_days WHERE day = ?", (day,)
            ).fetchone()
        if row is None:
            return {"day": day, "tokens": 0, "calls": 0, "updated": 0.0}
        return {"day": day, "tokens": int(row[0]), "calls": int(row[1]), "updated": float(row[2])}

    def remaining(self, daily_tokens: int, now: float | None = None) -> int | None:
        """今天还剩多少 token；daily_tokens<=0 视为不限（返回 None）。"""
        limit = int(daily_tokens or 0)
        if limit <= 0:
            return None
        return max(0, limit - self.today(now=now)["tokens"])

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def background_budget(config: Any, store: DailyBudget | None, now: float | None = None) -> dict[str, Any]:
    """无人值守那一轮的预算：单轮上限与当日余额取小。

    返回 {"max_tokens", "max_calls", "blocked", "reason"}；blocked=True 表示今天额度已用完，
    调用方应当跳过这一轮并留痕，而不是硬跑。
    """
    per_run = int(getattr(config, "background_token_budget", 0) or 0)
    daily = int(getattr(config, "daily_token_budget", 0) or 0)
    calls = int(getattr(config, "background_max_calls", 0) or 0)
    left = store.remaining(daily, now=now) if store is not None else None

    if left is not None and left <= 0:
        return {
            "max_tokens": 0, "max_calls": calls, "blocked": True,
            "reason": f"当日 token 额度已用完（{daily}），今晚不再自动跑",
        }
    caps = [value for value in (per_run, left) if value and value > 0]
    max_tokens = min(caps) if caps else 0
    return {"max_tokens": max_tokens, "max_calls": calls, "blocked": False, "reason": ""}

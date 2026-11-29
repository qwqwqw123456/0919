"""信任分：把重复成功的高频操作自动化，人只看异常。

思路（人类智慧前置，机器算力跑满）：
- 人预先写 policy.yaml 规则、定信任阈值，而不是每次点击确认；
- 同一工具 + 同一类参数范围（某个目录、某类命令）连续成功后，信任分上升；
- 样本够且分数过线 → L2 可逆操作自动放行，审计写明 trust；
- 出现一次失败就掉分并清零连击，连续失败直接回到“要人确认”；
- L3 高危永远不走信任分，弹窗兜底。

分数用贝叶斯平滑 (successes+1)/(total+2)，避免 1 次成功就满分。
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .db import connect as connect_db

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trust_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT '',
    successes INTEGER NOT NULL DEFAULT 0,
    failures INTEGER NOT NULL DEFAULT 0,
    streak_fail INTEGER NOT NULL DEFAULT 0,
    last_at REAL NOT NULL DEFAULT 0,
    last_ok INTEGER NOT NULL DEFAULT 1,
    UNIQUE(tool, scope)
);

-- 「同意，以后这个范围不用问我」：用户亲口钉的范围，优先于分数
CREATE TABLE IF NOT EXISTS trust_pins (
    tool TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    UNIQUE(tool, scope)
);
"""

_TRUST_KEYS = ("path", "file", "dir", "target", "url", "command", "cmd", "query")


class TrustStore:
    def __init__(self, db_path: str | Path, threshold: float = 0.85, min_samples: int = 8) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = connect_db(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self.threshold = float(threshold)
        self.min_samples = max(1, int(min_samples))

    def record(self, tool: str, scope: str, ok: bool, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        with self._lock:
            if ok:
                sql = (
                    "INSERT INTO trust_entries(tool, scope, successes, failures, streak_fail, last_at, last_ok) "
                    "VALUES (?, ?, 1, 0, 0, ?, 1) "
                    "ON CONFLICT(tool, scope) DO UPDATE SET successes = successes + 1, "
                    "streak_fail = 0, last_at = excluded.last_at, last_ok = 1"
                )
            else:
                sql = (
                    "INSERT INTO trust_entries(tool, scope, successes, failures, streak_fail, last_at, last_ok) "
                    "VALUES (?, ?, 0, 1, 1, ?, 0) "
                    "ON CONFLICT(tool, scope) DO UPDATE SET failures = failures + 1, "
                    "streak_fail = streak_fail + 1, last_at = excluded.last_at, last_ok = 0"
                )
            self._conn.execute(sql, (str(tool), str(scope), now))
            self._conn.commit()
        return self.get(tool, scope) or {}

    def get(self, tool: str, scope: str = "") -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM trust_entries WHERE tool = ? AND scope = ?", (str(tool), str(scope))
            ).fetchone()
        if row is None:
            return None
        entry = dict(row)
        entry["samples"] = entry["successes"] + entry["failures"]
        entry["score"] = round((entry["successes"] + 1) / (entry["samples"] + 2), 3)
        return entry

    def allow(self, tool: str, scope: str = "") -> tuple[bool, str]:
        """样本够、分数过线、没有连续失败 → 可自动放行；用户钉过的范围直接放行。"""
        if self.pinned(tool, scope):
            return True, "用户钉过该范围（「以后不用问」）"
        entry = self.get(tool, scope)
        if entry is None:
            return False, "无历史样本"
        if entry["samples"] < self.min_samples:
            return False, f"样本不足 {entry['samples']}/{self.min_samples}"
        if entry["streak_fail"] > 0:
            return False, f"连续失败 {entry['streak_fail']} 次，回到人工确认"
        if entry["score"] < self.threshold:
            return False, f"信任分 {entry['score']} 低于阈值 {self.threshold}"
        return True, f"信任分 {entry['score']}，样本 {entry['samples']}，连续成功"

    def summary(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM trust_entries ORDER BY last_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        result = []
        for row in rows:
            entry = dict(row)
            entry["samples"] = entry["successes"] + entry["failures"]
            entry["score"] = round((entry["successes"] + 1) / (entry["samples"] + 2), 3)
            result.append(entry)
        return result

    def pin(self, tool: str, scope: str = "", now: float | None = None) -> None:
        """把「以后这个范围不用问我」落成一条固定规则（只作用于 L2，L3 仍要人点头）。"""
        now = time.time() if now is None else now
        with self._lock:
            self._conn.execute(
                "INSERT INTO trust_pins(tool, scope, created_at) VALUES (?, ?, ?) "
                "ON CONFLICT(tool, scope) DO UPDATE SET created_at = excluded.created_at",
                (str(tool), str(scope), now),
            )
            self._conn.commit()

    def pinned(self, tool: str, scope: str = "") -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM trust_pins WHERE tool = ? AND scope = ? LIMIT 1", (str(tool), str(scope))
            ).fetchone()
        return row is not None

    def unpin(self, tool: str | None = None, scope: str | None = None) -> int:
        with self._lock:
            if tool and scope is not None:
                cursor = self._conn.execute(
                    "DELETE FROM trust_pins WHERE tool = ? AND scope = ?", (str(tool), str(scope))
                )
            elif tool:
                cursor = self._conn.execute("DELETE FROM trust_pins WHERE tool = ?", (str(tool),))
            else:
                cursor = self._conn.execute("DELETE FROM trust_pins")
            self._conn.commit()
        return cursor.rowcount

    def reset(self, tool: str | None = None) -> int:
        with self._lock:
            if tool:
                cursor = self._conn.execute("DELETE FROM trust_entries WHERE tool = ?", (str(tool),))
            else:
                cursor = self._conn.execute("DELETE FROM trust_entries")
            self._conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def scope_of(arguments: dict[str, Any] | None) -> str:
    """把参数压成稳定的信任范围：同类路径/命令归到同一个桶。"""
    if not arguments:
        return "any"
    for key in _TRUST_KEYS:
        value = arguments.get(key)
        if not value:
            continue
        text = str(value).strip()
        if key in ("path", "file", "dir", "target"):
            parts = [part for part in text.split("/") if part]
            return f"path:/{'/'.join(parts[:2])}" if parts else "path:/"
        if key in ("command", "cmd"):
            tokens = text.split()
            return f"cmd:{tokens[0] if tokens else text}"
        if key == "url":
            parts = text.split("/")
            host = parts[2] if len(parts) > 2 and "//" in text else text
            return f"url:{host[:60]}"
        return f"{key}:{text[:60]}"
    return "any"

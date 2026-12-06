"""SQLite 存储层：任务表 + 执行日志。纯标准库。"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT    NOT NULL,
    schedule_type TEXT    NOT NULL DEFAULT 'cron',
    schedule      TEXT    NOT NULL DEFAULT '',
    action_type   TEXT    NOT NULL DEFAULT 'shell',
    payload       TEXT    NOT NULL DEFAULT '{}',
    confirm_level TEXT    NOT NULL DEFAULT 'auto',
    status        TEXT    NOT NULL DEFAULT 'active',
    created_at    INTEGER NOT NULL,
    last_run_at   INTEGER,
    last_result   TEXT,
    next_run_at   INTEGER
);
CREATE TABLE IF NOT EXISTS logs (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      INTEGER NOT NULL,
    task_id INTEGER,
    level   TEXT NOT NULL DEFAULT 'info',
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tasks_next ON tasks(status, next_run_at);
CREATE INDEX IF NOT EXISTS idx_logs_ts ON logs(ts DESC);
"""


@dataclass
class Task:
    id: int
    title: str
    schedule_type: str
    schedule: str
    action_type: str
    payload: dict[str, Any]
    confirm_level: str
    status: str
    created_at: int
    last_run_at: Optional[int]
    last_result: Optional[str]
    next_run_at: Optional[int]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "schedule_type": self.schedule_type,
            "schedule": self.schedule,
            "action_type": self.action_type,
            "payload": self.payload,
            "confirm_level": self.confirm_level,
            "status": self.status,
            "created_at": self.created_at,
            "last_run_at": self.last_run_at,
            "last_result": self.last_result,
            "next_run_at": self.next_run_at,
        }


def _row_to_task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        title=row["title"],
        schedule_type=row["schedule_type"],
        schedule=row["schedule"],
        action_type=row["action_type"],
        payload=json.loads(row["payload"] or "{}"),
        confirm_level=row["confirm_level"],
        status=row["status"],
        created_at=row["created_at"],
        last_run_at=row["last_run_at"],
        last_result=row["last_result"],
        next_run_at=row["next_run_at"],
    )


class Store:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def add_task(
        self,
        title: str,
        schedule_type: str = "manual",
        schedule: str = "",
        action_type: str = "shell",
        payload: dict[str, Any] | None = None,
        confirm_level: str = "auto",
        next_run_at: int | None = None,
    ) -> int:
        now = int(time.time())
        cur = self._conn.execute(
            "INSERT INTO tasks (title, schedule_type, schedule, action_type, payload,"
            " confirm_level, status, created_at, next_run_at)"
            " VALUES (?,?,?,?,?,?, 'active', ?, ?)",
            (title, schedule_type, schedule, action_type,
             json.dumps(payload or {}, ensure_ascii=False), confirm_level, now, next_run_at),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_task(self, task_id: int) -> Task | None:
        row = self._conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        return _row_to_task(row) if row else None

    def list_tasks(self, status: str | None = None) -> list[Task]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM tasks WHERE status=? ORDER BY id DESC", (status,)).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM tasks ORDER BY id DESC").fetchall()
        return [_row_to_task(r) for r in rows]

    def update_task(self, task_id: int, **fields: Any) -> bool:
        allowed = {"title", "schedule_type", "schedule", "action_type", "payload",
                   "confirm_level", "status", "next_run_at"}
        sets, vals = [], []
        for k, v in fields.items():
            if k not in allowed:
                raise ValueError(f"不可更新字段: {k}")
            if k == "payload":
                v = json.dumps(v or {}, ensure_ascii=False)
            sets.append(f"{k}=?")
            vals.append(v)
        if not sets:
            return False
        vals.append(task_id)
        cur = self._conn.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE id=?", tuple(vals))
        self._conn.commit()
        return cur.rowcount > 0

    def delete_task(self, task_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def due_tasks(self, now: int) -> list[Task]:
        rows = self._conn.execute(
            "SELECT * FROM tasks WHERE status='active' AND next_run_at IS NOT NULL"
            " AND next_run_at <= ? ORDER BY next_run_at ASC", (now,)).fetchall()
        return [_row_to_task(r) for r in rows]

    def mark_run(self, task_id: int, ok: bool, result: str, next_run_at: int | None) -> None:
        self._conn.execute(
            "UPDATE tasks SET last_run_at=?, last_result=?, next_run_at=? WHERE id=?",
            (int(time.time()), ("" if ok else "ERR: ") + result[:2000], next_run_at, task_id))
        self._conn.commit()

    def log(self, message: str, task_id: int | None = None, level: str = "info") -> None:
        self._conn.execute(
            "INSERT INTO logs (ts, task_id, level, message) VALUES (?,?,?,?)",
            (int(time.time()), task_id, level, message[:2000]))
        self._conn.commit()

    def recent_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, int]:
        q = lambda sql: int(self._conn.execute(sql).fetchone()[0])
        return {
            "tasks_total": q("SELECT COUNT(*) FROM tasks"),
            "tasks_active": q("SELECT COUNT(*) FROM tasks WHERE status='active'"),
            "tasks_paused": q("SELECT COUNT(*) FROM tasks WHERE status='paused'"),
            "tasks_done": q("SELECT COUNT(*) FROM tasks WHERE status='done'"),
            "logs": q("SELECT COUNT(*) FROM logs"),
        }

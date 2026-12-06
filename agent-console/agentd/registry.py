"""Agent 注册表：agent 的增删改查与生命周期状态，纯标准库 SQLite。

与任务表同库不同表，避免与调度数据互相影响。
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL UNIQUE,
    role         TEXT NOT NULL DEFAULT '',
    system_prompt TEXT NOT NULL DEFAULT '',
    model        TEXT NOT NULL DEFAULT '',
    skills       TEXT NOT NULL DEFAULT '[]',
    status       TEXT NOT NULL DEFAULT 'active',   -- active | paused | archived
    created_at   INTEGER NOT NULL,
    last_active_at INTEGER,
    meta         TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS agent_runs (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id  INTEGER NOT NULL,
    ts        INTEGER NOT NULL,
    ok        INTEGER NOT NULL DEFAULT 0,
    summary   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_agents_status ON agents(status);
CREATE INDEX IF NOT EXISTS idx_agent_runs ON agent_runs(agent_id, ts DESC);
"""


@dataclass
class Agent:
    id: int
    name: str
    role: str = ""
    system_prompt: str = ""
    model: str = ""
    skills: list[str] = field(default_factory=list)
    status: str = "active"
    created_at: int = 0
    last_active_at: Optional[int] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "system_prompt": self.system_prompt,
            "model": self.model,
            "skills": self.skills,
            "status": self.status,
            "created_at": self.created_at,
            "last_active_at": self.last_active_at,
            "meta": self.meta,
        }


def _row(row: sqlite3.Row) -> Agent:
    return Agent(
        id=row["id"],
        name=row["name"],
        role=row["role"],
        system_prompt=row["system_prompt"],
        model=row["model"],
        skills=json.loads(row["skills"] or "[]"),
        status=row["status"],
        created_at=row["created_at"],
        last_active_at=row["last_active_at"],
        meta=json.loads(row["meta"] or "{}"),
    )


class Registry:
    """agent 注册表。所有写操作立即落盘，进程重启后可原样读回。"""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001
            pass

    def create(self, name: str, role: str = "", system_prompt: str = "",
               model: str = "", skills: list[str] | None = None,
               meta: dict[str, Any] | None = None) -> Agent:
        if not name.strip():
            raise ValueError("name 不能为空")
        now = int(time.time())
        try:
            cur = self._conn.execute(
                "INSERT INTO agents (name, role, system_prompt, model, skills, status,"
                " created_at, last_active_at, meta) VALUES (?,?,?,?,?, 'active', ?, NULL, ?)",
                (name.strip(), role, system_prompt, model,
                 json.dumps(skills or [], ensure_ascii=False), now,
                 json.dumps(meta or {}, ensure_ascii=False)),
            )
            self._conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"agent 名称已存在: {name}") from exc
        got = self.get(int(cur.lastrowid))
        assert got is not None
        return got

    def get(self, agent_id: int) -> Agent | None:
        row = self._conn.execute("SELECT * FROM agents WHERE id=?", (agent_id,)).fetchone()
        return _row(row) if row else None

    def get_by_name(self, name: str) -> Agent | None:
        row = self._conn.execute("SELECT * FROM agents WHERE name=?", (name,)).fetchone()
        return _row(row) if row else None

    def list(self, status: str | None = None) -> list[Agent]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM agents WHERE status=? ORDER BY id", (status,)).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM agents ORDER BY id").fetchall()
        return [_row(r) for r in rows]

    def update(self, agent_id: int, **fields: Any) -> Agent | None:
        allowed = {"name", "role", "system_prompt", "model", "skills", "status", "meta"}
        sets, vals = [], []
        for k, v in fields.items():
            if k not in allowed:
                raise ValueError(f"不可更新字段: {k}")
            if k in ("skills", "meta"):
                v = json.dumps(v or ([] if k == "skills" else {}), ensure_ascii=False)
            sets.append(f"{k}=?")
            vals.append(v)
        if not sets:
            return self.get(agent_id)
        vals.append(agent_id)
        self._conn.execute(f"UPDATE agents SET {', '.join(sets)} WHERE id=?", tuple(vals))
        self._conn.commit()
        return self.get(agent_id)

    def delete(self, agent_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM agents WHERE id=?", (agent_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def touch(self, agent_id: int, ok: bool = True, summary: str = "") -> None:
        """记录一次活动，并写 agent_runs 供审计。"""
        now = int(time.time())
        self._conn.execute("UPDATE agents SET last_active_at=? WHERE id=?", (now, agent_id))
        self._conn.execute(
            "INSERT INTO agent_runs (agent_id, ts, ok, summary) VALUES (?,?,?,?)",
            (agent_id, now, 1 if ok else 0, summary[:500]),
        )
        self._conn.commit()

    def runs(self, agent_id: int, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM agent_runs WHERE agent_id=? ORDER BY id DESC LIMIT ?",
            (agent_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, int]:
        q = lambda sql: int(self._conn.execute(sql).fetchone()[0])  # noqa: E731
        return {
            "agents_total": q("SELECT COUNT(*) FROM agents"),
            "agents_active": q("SELECT COUNT(*) FROM agents WHERE status='active'"),
            "agents_paused": q("SELECT COUNT(*) FROM agents WHERE status='paused'"),
            "agent_runs": q("SELECT COUNT(*) FROM agent_runs"),
        }

    def seed_defaults(self) -> int:
        """首次启动时补齐三个基础角色，已有则跳过。返回值：实际新增数量。"""
        defaults = [
            ("规划者", "planner", "拆解任务、排优先级、产出可执行的步骤序列。"),
            ("执行者", "executor", "按步骤落地执行，调用工具，回收结果。"),
            ("审计者", "auditor", "复核产出、找风险、给结论与证据。"),
        ]
        added = 0
        for name, role, prompt in defaults:
            if self.get_by_name(name) is None:
                self.create(name=name, role=role, system_prompt=prompt)
                added += 1
        return added

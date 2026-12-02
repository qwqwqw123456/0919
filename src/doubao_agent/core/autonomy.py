"""自主目标层：让体系从“被调度执行一次”变成“长期目标 → 自己推进 → 自己验收 → 缺口沉淀”。

和 pipeline 的分工：
- pipeline 管一次任务内部怎么拆、怎么验；
- 这里管跨任务的目标：目标存哪、下一步做什么、做完算不算推进、连续没进展怎么办。

设计边界（刻意保守）：
- 只做决策与台账，不自己调模型：plan() 给出任务卡，真跑由 CLI/调度显式 `--execute` 触发，
  避免一个后台进程把预算烧光。
- 停滞两轮就置 blocked，不硬循环；blocked 只在人恢复后才继续。
- 失败留成能力缺口（capability_gaps），供每日体系升级选题，不自动改代码。
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .db import connect as connect_db

_SCHEMA = """
CREATE TABLE IF NOT EXISTS goals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    priority INTEGER NOT NULL DEFAULT 3,
    status TEXT NOT NULL DEFAULT 'active',
    source TEXT NOT NULL DEFAULT 'user',
    progress INTEGER NOT NULL DEFAULT 0,
    stall_count INTEGER NOT NULL DEFAULT 0,
    last_advance_at REAL NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS goal_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal_id INTEGER NOT NULL,
    seq INTEGER NOT NULL DEFAULT 0,
    objective TEXT NOT NULL,
    acceptance TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    evidence TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    finished_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS autonomy_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal_id INTEGER NOT NULL,
    step_id INTEGER,
    session_id TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS capability_gaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal_id INTEGER,
    symptom TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at REAL NOT NULL,
    resolved_at REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_goal_steps_goal ON goal_steps(goal_id, seq);
CREATE INDEX IF NOT EXISTS idx_autonomy_goal ON autonomy_runs(goal_id, ts);
"""

STATUSES = ("active", "blocked", "done", "dropped", "paused")
VERDICTS = ("advanced", "no_progress", "failed", "done", "budget_stop")
STALL_LIMIT = 2


class GoalStore:
    def __init__(self, db_path: str | Path, dedupe_seconds: float = 0.0) -> None:
        self.db_path = Path(db_path)
        # 同一步骤刚被判「没进展」就立刻重开，等于把同一句话再喂一遍：
        # 冷却窗口内直接不派，交给下一轮或人工。0 表示不启用。
        self.dedupe_seconds = float(dedupe_seconds or 0.0)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = connect_db(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ---------- 目标 ----------

    def add(
        self,
        title: str,
        detail: str = "",
        priority: int = 3,
        source: str = "user",
        note: str = "",
    ) -> dict[str, Any]:
        title = title.strip()
        if not title:
            raise ValueError("目标标题不能为空")
        now = time.time()
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO goals(title, detail, priority, status, source, note, created_at, updated_at) "
                "VALUES (?, ?, ?, 'active', ?, ?, ?, ?)",
                (title, detail.strip(), _clamp_priority(priority), source.strip() or "user", note, now, now),
            )
            self._conn.commit()
            goal_id = int(cursor.lastrowid)
        return self.get(goal_id) or {}

    def get(self, goal_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM goals WHERE id = ?", (int(goal_id),)).fetchone()
        return dict(row) if row else None

    def list(self, status: str = "active", limit: int = 20) -> list[dict[str, Any]]:
        """默认按“优先级高 + 最久没推进”排序，这就是每天先干哪个的口径。"""
        sql = "SELECT * FROM goals"
        params: list[Any] = []
        if status != "all":
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY priority DESC, last_advance_at ASC, id ASC LIMIT ?"
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def update(
        self,
        goal_id: int,
        *,
        title: str | None = None,
        detail: str | None = None,
        priority: int | None = None,
        status: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        if status is not None and status not in STATUSES:
            raise ValueError(f"未知目标状态：{status}")
        fields: list[tuple[str, Any]] = []
        if title is not None:
            fields.append(("title", title.strip()))
        if detail is not None:
            fields.append(("detail", detail.strip()))
        if priority is not None:
            fields.append(("priority", _clamp_priority(priority)))
        if status is not None:
            fields.append(("status", status))
        if note is not None:
            fields.append(("note", note))
        fields.append(("updated_at", time.time()))
        with self._lock:
            for name, value in fields:
                self._conn.execute(f"UPDATE goals SET {name} = ? WHERE id = ?", (value, int(goal_id)))
            self._conn.commit()
        return self.get(goal_id) or {}

    def drop(self, goal_id: int) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE goals SET status = 'dropped', updated_at = ? WHERE id = ?",
                (time.time(), int(goal_id)),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    # ---------- 步骤 ----------

    def add_step(
        self, goal_id: int, objective: str, acceptance: str = "", seq: int | None = None
    ) -> dict[str, Any]:
        objective = objective.strip()
        if not objective:
            raise ValueError("步骤目标不能为空")
        with self._lock:
            if seq is None:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 AS next FROM goal_steps WHERE goal_id = ?",
                    (int(goal_id),),
                ).fetchone()
                seq = int(row["next"])
            self._conn.execute(
                "INSERT INTO goal_steps(goal_id, seq, objective, acceptance, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (int(goal_id), int(seq), objective, acceptance.strip(), time.time()),
            )
            self._conn.commit()
            step_id = int(self._conn.execute("SELECT MAX(id) AS id FROM goal_steps").fetchone()["id"])
        return self.get_step(step_id) or {}

    def get_step(self, step_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM goal_steps WHERE id = ?", (int(step_id),)).fetchone()
        return dict(row) if row else None

    def steps(self, goal_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM goal_steps WHERE goal_id = ? ORDER BY seq, id", (int(goal_id),)
            ).fetchall()
        return [dict(row) for row in rows]

    def _cooling(self, goal_id: int, step_id: int | None) -> bool:
        """该步骤刚失败过且仍在冷却窗口内：返回 True，避免原地重开。"""
        if not self.dedupe_seconds:
            return False
        cutoff = time.time() - self.dedupe_seconds
        with self._lock:
            row = self._conn.execute(
                "SELECT verdict, ts FROM autonomy_runs WHERE goal_id=? AND "
                "(step_id IS ? OR (step_id IS NULL AND ? IS NULL)) "
                "ORDER BY ts DESC LIMIT 1",
                (goal_id, step_id, step_id),
            ).fetchone()
        return bool(row) and row["verdict"] == "no_progress" and float(row["ts"]) >= cutoff

    def next_task(self, goal_id: int) -> dict[str, Any] | None:
        """下一步：先做没完成的步骤；全部做完但目标未验收时，给一张“收口”任务卡。"""
        goal = self.get(goal_id)
        if goal is None:
            return None
        for step in self.steps(goal_id):
            if step["status"] in ("pending", "running", "failed"):
                if self._cooling(goal_id, step["id"]):
                    continue
                return {
                    "goal_id": goal["id"],
                    "goal_title": goal["title"],
                    "step_id": step["id"],
                    "seq": step["seq"],
                    "task": _task_text(goal["title"], step["objective"], step["acceptance"]),
                    "acceptance": step["acceptance"],
                }
        if not self.steps(goal_id):
            return {
                "goal_id": goal["id"],
                "goal_title": goal["title"],
                "step_id": None,
                "seq": 1,
                "task": _task_text(goal["title"], goal["detail"] or goal["title"], ""),
                "acceptance": "",
            }
        return None

    # ---------- 决策 ----------

    def pick(self) -> dict[str, Any] | None:
        """选今天推进的目标：active、没卡住、优先级高且最久没推进。"""
        goals = self.list("active", limit=10)
        for goal in goals:
            if self.next_task(goal["id"]) is not None:
                return goal
        return None

    def plan(self) -> dict[str, Any] | None:
        goal = self.pick()
        if goal is None:
            return None
        return {"goal": goal, "task": self.next_task(goal["id"])}

    # ---------- 结果回写 ----------

    def record(
        self,
        goal_id: int,
        verdict: str,
        summary: str = "",
        *,
        session_id: str = "",
        step_id: int | None = None,
    ) -> dict[str, Any]:
        if verdict not in VERDICTS:
            raise ValueError(f"未知判定：{verdict}")
        now = time.time()
        goal = self.get(goal_id)
        if goal is None:
            raise ValueError("目标不存在")
        progress = int(goal["progress"])
        stall = int(goal["stall_count"])
        status = goal["status"]

        if verdict == "budget_stop":
            # 预算到顶属正常收敛：不计无进展、不结步骤、不把目标卡死
            pass
        elif verdict in ("advanced", "done"):
            progress = min(95 if verdict == "advanced" else 100, progress + 10)
            stall = 0
            if step_id is not None:
                self._finish_step(step_id, "verified" if verdict == "advanced" else "verified", summary, session_id, now)
        else:
            stall += 1
            if step_id is not None:
                self._finish_step(step_id, "failed", summary, session_id, now)
            if stall >= STALL_LIMIT and status == "active":
                status = "blocked"
                self.add_gap(goal_id, f"连续 {stall} 轮无进展：{summary or '无摘要'}")

        all_verified = self._all_steps_verified(goal_id)
        if all_verified and self.steps(goal_id):
            status = "done"
            progress = 100
        elif verdict == "done":
            # 还有步骤没结：只算这一步推进，不把整目标判完成（否则数字是假的）
            progress = min(95, progress)
            status = goal["status"]

        with self._lock:
            self._conn.execute(
                "UPDATE goals SET progress = ?, stall_count = ?, status = ?, last_advance_at = ?, "
                "updated_at = ? WHERE id = ?",
                (progress, stall, status, now if verdict in ("advanced", "done") else goal["last_advance_at"], now, int(goal_id)),
            )
            self._conn.execute(
                "INSERT INTO autonomy_runs(goal_id, step_id, session_id, verdict, summary, ts) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (int(goal_id), step_id, session_id, verdict, summary, now),
            )
            self._conn.commit()
        return self.get(goal_id) or {}

    def _finish_step(
        self, step_id: int, status: str, evidence: str, session_id: str, now: float
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE goal_steps SET status = ?, evidence = ?, session_id = ?, finished_at = ? WHERE id = ?",
                (status, evidence, session_id, now, int(step_id)),
            )
            self._conn.commit()

    def _all_steps_verified(self, goal_id: int) -> bool:
        steps = self.steps(goal_id)
        return bool(steps) and all(step["status"] == "verified" for step in steps)

    # ---------- 能力缺口 ----------

    def add_gap(self, goal_id: int | None, symptom: str) -> dict[str, Any]:
        with self._lock:
            self._conn.execute(
                "INSERT INTO capability_gaps(goal_id, symptom, created_at) VALUES (?, ?, ?)",
                (int(goal_id) if goal_id is not None else None, symptom.strip(), time.time()),
            )
            self._conn.commit()
            gap_id = int(self._conn.execute("SELECT MAX(id) AS id FROM capability_gaps").fetchone()["id"])
        return self.get_gap(gap_id) or {}

    def get_gap(self, gap_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM capability_gaps WHERE id = ?", (int(gap_id),)).fetchone()
        return dict(row) if row else None

    def gaps(self, status: str = "open", limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            if status == "all":
                rows = self._conn.execute(
                    "SELECT * FROM capability_gaps ORDER BY created_at DESC LIMIT ?", (int(limit),)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM capability_gaps WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
        return [dict(row) for row in rows]

    def resolve_gap(self, gap_id: int) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE capability_gaps SET status = 'fixed', resolved_at = ? WHERE id = ?",
                (time.time(), int(gap_id)),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    # ---------- 汇总 ----------

    def status(self) -> dict[str, Any]:
        with self._lock:
            counts = {
                row["status"]: row["count"]
                for row in self._conn.execute(
                    "SELECT status, COUNT(*) AS count FROM goals GROUP BY status"
                ).fetchall()
            }
            open_gaps = self._conn.execute(
                "SELECT COUNT(*) AS count FROM capability_gaps WHERE status = 'open'"
            ).fetchone()["count"]
            today = self._conn.execute(
                "SELECT COUNT(*) AS count FROM autonomy_runs WHERE ts >= ?",
                (time.time() - 86400,),
            ).fetchone()["count"]
        return {
            "goals": counts,
            "open_gaps": int(open_gaps),
            "runs_24h": int(today),
            "next": self.plan(),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _clamp_priority(value: int) -> int:
    return max(1, min(5, int(value)))


def _task_text(title: str, objective: str, acceptance: str) -> str:
    parts = [f"推进目标「{title}」：{objective}"]
    if acceptance:
        parts.append(f"验收标准：{acceptance}")
    parts.append("做完给出可核验产物（文件路径或关键结果数字），做不到就如实说明卡点，不要假报完成。")
    return "\n".join(parts)

"""审批中心：把“高危操作”变成一条可弹窗、可推送、可一键放行的请求。

对标顶尖 Agent 的做法：全自动跑，只在动手前弹一次确认，人点“允许”就继续，不需要审代码、审方案。
非交互场景（定时任务 / 无头运行）不再直接拒绝，而是落一条待确认请求并阻塞等待：
- 控制台 / 飞书收到卡片后点允许或驳回；
- 超时未决 → 按拒绝处理，任务带着“未获授权”的说明收尾，不假装成功；
- 每条请求带一次性 token，决策幂等，全程留痕。
"""

from __future__ import annotations

import asyncio
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .db import connect as connect_db

_SCHEMA = """
CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL DEFAULT '',
    tool TEXT NOT NULL,
    args_summary TEXT NOT NULL DEFAULT '',
    risk TEXT NOT NULL DEFAULT 'L2',
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    token TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    decided_at REAL NOT NULL DEFAULT 0,
    decided_by TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status, created_at);
"""

STATUSES = ("pending", "approved", "denied", "expired")


class ApprovalStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = connect_db(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def create(
        self,
        tool: str,
        reason: str,
        *,
        session_id: str = "",
        args_summary: str = "",
        risk: str = "L2",
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        now = time.time()
        token = secrets.token_urlsafe(8)
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO approvals(session_id, tool, args_summary, risk, reason, status, token, "
                "created_at, expires_at) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (session_id, str(tool), args_summary, str(risk), reason, token, now, now + float(timeout)),
            )
            self._conn.commit()
            request_id = int(cursor.lastrowid)
        return self.get(request_id) or {}

    def get(self, request_id: int) -> dict[str, Any] | None:
        self._sweep()
        with self._lock:
            row = self._conn.execute("SELECT * FROM approvals WHERE id = ?", (int(request_id),)).fetchone()
        return dict(row) if row else None

    def list(self, status: str = "pending", limit: int = 20) -> list[dict[str, Any]]:
        self._sweep()
        sql = "SELECT * FROM approvals"
        params: list[Any] = []
        if status != "all":
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def decide(self, request_id: int, allow: bool, *, token: str = "", by: str = "user", note: str = "") -> dict[str, Any]:
        """一键放行/驳回；幂等：已决的请求不会被第二次点击改写。"""
        request = self.get(request_id)
        if request is None:
            raise ValueError("审批请求不存在")
        if request["status"] != "pending":
            return request
        if token and token != request["token"]:
            raise ValueError("令牌不匹配：拒绝执行这次决策")
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE approvals SET status = ?, decided_at = ?, decided_by = ?, note = ? "
                "WHERE id = ? AND status = 'pending'",
                ("approved" if allow else "denied", now, by, note, int(request_id)),
            )
            self._conn.commit()
        return self.get(request_id) or {}

    def pending_digest(self, limit: int = 5) -> str:
        """一行摘要，供每日汇报列出待批项（手机端读这一行就能回口令放行）。"""
        rows = self.list("pending")[:limit]
        if not rows:
            return ""
        parts = [
            f"#{r['id']} {r['tool']}（剩 {max(0, int(r['expires_at'] - time.time()))}s）"
            for r in rows
        ]
        return "｜".join(parts)

    async def wait(self, request_id: int, timeout: float | None = None, interval: float = 0.5) -> str:
        """阻塞到有人点、或超时。超时交给 _sweep 统一置 expired，返回 expired。"""
        started = time.time()
        while True:
            request = self.get(request_id)
            if request is None:
                return "expired"
            if request["status"] != "pending":
                return str(request["status"])
            budget = float(timeout) if timeout is not None else max(0.0, request["expires_at"] - time.time())
            if time.time() - started >= budget:
                return "expired"
            await asyncio.sleep(min(interval, 2.0))
            if time.time() > request["expires_at"]:
                self._sweep()
                return "expired"

    def _sweep(self) -> int:
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE approvals SET status = 'expired' WHERE status = 'pending' AND expires_at < ?",
                (time.time(),),
            )
            self._conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def summarize_arguments(arguments: dict[str, Any] | None, limit: int = 400) -> str:
    """审批卡片只给人看关键参数，不把整段载荷铺开。"""
    if not arguments:
        return ""
    parts = []
    for key, value in list(arguments.items())[:8]:
        text = repr(value)
        if len(text) > 80:
            text = text[:77] + "..."
        parts.append(f"{key}={text}")
    summary = "，".join(parts)
    return summary[:limit]

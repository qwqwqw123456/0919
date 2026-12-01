"""对话即控制台：高危动作挂起、落库、等下一句话恢复。

手机 APP + 云电脑环境里没有可打开的控制台页面（127.0.0.1:8765 到不了手机），
唯一通道是对话框。所以审批不做同步等待：

1. 碰到需要人点头的动作 → 记录 pending_tasks（含原始任务与完整参数）→ 抛 `SuspendHalt`
2. Agent 循环捕获后直接返回一句审批提示，进程退出，**不占算力**
3. 用户下一条消息如果是一句口令（同意 / 拒绝 / 放行 3）→ 决策 + 恢复
4. allow 时给「工具 + 参数指纹」发一张一次性授权，用原任务重跑；该高危调用放行，其余照常
5. 回复里带「以后不用问」→ 把参数范围钉进信任分，同类不再打扰

超时熔断：过期未决的挂起在下一次入口检查时置 `expired`（等同拒绝），不会留死锁。
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from .db import connect
from .journal import ToolJournal
from .outbound import redact  # noqa: F401 - 统一脱敏口径，调用方按需要自行使用

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pending_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL DEFAULT '',
    tool TEXT NOT NULL,
    args_json TEXT NOT NULL DEFAULT '{}',
    args_key TEXT NOT NULL DEFAULT '',
    args_summary TEXT NOT NULL DEFAULT '',
    risk TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    decided_at REAL NOT NULL DEFAULT 0,
    decided_by TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_pending_status ON pending_tasks(status, created_at);

CREATE TABLE IF NOT EXISTS permits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool TEXT NOT NULL,
    args_key TEXT NOT NULL,
    remaining INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_permits_key ON permits(tool, args_key);
"""

# 当前正在跑的任务：(task, session_id)。approver 在深调用链里也能拿到，
# 不用把 task 一路透传成参数。
CURRENT_TASK: ContextVar[dict[str, Any] | None] = ContextVar("agent_current_task", default=None)


class SuspendHalt(Exception):
    """挂起信号：不是错误，是「本轮到此为止，等人点头」。"""

    def __init__(self, pending: dict[str, Any]) -> None:
        super().__init__(f"挂起等待审批 #{pending.get('id')}")
        self.pending = pending

    @property
    def message(self) -> str:
        pending = self.pending
        args = pending.get("args_summary") or "（无参数）"
        return (
            f"⚠️ 安全拦截 #{pending.get('id')}\n"
            f"工具：`{pending.get('tool')}`（{pending.get('risk')}）\n"
            f"原因：{pending.get('reason')}\n"
            f"参数：{args}\n\n"
            f"回复「同意」放行，「拒绝」终止；想给这一类长期开绿灯就说"
            f"「同意，以后这个范围不用问我」。\n"
            f"{int(pending.get('expires_in') or 0)} 秒内不回按拒绝（挂起期间不占算力）。"
        )


_ALLOW = ("同意", "批准", "允许", "放行", "通过", "执行吧", "approve", "allow", "yes", "ok")
_DENY = ("不同意", "拒绝", "驳回", "取消", "别执行", "deny", "reject", "no")
_REMEMBER = ("以后", "不用问", "别再问", "不再提示", "一直允许", "长期允许", "记住")


def parse_decision(text: str) -> dict[str, Any] | None:
    """把一句话解析成决策；不是决策就返回 None（走正常任务）。"""
    raw = (text or "").strip()
    if not raw or len(raw) > 60:
        return None
    lowered = raw.lower()
    # 「不同意」必须先判，否则会被「同意」子串吃掉
    deny = any(word in raw for word in _DENY if not word.isascii()) or any(
        word in lowered for word in _DENY if word.isascii()
    )
    allow = any(word in raw for word in _ALLOW if not word.isascii()) or any(
        word in lowered for word in _ALLOW if word.isascii()
    )
    if not (allow or deny):
        return None
    match = re.search(r"#?(\d+)", raw)
    return {
        "allow": bool(allow and not deny),
        "pending_id": int(match.group(1)) if match else None,
        "remember": any(word in raw for word in _REMEMBER),
        "raw": raw,
    }


class PendingTaskStore:
    """挂起任务 + 一次性授权，同一份 sqlite。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------- 挂起 ----------

    def create(
        self,
        tool: str,
        reason: str,
        *,
        arguments: dict[str, Any] | None = None,
        args_summary: str = "",
        risk: str = "",
        timeout: float = 1800.0,
        task: str = "",
        session_id: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        now = time.time() if now is None else now
        args = dict(arguments or {})
        row = {
            "session_id": session_id,
            "task": task,
            "tool": tool,
            "args_json": json.dumps(args, ensure_ascii=False, default=str),
            "args_key": ToolJournal.key(tool, args),
            "args_summary": args_summary,
            "risk": risk,
            "reason": reason,
            "status": "pending",
            "created_at": now,
            "expires_at": now + max(60.0, float(timeout)),
        }
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO pending_tasks(session_id, task, tool, args_json, args_key, args_summary,"
                " risk, reason, status, created_at, expires_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    row["session_id"], row["task"], row["tool"], row["args_json"], row["args_key"],
                    row["args_summary"], row["risk"], row["reason"], row["status"],
                    row["created_at"], row["expires_at"],
                ),
            )
            self._conn.commit()
            row["id"] = int(cur.lastrowid or 0)
        row["expires_in"] = int(row["expires_at"] - now)
        return row

    def get(self, pending_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pending_tasks WHERE id = ?", (int(pending_id),)
            ).fetchone()
        return self._row(row) if row else None

    def latest_open(self, now: float | None = None) -> dict[str, Any] | None:
        """最近一条还没过期、没被处理的挂起。手机端不会带 session，只能按时间取。"""
        now = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pending_tasks WHERE status = 'pending' AND expires_at >= ? "
                "ORDER BY id DESC LIMIT 1",
                (now,),
            ).fetchone()
        return self._row(row) if row else None

    def find_open(self, tool: str, args_key: str, now: float | None = None) -> dict[str, Any] | None:
        """同一动作是否已经有挂起等在前面——用于无人值守下的去重。"""
        now = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pending_tasks WHERE status = 'pending' AND tool = ? AND args_key = ? "
                "AND expires_at >= ? ORDER BY id DESC LIMIT 1",
                (tool, args_key, now),
            ).fetchone()
        return self._row(row) if row else None

    def list(self, status: str = "pending", limit: int = 20) -> list[dict[str, Any]]:
        sql = "SELECT * FROM pending_tasks"
        params: list[Any] = []
        if status and status != "all":
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row(row) for row in rows]

    def sweep(self, now: float | None = None) -> int:
        """超时熔断：过期未决置 expired，避免下次拿到一个早已无效的挂起。"""
        now = time.time() if now is None else now
        with self._lock:
            cur = self._conn.execute(
                "UPDATE pending_tasks SET status = 'expired', decided_at = ? "
                "WHERE status = 'pending' AND expires_at < ?",
                (now, now),
            )
            self._conn.commit()
        return int(cur.rowcount or 0)

    def decide(
        self,
        pending_id: int,
        allow: bool,
        *,
        by: str = "user",
        note: str = "",
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """决策一次就锁死；allow 同时发一张一次性授权。"""
        now = time.time() if now is None else now
        row = self.get(pending_id)
        if row is None:
            return None
        if row["status"] != "pending":
            return row  # 幂等：已决的不改写
        if row["expires_at"] < now:
            self.sweep(now)
            return self.get(pending_id)
        with self._lock:
            self._conn.execute(
                "UPDATE pending_tasks SET status = ?, decided_at = ?, decided_by = ?, note = ? "
                "WHERE id = ? AND status = 'pending'",
                ("approved" if allow else "denied", now, by, note, int(pending_id)),
            )
            self._conn.commit()
        if allow:
            self.issue_permit(row["tool"], row["args_key"], expires_in=max(300.0, float(row["expires_at"]) - now))
        return self.get(pending_id)

    # ---------- 一次性授权 ----------

    def issue_permit(self, tool: str, args_key: str, *, expires_in: float = 900.0, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            self._conn.execute(
                "INSERT INTO permits(tool, args_key, remaining, created_at, expires_at) VALUES (?,?,1,?,?)",
                (tool, args_key, now, now + expires_in),
            )
            self._conn.commit()

    def consume(self, tool: str, arguments: dict[str, Any], now: float | None = None) -> bool:
        """有额度就吃掉一张并返回 True；策略层据此放行这一次。"""
        now = time.time() if now is None else now
        key = ToolJournal.key(tool, dict(arguments or {}))
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM permits WHERE tool = ? AND args_key = ? AND remaining > 0 "
                "AND expires_at >= ? ORDER BY id LIMIT 1",
                (tool, key, now),
            ).fetchone()
            if row is None:
                return False
            self._conn.execute("UPDATE permits SET remaining = remaining - 1 WHERE id = ?", (row["id"],))
            self._conn.commit()
        return True

    def _row(self, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        try:
            data["arguments"] = json.loads(data.get("args_json") or "{}")
        except json.JSONDecodeError:
            data["arguments"] = {}
        return data


class SuspendApprover:
    """无人值守入口（daemon / 手机）的审批人：落库后挂起本轮，不等、不占算力。

    daemon 的 `Runtime.build(config)` 以前没传 approver，`PermissionPolicy._ask`
    遇到 None 直接 `Decision(False, True, "未配置审批人，已拒绝")`——需要审批的动作
    被静默拒绝，任务永远做不完，autopilot 只能一遍遍重开同一个活。

    这里改走文档里写好的那条路：落到 pending_tasks + `SuspendHalt`，本轮正常结束，
    用户下一条口令（同意 / 拒绝 / 放行 N）恢复。同一动作已有挂起在前时直接复用，
    免得无人值守一轮一轮把表刷爆。
    """

    def __init__(self, db_path: str | Path, timeout: float = 1800.0) -> None:
        self.db_path = Path(db_path)
        self.timeout = float(timeout or 1800.0)

    async def __call__(self, spec: Any, call: Any, reason: str) -> bool:
        ctx = CURRENT_TASK.get() or {}
        args = dict(getattr(call, "arguments", {}) or {})
        store = PendingTaskStore(self.db_path)
        try:
            key = ToolJournal.key(spec.name, args)
            reuse = store.find_open(spec.name, key)
            if reuse is not None:
                raise SuspendHalt(reuse)
            pending = store.create(
                spec.name,
                reason,
                arguments=args,
                args_summary=json.dumps(args, ensure_ascii=False, default=str)[:120],
                risk=str(getattr(getattr(spec, "risk", ""), "value", "") or ""),
                timeout=self.timeout,
                task=str(ctx.get("task") or ""),
                session_id=str(ctx.get("session_id") or ""),
            )
        finally:
            store.close()
        raise SuspendHalt(pending)

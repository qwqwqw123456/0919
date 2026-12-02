from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable
import re

from .db import connect as connect_db

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recipes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task TEXT NOT NULL,
    steps TEXT NOT NULL,
    session_id TEXT,
    uses INTEGER NOT NULL DEFAULT 0,
    fails INTEGER NOT NULL DEFAULT 0,
    verified INTEGER DEFAULT 1,
    created_at REAL NOT NULL
);
"""


class RecipeStore:
    """Records successful tool sequences so repeated tasks replay with zero model calls."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = connect_db(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        # 旧库没有 fails 列：加一次，之后 normalize；加不上说明已有列
        try:
            self._conn.execute("ALTER TABLE recipes ADD COLUMN fails INTEGER NOT NULL DEFAULT 0")
        except sqlite3.OperationalError:
            pass
        # verified：1 通过 oracle、0 判定失败（立即不参与重放）、-1 判不了
        # 历史行默认 1：没被判定过不等于被判失败，不能一刀切废掉。
        try:
            self._conn.execute("ALTER TABLE recipes ADD COLUMN verified INTEGER DEFAULT 1")
        except sqlite3.OperationalError:
            pass
        self._conn.commit()

    # 任务指纹：去掉标点、路径、数字与多余空白后再比，避免「换个目录就认不出」。
    # 只做归一化精确匹配，不做模糊相似度——错配一次重放比多跑一轮模型更贵。
    @staticmethod
    def fingerprint(task: str) -> str:
        text = (task or "").lower()
        text = re.sub(r"[\/][^\s]*", " <path> ", text)
        text = re.sub(r"\d+(\.\d+)?", " <num> ", text)
        text = re.sub(r"[^\w\u4e00-\u9fff<>]+", " ", text)
        return " ".join(text.split())

    @staticmethod
    def _tokens(task: str) -> set[str]:
        """中文字符二元组：不依赖分词，换个目录/数量仍能认出同款任务。"""
        fp = RecipeStore.fingerprint(task).replace("<path>", "").replace("<num>", "")
        compact = fp.replace(" ", "")
        if len(compact) < 4:
            return set()
        return {compact[i : i + 2] for i in range(len(compact) - 1)}

    @staticmethod
    def similarity(a: set[str], b: set[str]) -> float:
        """Dice 系数：同款任务加词/换路径时衰减慢，无关任务仍然接近 0。"""
        if not a or not b:
            return 0.0
        return 2 * len(a & b) / (len(a) + len(b))

    def find(
        self,
        task: str,
        threshold: float = 0.55,
        allowed: Callable[[list[dict[str, Any]]], bool] | None = None,
    ) -> dict[str, Any] | None:
        """找一条没被作废的同款配方；相似度够高、且步骤被调用方认可才复用。"""
        tokens = self._tokens(task)
        if len(tokens) < 3:
            return None
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM recipes WHERE fails = 0 AND verified >= 0 "
                "ORDER BY uses DESC, id DESC LIMIT 300"
            ).fetchall()
        best: dict[str, Any] | None = None
        best_score = 0.0
        for row in rows:
            other = self._tokens(row["task"])
            score = self.similarity(tokens, other)
            if score >= threshold and len(tokens & other) >= 6 and score > best_score:
                try:
                    parsed = json.loads(row["steps"])
                except (TypeError, ValueError):
                    continue
                if allowed is not None and not allowed(parsed):
                    continue
                best, best_score = {**dict(row), "steps": parsed}, score
        if best is None:
            return None
        self.audit_score = best_score
        return best

    def retire(self, recipe_id: int) -> None:
        """重放失败一次就作废：过期经验硬套比没有经验更糟。"""
        with self._lock:
            self._conn.execute(
                "UPDATE recipes SET fails = fails + 1 WHERE id = ?", (recipe_id,)
            )
            self._conn.commit()

    def save(
        self,
        task: str,
        steps: list[dict[str, Any]],
        session_id: str | None = None,
        verified: int = 1,
    ) -> int:
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO recipes(task, steps, session_id, created_at, verified) "
                "VALUES (?, ?, ?, ?, ?)",
                (task, json.dumps(steps, ensure_ascii=False), session_id, time.time(), verified),
            )
            self._conn.commit()
            return int(cursor.lastrowid or 0)

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, task, steps, session_id, uses, created_at FROM recipes "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["step_count"] = len(json.loads(item.pop("steps")))
            out.append(item)
        return out

    def get(self, recipe_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM recipes WHERE id = ?", (recipe_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["steps"] = json.loads(item["steps"])
        return item

    def mark_used(self, recipe_id: int) -> None:
        with self._lock:
            self._conn.execute("UPDATE recipes SET uses = uses + 1 WHERE id = ?", (recipe_id,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

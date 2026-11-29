from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable


def attribute(spans: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """把每次模型调用的 token 归因到"这次调用真正读过的工具"。

    归因依据是 span 里落下的 ``read_tools``：每次 ``_complete`` 前实际执行过哪些工具。
    通常一次调用只读一个工具的结果，token 全额归它；一次读了多个时按个数**均分**，
    并在 ``shared`` 里记下这类调用的次数，避免把估算说成实测。

    ``spans`` 里每项是一条 model span 的 attributes。
    """
    by_tool: dict[str, dict[str, Any]] = {}
    shared = 0
    calls = 0
    prompt = cached = completion = 0
    for attrs in spans:
        prompt_tokens = int(attrs.get("prompt_tokens") or 0)
        completion_tokens = int(attrs.get("completion_tokens") or 0)
        cached_tokens = int(attrs.get("cached_tokens") or 0)
        if prompt_tokens == 0 and completion_tokens == 0:
            continue
        calls += 1
        prompt += prompt_tokens
        cached += cached_tokens
        completion += completion_tokens
        raw_tools = attrs.get("read_tools") if isinstance(attrs.get("read_tools"), list) else attrs.get("tools")
        names = [str(name) for name in raw_tools] if isinstance(raw_tools, list) and raw_tools else ["（无工具）"]
        if len(names) > 1:
            shared += 1
        cost = prompt_tokens + completion_tokens
        share = cost / len(names)
        for name in names:
            row = by_tool.setdefault(name, {"tool": name, "tokens": 0.0, "calls": 0, "cached": 0.0})
            row["tokens"] += share
            row["cached"] += cached_tokens / len(names)
            row["calls"] += 1
    rows = sorted(by_tool.values(), key=lambda row: row["tokens"], reverse=True)
    return {
        "calls": calls,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": completion,
        "cache_hit_rate": round(cached / prompt, 4) if prompt else 0.0,
        "shared_calls": shared,
        "by_tool": rows,
    }


def load_spans(db_path: str | Path, since: float | None = None) -> list[dict[str, Any]]:
    """读 model span 的属性；since 为时间下界（epoch 秒）。取不到就是空列表，不猜。"""
    path = Path(db_path)
    if not path.exists():
        return []
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        sql = "SELECT attributes FROM spans WHERE kind = 'model'"
        params: tuple[Any, ...] = ()
        if since is not None:
            sql += " AND created_at >= ?"
            params = (float(since),)
        rows = []
        for (raw,) in conn.execute(sql, params):
            try:
                data = json.loads(raw or "{}")
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                rows.append(data)
        return rows
    finally:
        conn.close()

"""修炼状态快照：给控制台用。读的是 train.py 落下的同目录文件。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "data" / "training"


def _load(p: Path, default: Any) -> Any:
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return default


def latest_run() -> dict[str, Any] | None:
    runs = sorted(TRAIN_DIR.glob("run-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not runs:
        return None
    return _load(runs[0], None)


def snapshot() -> dict[str, Any]:
    run = latest_run() or {}
    rules = _load(TRAIN_DIR / "rules.json", [])
    cands = _load(TRAIN_DIR / "candidates.json", [])
    runs = list(TRAIN_DIR.glob("run-*.json"))
    applied_total = 0
    for r in runs:
        d = _load(r, {}) or {}
        applied_total += int(d.get("applied", 0))
    return {
        "ok": True,
        "rounds": len(runs),
        "applied_total": applied_total,
        "last": {k: run.get(k) for k in
                 ("ts", "ts_human", "mode", "scanned_logs", "errors", "findings",
                  "applied", "skipped", "candidates", "elapsed_ms")} if run else None,
        "results": (run.get("results") or [])[:8],
        "rules": [{k: r.get(k) for k in ("id", "name", "hits", "last_hit", "risk")}
                  for r in rules],
        "candidates": len(cands),
        "candidates_list": cands[-5:],
    }

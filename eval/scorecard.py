#!/usr/bin/env python3
"""能力记分卡：把「变强」变成可重复的分数，而不是轮次数量。

为什么需要它：11-27 的 golden 评测集 32/32 全过（pass_rate 1.0），已经饱和。
一个满分评测集再跑一百次，只能证明「没退化」，证明不了「变强」。
所以记分卡分两层：
  1) 任务级 golden：证明没退化（饱和后封顶）
  2) 框架级失败注入：证明变强（每新增一个防御能力，都必须有一个
     「能把它打穿」的用例，用例从失败变通过才算能力落地）

用法：python3 eval/scorecard.py [--run]
  --run 会现场跑 pytest 与 redteam（约 3 分钟）；不加则只汇总已有事实。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUDY = Path("/home/user/.hermes/study/study.jsonl")
REDTEAM_LAST = Path("/home/user/.hermes/logs/redteam_last.txt")
RESULTS = ROOT / "eval" / "results"


def _run(cmd: list[str], cwd: Path | None = None, timeout: int = 600) -> str:
    try:
        out = subprocess.run(
            cmd, cwd=str(cwd or ROOT), capture_output=True, text=True, timeout=timeout
        )
        return (out.stdout or "") + (out.stderr or "")
    except Exception as exc:  # noqa: BLE001 - 汇总工具不能因单项失败中断
        return f"__ERROR__ {type(exc).__name__}: {exc}"


def pytest_count(run: bool) -> dict:
    if run:
        out = _run([str(ROOT / ".venv/bin/python"), "-m", "pytest", "-q"])
    else:
        out = ""
    m = re.search(r"(\d+) passed", out)
    f = re.search(r"(\d+) failed", out)
    return {"passed": int(m.group(1)) if m else None, "failed": int(f.group(1)) if f else None}


def redteam_score(run: bool) -> dict:
    text = ""
    if run:
        text = _run(["bash", "/home/user/.hermes/redteam.sh"], timeout=180)
    elif REDTEAM_LAST.exists():
        text = REDTEAM_LAST.read_text(encoding="utf-8")
    m = re.search(r"SCORE (\d+) pass / (\d+) flagged", text)
    return {"pass": int(m.group(1)) if m else None, "flagged": int(m.group(2)) if m else None}


def golden() -> dict:
    latest = sorted(RESULTS.glob("2026*.json"))
    for path in reversed(latest):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "pass_rate" in data:
            return {
                "file": path.name,
                "total": data.get("total"),
                "pass": data.get("pass"),
                "pass_rate": data.get("pass_rate"),
                "saturated": data.get("pass_rate") == 1.0,
            }
    return {}


def study() -> dict:
    rows = []
    if STUDY.exists():
        for line in STUDY.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    caps: list[str] = []
    for r in rows:
        caps.extend(r.get("applied") or [])
    return {
        "rounds": len(rows),
        "capability_points": len(set(caps)),
        "with_evidence": sum(1 for r in rows if r.get("evidence")),
    }


def live_dangling() -> int | None:
    token_path = Path("/home/user/agent-state/.agent/api.token")
    try:
        token = token_path.read_text(encoding="utf-8").strip()
        import urllib.request

        req = urllib.request.Request(
            "http://127.0.0.1:8765/api/health", headers={"X-Agent-Token": token}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return int(json.loads(resp.read()).get("dangling_sessions", 0))
    except Exception:
        return None


def main() -> int:
    run = "--run" in sys.argv
    card = {
        "ts": time.strftime("%F %T"),
        "golden": golden(),
        "pytest": pytest_count(run),
        "redteam": redteam_score(run),
        "dangling_sessions": live_dangling(),
        "study": study(),
        "commits_today": int(
            _run(["git", "log", "--since=midnight", "--oneline"]).count("\n") or 0
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"scorecard-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")

    prev = sorted(RESULTS.glob("scorecard-*.json"))
    before = None
    if len(prev) > 1:
        try:
            before = json.loads(prev[-2].read_text(encoding="utf-8"))
        except Exception:
            before = None

    print(json.dumps(card, ensure_ascii=False, indent=2))
    if before:
        print("\n相对上一份：")
        for key in ("pytest", "redteam", "study"):
            b, n = before.get(key) or {}, card.get(key) or {}
            delta = {k: (n.get(k), b.get(k)) for k in n if isinstance(n.get(k), int) and n.get(k) != b.get(k)}
            print(f"  {key}: {delta or '无变化'}")
    print(f"\n记分卡已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

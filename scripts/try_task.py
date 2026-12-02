"""一行式线上探针：发任务、等结果、打印 会话/状态/答案首行。

用法：.venv/bin/python scripts/try_task.py "<任务>" [超时秒=180]
token 从 .env.local 的 AGENT_AUTH_TOKEN 读，端口默认 8765。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8765"


def _token() -> str:
    root = Path(__file__).resolve().parents[1]
    for line in (root / ".env.local").read_text().splitlines():
        if line.startswith("AGENT_AUTH_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("AGENT_AUTH_TOKEN 未配置")


def _call(path: str, token: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def main() -> None:
    task = sys.argv[1]
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else 180.0
    token = _token()
    started = _call("/api/run", token, {"task": task})
    sid = started["session_id"]
    began = time.time()
    status = "started"
    while time.time() - began < limit:
        time.sleep(1.5)
        detail = _call(f"/api/sessions/{sid}", token)
        status = detail["session"]["status"]
        if status in ("completed", "failed", "incomplete", "cancelled"):
            break
    answer = (detail["session"].get("result") or "").strip().replace("\n", " ")
    print(f"{sid} {status} {answer[:120]}")


if __name__ == "__main__":
    main()

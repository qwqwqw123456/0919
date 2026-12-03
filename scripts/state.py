#!/usr/bin/env python3
"""生成 docs/STATE.md：把"现在到底有多少东西"从实况量出来，不再靠手写数字。

手写口径必定滞后（GAPS.md 停留在 57 文件 / 258 passed，实际已 88 文件 / 626 passed）。
这个脚本 3 秒内重算一遍，谁看文档都拿到当天的真数。
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "STATE.md"
WORKSPACE = Path(os.environ.get("AGENT_STATE_DIR") or "/home/user/agent-state")


def _py_stats(path: Path) -> tuple[int, int]:
    files = 0
    lines = 0
    for item in path.rglob("*.py"):
        if "__pycache__" in item.parts:
            continue
        files += 1
        try:
            lines += len(item.read_text("utf-8", errors="ignore").splitlines())
        except OSError:
            pass
    return files, lines


def _test_count() -> int:
    try:
        proc = subprocess.run(
            [".venv/bin/python", "-m", "pytest", "--collect-only", "-q"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=90,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    match = re.search(r"(\d+) tests? collected", proc.stdout + proc.stderr)
    return int(match.group(1)) if match else 0


def _token() -> str:
    env = ROOT / ".env.local"
    if env.exists():
        for line in env.read_text("utf-8", errors="ignore").splitlines():
            if line.startswith("AGENT_AUTH_TOKEN="):
                return line.split("=", 1)[1].strip()
    return ""


def _tools() -> tuple[int, dict[str, int]]:
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:8765/api/tools",
            headers={"Authorization": f"Bearer {_token()}"},
        )
        data = json.load(urllib.request.urlopen(req, timeout=5))
    except Exception:  # noqa: BLE001 - 服务没起来就只报总数 0，不阻断生成
        return 0, {}
    items = data.get("tools", data if isinstance(data, list) else []) if isinstance(data, dict) else data
    kinds: dict[str, int] = {}
    for item in items:
        kind = str((item or {}).get("kind") or (item or {}).get("source") or "other")
        kinds[kind] = kinds.get(kind, 0) + 1
    return len(items), kinds


def _toolbox() -> tuple[int, int]:
    """工具箱登记口径：登记总数与"entry 真在 PATH 里"的可执行数。"""
    import shutil

    try:
        import yaml

        data = yaml.safe_load((ROOT / "toolbox.yaml").read_text("utf-8")) or {}
    except Exception:  # noqa: BLE001 - 目录缺失只报 0，不阻断生成
        return 0, 0
    items = [t for t in (data.get("tools") or []) if isinstance(t, dict)]
    ready = sum(
        1 for t in items if t.get("status") == "ok" and shutil.which(str(t.get("entry") or ""))
    )
    return len(items), ready


def _sessions() -> tuple[int, dict[str, int]]:
    db = WORKSPACE / ".agent" / "agent.db"
    if not db.exists():
        return 0, {}
    conn = sqlite3.connect(db)
    try:
        rows = list(conn.execute("select status, count(*) from sessions group by status"))
    finally:
        conn.close()
    return sum(n for _, n in rows), {status: n for status, n in rows}


def _skills() -> tuple[int, int]:
    base = WORKSPACE / "skills"
    if not base.is_dir():
        return 0, 0
    dirs = [d for d in base.iterdir() if d.is_dir()]
    executable = sum(1 for d in dirs if any(d.rglob("*.py")) or any(d.rglob("*.sh")))
    return len(dirs), executable


def _git() -> tuple[str, str, int]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()

    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    head = run("rev-parse", "--short", "HEAD")
    ahead = run("rev-list", "--count", f"origin/{branch}..HEAD")
    return branch, head, int(ahead or 0)


def main() -> int:
    files, lines = _py_stats(ROOT / "src" / "doubao_agent")
    tfiles, tlines = _py_stats(ROOT / "tests")
    tests = _test_count()
    tools, kinds = _tools()
    sessions, statuses = _sessions()
    skills, exec_skills = _skills()
    tb_total, tb_ready = _toolbox()
    branch, head, ahead = _git()

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines_out = [
        "# 当前实况 STATE",
        "",
        f"> 自动生成于 {now}，由 `scripts/state.py` 现场测量。**文档里的数字一律以本页为准**，",
        "> 实际调研、评审、汇报引用时不要手写旧口径。",
        "",
        "| 维度 | 实测值 |",
        "| --- | --- |",
        f"| 源码 | {files} 文件 / {lines:,} 行 |",
        f"| 测试 | {tfiles} 文件 / {tlines:,} 行 / **{tests} 条** |",
        f"| 安全工具箱 | {tb_total} 项登记，其中 {tb_ready} 项入口在 PATH（可用） |",
        f"| 在线工具 | {tools} 个" + (f"（{'、'.join(f'{k} {v}' for k, v in sorted(kinds.items()))}）" if kinds else "（服务未响应）") + " |",
        f"| 会话 | {sessions} 条" + (f"（{'、'.join(f'{k} {v}' for k, v in sorted(statuses.items()))}）" if statuses else "") + " |",
        f"| 技能 | {skills} 个目录，其中 {exec_skills} 个带可执行脚本 |",
        f"| 分支 | `{branch}` @ `{head}`，领先 origin {ahead} 个提交 |",
        "",
        "## 已知滞后文档",
        "",
        "- `GAPS.md` / `ARCHITECTURE.md` / `REVIEW.md` / `SKILLS-TOOLS.md` 写于 11 月下旬，",
        "  其中的文件数、行数、测试数已失效；结论方向仍可参考，数量与状态查本页。",
        "",
    ]
    OUT.write_text("\n".join(lines_out), "utf-8")
    print(f"已写 {OUT}：{files} 文件/{lines} 行，{tests} 测试，{tools} 工具，{skills} 技能")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

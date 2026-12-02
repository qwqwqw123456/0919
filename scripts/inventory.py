#!/usr/bin/env python3
"""生成 docs/SKILLS-TOOLS.md：工具与技能总账，全部现场测量。

旧版停留在「212 技能 / 25 工具」，实际早已 170 / 52；手写总账必然过期，
改成脚本生成，谁要总数就跑一遍。
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "SKILLS-TOOLS.md"
WORKSPACE = Path(os.environ.get("AGENT_STATE_DIR") or "/home/user/agent-state")


def _token() -> str:
    env = ROOT / ".env.local"
    if env.exists():
        for line in env.read_text("utf-8", errors="ignore").splitlines():
            if line.startswith("AGENT_AUTH_TOKEN="):
                return line.split("=", 1)[1].strip()
    return ""


def _tools() -> list[dict]:
    req = urllib.request.Request(
        "http://127.0.0.1:8765/api/tools", headers={"Authorization": f"Bearer {_token()}"}
    )
    data = json.load(urllib.request.urlopen(req, timeout=8))
    return data if isinstance(data, list) else data.get("tools", [])


def _skills() -> list[Path]:
    base = WORKSPACE / "skills"
    if not base.is_dir():
        return []
    return sorted(d for d in base.iterdir() if d.is_dir())


def _entries() -> list[Path]:
    """能真跑起来的技能：目录里带 .py/.sh 的可执行入口。"""
    return [d for d in _skills() if any(d.rglob("*.py")) or any(d.rglob("*.sh")) or any(d.rglob("*.js"))
            or any(d.rglob("*.mjs")) or any(d.rglob("*.ts"))]


def _git() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20
    ).stdout.strip()


def main() -> int:
    tools = _tools()
    skills = _skills()
    entries = _entries()
    groups: dict[tuple[str, str], list[dict]] = {}
    for tool in tools:
        key = (str(tool.get("source") or "?"), str(tool.get("kind") or "?"))
        groups.setdefault(key, []).append(tool)

    risks: dict[str, int] = {}
    for tool in tools:
        risks[str(tool.get("risk") or "?")] = risks.get(str(tool.get("risk") or "?"), 0) + 1

    lines = [
        "# 工具与技能总账",
        "",
        f"> 自动生成于 {datetime.now().strftime('%Y-%m-%d %H:%M')}，HEAD `{_git()}`；由 `scripts/inventory.py` 现场测量。",
        "> 手工维护的总账一定会过期，这个文件请重新生成，不要改数字。",
        "",
        "## 一、工具",
        "",
        f"在线 **{len(tools)}** 个，按来源/类型分组；风险分布 "
        + "、".join(f"{k} {v}" for k, v in sorted(risks.items())),
        "",
        "| 来源 | 类型 | 数量 | 工具 |",
        "| --- | --- | --- | --- |",
    ]
    for (source, kind), items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        names = "、".join(f"`{i['name']}`" for i in items)
        lines.append(f"| `{source}` | {kind} | {len(items)} | {names} |")

    lines += [
        "",
        "## 二、技能",
        "",
        f"技能目录 **{len(skills)}** 个；其中带可执行入口（.py/.sh/.js/.ts）的 **{len(entries)}** 个，",
        "其余为知识型，靠 `skill.read` 按需读正文，不进工具列表。",
        "",
        "带入口的技能：",
        "",
        "```",
    ]
    lines += [d.name for d in entries]
    lines += [
        "```",
        "",
        "## 三、怎么重算",
        "",
        "```bash",
        ".venv/bin/python scripts/inventory.py   # 重写本文件",
        ".venv/bin/python scripts/state.py       # 重写 docs/STATE.md",
        "```",
        "",
    ]
    OUT.write_text("\n".join(lines), "utf-8")
    print(f"已写 {OUT}：{len(tools)} 工具 / {len(skills)} 技能（{len(entries)} 带入口）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

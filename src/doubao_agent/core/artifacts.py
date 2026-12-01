from __future__ import annotations

import re
from pathlib import Path

# 只认带扩展名的路径样式，避免把普通英文句子里的词当成文件
_PATH_RE = re.compile(
    r"(?:~?/[\w./\-]+|\b[\w.\-]+)[\w./\-]*\.(?:md|csv|tsv|json|jsonl|py|txt|log|png|jpg|jpeg|svg|pdf|xlsx|docx|html)"
)


def claimed_paths(text: str) -> list[str]:
    """从一段汇报里抽出它自称产出的文件路径，按出现顺序去重。"""
    seen: list[str] = []
    for match in _PATH_RE.findall(text or ""):
        item = match.strip()
        if item and item not in seen:
            seen.append(item)
    return seen


def verify_claims(text: str, roots: list[Path]) -> dict[str, object]:
    """核验汇报里声明的产物是否真实存在。

    绝对路径直接查；相对路径（含只有文件名的）在给定 roots 下找。
    返回 ``{"found": [...], "missing": [...], "checked": n}``：missing 非空就说明汇报有水。
    """
    found: list[str] = []
    missing: list[str] = []
    for name in claimed_paths(text):
        expanded = Path(name).expanduser()
        if expanded.is_absolute():
            (found if expanded.exists() else missing).append(name)
            continue
        for root in roots:
            if (Path(root) / name).exists():
                found.append(name)
                break
        else:
            missing.append(name)
    # 第二遍：只报了文件名的（如「同目录 tools_raw.json」），在已找到产物的同目录里再找一次。
    # 否则真落盘了也会被判缺件，把完成动作误判成 no_progress。
    if missing and found:
        dirs = []
        for item in found:
            p = Path(item).expanduser()
            base = p if p.is_absolute() else next(
                (Path(r) / p for r in roots if (Path(r) / p).exists()), None
            )
            if base and base.parent not in dirs:
                dirs.append(base.parent)
        still: list[str] = []
        for name in missing:
            bare = Path(name).name
            if any((d / bare).exists() for d in dirs):
                found.append(name)
            else:
                still.append(name)
        missing = still
    return {"found": found, "missing": missing, "checked": len(found) + len(missing)}

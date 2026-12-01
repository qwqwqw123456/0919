"""删除/覆盖前的兜底：命令里带 rm 家族的，先搬到回收站再放行。

为什么不在 shell 层重写命令：任意命令里的删除可能藏在管道、变量、别名后面，
改写不可靠。这里只做两件确定的事：
1. 明确的批量删除（通配符 / 根目录 / 目标过多）直接拒，并说清楚为什么；
2. 单点删除与覆盖，先把目标复制一份进 `<workspace>/.trash/<时间戳>/` 并记清单，
   命令照常执行——删错了能捞回来。
"""

from __future__ import annotations

import glob
import json
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import Any

_DESTRUCTIVE = {"rm", "rmdir", "unlink", "shred", "truncate"}

# 「自主系统永远不该自己做」的命令级边界：这些不属于「可修一下就好」的范畴，
# 而是会改掉权限模型、抹掉远端历史、或放宽自己的闸门——必须人来做。
_SELF_BOUNDARY_RULES: list[tuple[re.compile, str]] = [
    (
        re.compile(r"^\s*(chmod|chown|chgrp|chattr|setfacl|chcon)\b", re.I),
        "权限迁移不在自主范围：改了权限模型无法自动回退，请人来做",
    ),
    (
        re.compile(r"\bgit\s+push\b[^|;&]*\s(-f|--force(-with-lease)?)(\s|$)", re.I),
        "强推会抹掉远端历史且不可逆，不在自主范围",
    ),
    (
        re.compile(r"\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f)", re.I),
        "git 硬重置/强制清理会丢掉落库，不在自主范围",
    ),
    (
        re.compile(
            r"(policy-rules\.yaml|agent\.yaml|agent\.example\.yaml).*(>>|>|sed\s+-i|tee|cat\s*>)|"
            r"(>>|>|sed\s+-i|tee)\s*[^|;&]*(policy-rules\.yaml|agent\.yaml)",
            re.I,
        ),
        "改安全策略文件等于自己给自己放宽闸门，永不由自主流程改",
    ),
    (
        re.compile(r"\bsudo\b|\bsu\s+-", re.I),
        "提权不在自主范围",
    ),
]


def _self_boundary(command: str) -> str:
    """命中「永不自主」边界时返回理由，否则返回空串。"""
    for pattern, reason in _SELF_BOUNDARY_RULES:
        if pattern.search(command or ""):
            return reason
    return ""
_SHELL_SPLIT = re.compile(r"(\|\||\||;|&&|&|\n)")
_REDIRECT = re.compile(r"(?:>>|>)\s*(\S+)")


def _segments(command: str) -> list[list[str]]:
    out: list[list[str]] = []
    for chunk in _SHELL_SPLIT.split(command):
        if not chunk or _SHELL_SPLIT.fullmatch(chunk):
            continue
        try:
            out.append(shlex.split(chunk, comments=False))
        except ValueError:
            out.append(chunk.split())
    return out


def _resolve(raw: str, workspace: Path) -> Path:
    """相对路径按工作区解析（脚本的 cwd 就是工作区），绝对/家目录路径原样展开。"""
    text = raw.strip().strip("'\"")
    if text.startswith("~"):
        return Path(text).expanduser()
    if text.startswith("/"):
        return Path(text)
    return workspace / text


def _operands(tokens: list[str]) -> list[str]:
    """取命令的非选项参数：跳过 -rf 这类开关，也跳过重定向目标。"""
    found: list[str] = []
    skip_next = False
    for token in tokens[1:]:
        if skip_next:
            skip_next = False
            continue
        if token in {">", ">>", "<"}:
            skip_next = True
            continue
        if token.startswith("-") and not token.startswith("-/"):
            # 形如 -n1000 / -o 的开关，带值的一律按开关处理
            continue
        found.append(token)
    return found


def preflight(command: str, workspace: str | Path, max_targets: int = 50) -> dict[str, Any]:
    """返回 {"blocked", "reason", "backed_up", "trash"}；blocked=True 时调用方应拒这一步。"""
    workspace = Path(workspace).expanduser()
    boundary = _self_boundary(command)
    if boundary:
        return {"blocked": True, "reason": boundary, "backed_up": [], "trash": ""}
    targets: list[str] = []
    # 覆盖写（> file / >> file）也算破坏：先把原文件留一份
    for hit in _REDIRECT.findall(command):
        path = _resolve(hit.replace("$", ""), workspace)
        if path.exists() and path.is_file():
            targets.append(str(path))
    for tokens in _segments(command):
        if not tokens:
            continue
        head = Path(tokens[0]).name
        if head not in _DESTRUCTIVE:
            continue
        targets.extend(_operands(tokens))
    if not targets:
        return {"blocked": False, "reason": "", "backed_up": [], "trash": ""}

    for raw in targets:
        if raw in {"/", "/*", "~", "~/*"} or raw.startswith("/") and raw.rstrip("*") in {"/"}:
            return {
                "blocked": True,
                "reason": f"拒绝对根路径执行删除：{raw}",
                "backed_up": [],
                "trash": "",
            }
        if "*" in raw or "?" in raw:
            matches = [p for p in glob.glob(str(_resolve(raw, workspace))) if Path(p).exists()]
            if len(matches) > max_targets or not matches:
                return {
                    "blocked": True,
                    "reason": f"通配删除 {raw} 命中 {len(matches)} 个目标（上限 {max_targets}），"
                    "请先点名具体路径",
                    "backed_up": [],
                    "trash": "",
                }

    stamp = time.strftime("%Y%m%d-%H%M%S")
    trash = workspace / ".trash" / stamp
    backed: list[str] = []
    for raw in targets:
        for match in glob.glob(str(_resolve(raw, workspace))) or [str(_resolve(raw, workspace))]:
            path = Path(match)
            if not path.exists():
                continue
            if not path.is_relative_to(workspace.expanduser().resolve()) and not path.is_relative_to(
                Path.home()
            ):
                return {
                    "blocked": True,
                    "reason": f"目标在工作区与家目录之外，不自动搬回收站：{path}",
                    "backed_up": backed,
                    "trash": str(trash) if backed else "",
                }
            try:
                trash.mkdir(parents=True, exist_ok=True)
                dest = trash / path.name
                if dest.exists():
                    dest = trash / f"{path.name}.{len(backed)}"
                if path.is_dir():
                    shutil.copytree(path, dest)
                else:
                    shutil.copy2(path, dest)
                backed.append(str(path))
            except Exception as exc:  # noqa: BLE001 - 备不出来就不许删
                return {
                    "blocked": True,
                    "reason": f"回收站备份失败（{path}）：{type(exc).__name__}: {exc}",
                    "backed_up": backed,
                    "trash": str(trash) if backed else "",
                }

    if backed:
        (trash / "manifest.json").write_text(
            json.dumps({"command": command, "targets": backed, "at": time.time()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return {"blocked": False, "reason": "", "backed_up": backed, "trash": str(trash) if backed else ""}

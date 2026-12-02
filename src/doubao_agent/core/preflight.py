"""工具调用前的硬检查。

规划器出计划时已经校验过一遍（validate_plan），但主循环里模型是可以
直接调 script.run_python / run_shell / host.sandbox_execute_bash 的——
历史上 19 次脚本全失败（语法错）、du -a / 扫盘超时，都是这条路漏出去的。
教训只有变成“调用前不放行”才算学到，所以这里把同一套规则下沉到执行层。
"""

from __future__ import annotations

import re
from typing import Any

from .planner import _DANGEROUS, _UNBOUNDED, _UNBOUNDED_RE

_SHELL_TOOLS = frozenset({"script.run_shell", "host.sandbox_execute_bash"})
_CODE_TOOLS = frozenset({"script.run_python", "host.sandbox_execute_code"})

# Python 代码里不用 shell 重定向语法判定（print("a > b") 会被误杀），
# 只认真正的写动作：写模式 open、文件系统改动、shutil 搬运。
_PY_WRITE = re.compile(
    r"open\s*\([^)]*['\"][waxr]?\+?['\"]|open\s*\([^)]*['\"][wa]|"
    r"os\.(?:remove|unlink|rmtree|rename|replace|mkdir|makedirs|chmod)\s*\(|"
    r"shutil\.(?:rmtree|move|copy\w*|make_archive)\s*\(|"
    r"\.(?:write_text|write_bytes|unlink|rename|touch)\s*\("
)

# 配方重放只认“只读探测”：重定向写文件、rm/mv/cp、装包、停服务一律不算只读。
_WRITE_CMD = re.compile(
    r"(?:^|[;&|\n]|&&|\|\|)\s*(?:rm|mv|cp|dd|mkfs\.?\w*|truncate|tee|chmod|chown|chattr|kill|pkill|"
    r"skill|systemctl|service|apt|apt-get|pip|pip3|npm|yarn|curl|wget|ssh|scp|rsync|useradd|passwd)\b",
    re.IGNORECASE,
)
_WRITE_REDIRECT = re.compile(r"(?<![0-9&])>(?!&|=)\s*[^\s|;&>]")

# Python 里 os.walk("/")、Path("/").rglob("*")、glob("/**") 同样是全盘遍历，
# 只是不含 "du -a /" 这种字面串，正则单独兜一层。
_UNBOUNDED_WALK = re.compile(
    r"os\.walk\s*\(\s*[fr]?['\"](?:/|//)['\"]", re.IGNORECASE
)
_UNBOUNDED_PATH = re.compile(
    r"\(\s*[fr]?['\"](?:/|//)['\"]\s*\)\s*\.rglob", re.IGNORECASE
)
_UNBOUNDED_GLOB = re.compile(r"glob\.(?:glob|iglob)\s*\(\s*[fr]?['\"]/?\*\*", re.IGNORECASE)

# `du -a /` 这类写在 argv 列表里也会被执行，不能只查字符串子串
_UNBOUNDED_ARGV = re.compile(
    r"\[\s*['\"]du['\"].*?['\"]-a", re.IGNORECASE | re.DOTALL
)


def _check_text(text: str, *, python: bool) -> str | None:
    if python:
        try:
            compile(text, "<call>", "exec")
        except SyntaxError as exc:
            return (
                f"脚本语法错误（第 {exc.lineno} 行）：{exc.msg}；"
                "先改成能直接运行的完整脚本，别把报错当结论交付。"
            )
    if not text.strip():
        return "内容为空，没有任何可执行部分。" if python else "命令为空。"

    lowered = text.lower()
    for token in _DANGEROUS:
        if token in lowered:
            return f"包含危险操作 `{token}`，禁止执行；改成只读或可逆步骤。"
    for token in _UNBOUNDED:
        if token in text:
            return (
                f"含无界扫描 `{token}`，实测会超时；"
                "限定路径与深度（du -x --max-depth=1 <路径>、os.scandir 单层）。"
            )
    if (
        _UNBOUNDED_RE.search(text)
        or _UNBOUNDED_ARGV.search(text)
        or _UNBOUNDED_WALK.search(text)
        or _UNBOUNDED_PATH.search(text)
        or _UNBOUNDED_GLOB.search(text)
    ):
        return (
            "含无界扫描（du -a / 或 find / 一类），实测会超时；"
            "限定路径与深度（du -x --max-depth=1 <路径>、os.scandir 单层）。"
        )
    return None


def check_readonly(tool: str, arguments: dict[str, Any] | None) -> str | None:
    """配方重放判定：在通用检查之上，再要求命令/代码里没有写动作。"""
    blocker = check(tool, arguments)
    if blocker:
        return blocker
    args = arguments or {}
    if tool in _CODE_TOOLS:
        code = str(args.get("code") or "")
        if _WRITE_CMD.search(code) or _PY_WRITE.search(code):
            return "代码里有写操作（写文件/删除/搬运/装包），不算只读探测，不参与配方重放。"
        return None
    if tool in _SHELL_TOOLS:
        command = str(args.get("command") or args.get("cmd") or "")
        if _WRITE_CMD.search(command) or _WRITE_REDIRECT.search(command):
            return "含写操作（重定向/删除/安装/服务变更），不算只读探测，不参与配方重放。"
    return None


def check(tool: str, arguments: dict[str, Any] | None) -> str | None:
    """返回拦截原因；None 表示放行。只覆盖会直接执行命令/脚本的工具。"""
    args = arguments or {}
    if tool in _CODE_TOOLS:
        return _check_text(str(args.get("code") or ""), python=True)
    if tool in _SHELL_TOOLS:
        command = str(args.get("command") or args.get("cmd") or "")
        return _check_text(command, python=False)
    return None

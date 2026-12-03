"""工具调用前的硬检查。

规划器出计划时已经校验过一遍（validate_plan），但主循环里模型是可以
直接调 script.run_python / run_shell / host.sandbox_execute_bash 的——
历史上 19 次脚本全失败（语法错）、du -a / 扫盘超时，都是这条路漏出去的。
教训只有变成“调用前不放行”才算学到，所以这里把同一套规则下沉到执行层。
"""

from __future__ import annotations

import re
from typing import Any

from .planner import _DANGEROUS, _DANGEROUS_RE, _UNBOUNDED, _UNBOUNDED_RE

_SHELL_TOOLS = frozenset({"script.run_shell", "host.sandbox_execute_bash"})
# L0 语义的工具：它对外承诺“只读探测”，就必须真的只跑只读命令。
_READONLY_BASH = frozenset({"host.sandbox_execute_bash"})

# 只读命令白名单：黑名单永远漏一个，白名单只放“看一眼”的动词。
_READONLY_BIN = frozenset({
    "ls", "cat", "head", "tail", "stat", "file", "du", "df", "ps", "ss", "netstat",
    "free", "uptime", "uname", "id", "whoami", "pwd", "echo", "printf", "wc",
    "grep", "egrep", "fgrep", "find", "sort", "uniq", "cut", "awk", "sed", "tr",
    "nl", "tree", "jq", "lsof", "mount", "lsblk", "blkid", "hostname", "date",
    "test", "true", "false", "readlink", "realpath", "basename", "dirname",
    "md5sum", "sha256sum", "diff", "which", "type", "sleep",
})
# 多词命令只放只读子命令，`git checkout` 这种写操作不在列
_READONLY_SUB = {
    "git": {"status", "log", "diff", "show", "rev-parse", "branch", "remote", "describe", "blame"},
    "systemctl": {"status", "list-units", "show", "is-active", "list-timers"},
    "docker": {"ps", "images", "logs", "inspect", "stats", "version", "info"},
    "journalctl": set(),  # 全部只读
}
# 出网动作：默认全拒，域名要靠人工授权，别让模型自己决定能连哪
_EGRESS_BIN = frozenset({
    "curl", "wget", "ssh", "scp", "sftp", "rsync", "nc", "ncat", "telnet",
    "pip", "pip3", "apt", "apt-get", "npm", "yarn", "pnpm", "gem", "go", "cargo",
})

_SEG_SPLIT = re.compile(r"(\|\||&&|;|\|)")

# 出口策略：默认只允许本机，外部域名必须写进 agent.yaml 的 egress_allow。
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
_URL = re.compile(r"https?://[^\s'\"]+", re.IGNORECASE)
# 不带协议的本机目标（curl 127.0.0.1:8765/api/health）也要认出来
_HOSTPORT = re.compile(r"\b((?:\d{1,3}\.){3}\d{1,3}|localhost)(?::\d+)?(?:/[^\s'\"]*)?", re.I)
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
    if _DANGEROUS_RE.search(text):
        return "包含危险操作 `rm -rf /`（清空根目录），禁止执行；改成只读或可逆步骤。"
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


def _egress_allow() -> set[str]:
    import os

    from .grants import active

    raw = os.environ.get("AGENT_EGRESS_ALLOW", "")
    permanent = {item.strip().lower() for item in raw.split(",") if item.strip()}
    return permanent | set(active())


def _host_of(url: str) -> str:
    body = url.split("//", 1)[-1]
    for sep in ("/", "?", "#", ":"):
        body = body.split(sep, 1)[0]
    return body.strip().lower()


def check_egress(text: str) -> str | None:
    """命令或代码里的出网目标：本机放行，其余必须命中白名单。"""
    allow = _egress_allow()
    for url in _URL.findall(text):
        host = _host_of(url)
        if not host or host in _LOCAL_HOSTS:
            continue
        if not any(host == item or host.endswith("." + item) for item in allow):
            return f"出网目标 `{host}` 未授权：需要联网请把它加进 agent.yaml 的 egress_allow。"
    return None


def _segments(command: str) -> list[str]:
    parts = _SEG_SPLIT.split(command)
    segments = []
    for part in parts:
        stripped = part.strip()
        if not stripped or stripped in ("|", "||", "&&", ";"):
            continue
        # 2>&1、>/dev/null 这类不是命令，直接跳过
        if stripped.startswith("2>") or stripped.startswith(">") or stripped.startswith("<"):
            continue
        segments.append(stripped)
    return segments


def check_readonly_command(command: str) -> str | None:
    """host.sandbox_execute_bash 的硬白名单：只读才放行。

    L0 意味着“看一眼不会改任何东西”。做不到就退回 L1 通道（script.run_shell），
    让这次动作带上写入审计，而不是靠一个“只读”标签糊过去。
    """
    cmd = (command or "").strip()
    if not cmd:
        return "命令为空。"
    # 命令替换能把任意东西塞进一条“看起来只读”的命令里
    if "$(" in cmd or "`" in cmd:
        return "含命令替换（$(...)/反引号），会绕过只读白名单；去掉它或改用 script.run_shell。"
    if re.search(r"(?<![0-9&])>(?!&|=)\s*/?[^\s|;&>]*\S", cmd) and not re.search(r">\s*/dev/null", cmd):
        return "含输出重定向（写文件），改用 script.run_shell 并在会话里说明要写哪个文件。"
    for seg in _segments(cmd):
        tokens = seg.split()
        # 去掉 env 前缀与 sudo
        while tokens and tokens[0] in ("sudo", "env", "time", "nice", "nohup"):
            tokens = tokens[1:]
        if not tokens:
            continue
        head = tokens[0].rsplit("/", 1)[-1]
        if head in _EGRESS_BIN:
            # curl/wget 打本机端口是常规探活：只要目标全是本机就放行，别误伤
            if head in ("curl", "wget"):
                targets = [(_host_of(u) or "") for u in _URL.findall(cmd)] or [
                    m.group(1) for m in _HOSTPORT.finditer(cmd)
                ]
                # 本机探活，或目标已在授权集合内（常驻 egress_allow / 任务级临时授权），才算放行
                allow = _egress_allow()
                if targets and all(
                    t in _LOCAL_HOSTS or any(t == a or t.endswith("." + a) for a in allow)
                    for t in targets
                ):
                    continue
            return f"含出网命令 `{head}`：默认不放行，需要联网请明确申请授权目标。"
        if head not in _READONLY_BIN and head not in _READONLY_SUB:
            return (
                f"`{head}` 不在只读白名单：host.sandbox_execute_bash 只跑只看不改的命令。"
                "需要执行/写文件请改用 script.run_shell（L1，会留审计）。"
            )
        allowed_sub = _READONLY_SUB.get(head)
        if allowed_sub:
            sub = tokens[1] if len(tokens) > 1 else ""
            sub = sub.lstrip("-")
            if sub not in allowed_sub:
                return f"`{head} {sub}` 不是只读子命令，改用 script.run_shell。"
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
        code = str(args.get("code") or "")
        blocker = _check_text(code, python=True)
        if blocker:
            return blocker
        return check_egress(code)
    if tool in _SHELL_TOOLS:
        command = str(args.get("command") or args.get("cmd") or "")
        blocker = _check_text(command, python=False)
        if blocker:
            return blocker
        blocker = check_egress(command)
        if blocker:
            return blocker
        if tool in _READONLY_BASH:
            return check_readonly_command(command)
    return None

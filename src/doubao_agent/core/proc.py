"""子进程统一守卫：环境变量脱敏、CPU 限额、进程组回收。

三处工具出口（script / skill / toolbox）原本各写一套，口径还不一致：
toolbox 传了最小 env，script 完全继承 os.environ，skill 复制后只加两个变量——
意味着 `run_shell` 里一句 `env` 就能把 OPENAI_API_KEY / AGENT_AUTH_TOKEN
原样读进模型上下文，再落进会话库和审计日志。这里统一收口。
"""

from __future__ import annotations

import os
import re
from typing import Any

# 名字里带这些词的环境变量一律不下传（凭据、会话、私钥类）。
_SENSITIVE = re.compile(
    r"(TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY"
    r"|AUTH|COOKIE|SESSION_?ID|BEARER)",
    re.I,
)

# 子进程必须有这几个，否则解释器和包路径全废。
_MUST_KEEP = ("PATH", "HOME", "LANG", "TZ", "TERM", "VIRTUAL_ENV", "PYTHONPATH", "TMPDIR")


def child_env(
    extra: dict[str, str] | None = None,
    *,
    allow: tuple[str, ...] | list[str] = (),
) -> dict[str, str]:
    """构造子进程环境：继承无害变量，剔除凭据类，再叠加调用方显式值。

    allow 里点名的变量即使命中敏感词也照传（确有工具需要读某个 token 时白名单放行）。
    """
    allow_set = set(allow)
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key in allow_set:
            env[key] = value
        elif _SENSITIVE.search(key):
            continue
        else:
            env[key] = value
    for key in _MUST_KEEP:
        if key in os.environ:
            env.setdefault(key, os.environ[key])
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def cpu_guard(seconds: float):
    """pre-exec 钩子：给子进程（及其进程组）套 CPU 时间上限，0 或负数不设限。"""
    if seconds <= 0:
        return None

    def _limit() -> None:
        import resource

        try:
            resource.setrlimit(resource.RLIMIT_CPU, (int(seconds), int(seconds)))
        except (ValueError, OSError):
            pass

    return _limit


def scrub_text(text: str) -> str:
    """兜底脱敏：万一某条工具输出里混进了环境值（如 `printenv`），在进上下文前替换掉。"""
    for key, value in os.environ.items():
        if len(value) < 12 or not _SENSITIVE.search(key):
            continue
        if value in text:
            text = text.replace(value, f"<redacted:{key}>")
    return text


async def kill_group(process: Any) -> None:
    """回收整个进程组，避免 bash / 技能脚本拉起的子进程变成孤儿。"""
    if process.returncode is None:
        try:
            os.killpg(process.pid, 9)
        except (ProcessLookupError, PermissionError):
            try:
                process.kill()
            except ProcessLookupError:
                pass
    try:
        await process.wait()
    except ProcessLookupError:
        pass

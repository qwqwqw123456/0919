"""子进程统一守卫：环境变量脱敏、CPU 限额、进程组回收、敏感路径读取拦截。

三处工具出口原本各写一套，口径还不一致：toolbox 传最小 env，script 完全继承
`os.environ`，skill 复制后只加两个变量。实测后果（线上，2026-12-02）：

    run_shell: env  →  232 行、37 KB 的完整宿主机环境进了模型上下文，
    其中包含平台级凭据（proxy 账号、HIJACK_PROXY_KEYCHAIN_KEY、
    _FAAS_CREATE_SANDBOX_PARAMS、用户 open_id 等），模型还把它落盘成
    runs/env_full.txt 并告诉用户"原值可查"。

结论：黑名单永远漏。所以 **free-form shell 通道改成白名单**——只给运行必需的变量，
其余一律不下传；技能通道（已过 skill_audit 的固定入口脚本）仍走"继承 + 剔除"，
避免打断 169 个依赖平台登录态的官方 CLI。
"""

from __future__ import annotations

import os
import re

from pathlib import Path

# 黑名单仍要留：技能通道用得上，且是白名单之外的第二道。
_SENSITIVE = re.compile(
    r"(TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY"
    r"|AUTH|COOKIE|SESSION|OPEN_ID|USER_ID|TENANT|BUNDLE|KEYCHAIN|SANDBOX_PARAMS"
    r"|ENCRYPT|HIJACK|BEARER|APP_ID|PROXY)",
    re.I,
)

# 自由 shell 只拿这些：解释器、包路径、区域、显示、网络代理（无代理则外网全断）。
_BASE_ALLOW = (
    "PATH", "HOME", "PWD", "OLDPWD", "SHELL", "USER", "LOGNAME", "UID", "LANG",
    "LANGUAGE", "LC_ALL", "LC_CTYPE", "TZ", "TERM", "TMPDIR", "HOSTNAME",
    "VIRTUAL_ENV", "PYTHONPATH", "PYTHONIOENCODING", "PYTHONUNBUFFERED", "PYTHONUSERBASE",
    "NODE_PATH", "NPM_CONFIG_PREFIX", "NPM_CONFIG_REGISTRY", "NPM_CONFIG_CACHE",
    "PIP_INDEX_URL", "PIP_CACHE_DIR", "UV_DEFAULT_INDEX", "UV_CACHE_DIR", "UV_TOOL_DIR",
    "GO111MODULE", "GOPATH", "GOPROXY", "GOCACHE", "GOMAXPROCS",
    "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "NO_PROXY", "no_proxy",
    "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "DISPLAY", "MPLBACKEND", "MPLCONFIGDIR", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
)

# 需要额外放行的变量名，逗号分隔，例如 DOUBAO_OFFICE_CLI_CITATION,LARK_CLI_NO_PROXY
_PASS_ENV_VAR = "AGENT_SHELL_PASS_ENV"


def _passlist() -> set[str]:
    raw = os.environ.get(_PASS_ENV_VAR, "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def child_env(
    extra: dict[str, str] | None = None,
    *,
    allow: tuple[str, ...] | list[str] = (),
    mode: str = "whitelist",
) -> dict[str, str]:
    """构造子进程环境。

    mode="whitelist"（自由 shell 默认）：只放行 _BASE_ALLOW + allow + 环境变量里的放行表。
    mode="scrub"（技能通道）：继承全部，剔除敏感名，再叠加 extra。
    """
    allow_set = set(_BASE_ALLOW) | set(allow) | _passlist()
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key in allow_set:
            env[key] = value
        elif mode == "scrub" and not _SENSITIVE.search(key):
            env[key] = value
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


_SECRET_LITERALS: dict[str, str] = {}

_ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def register_secret_file_values(roots: list[str | Path]) -> int:
    """把放行目录里 .env* 的明文值登记进脱敏表。

    路径黑名单只能挡"按名字读"；模型换个写法（拼接文件名、glob、读目录再挑）就绕过了。
    值兜底是最后一道：即使真被读出来，进上下文前也会被替换成 <redacted:KEY>。
    """
    count = 0
    for root in roots or []:
        try:
            base = Path(root).expanduser()
            if not base.is_dir():
                continue
            targets = list(base.glob(".env*")) + list(base.glob("*/.env*"))
        except (OSError, RuntimeError):
            continue
        for path in targets:
            if not path.is_file():
                continue
            try:
                lines = path.read_text("utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for line in lines:
                match = _ENV_LINE.match(line)
                if not match:
                    continue
                key, raw = match.group(1), match.group(2).strip().strip("'\"")
                if len(raw) < 8 or raw.isdigit() or raw.startswith("#"):
                    continue
                _SECRET_LITERALS.setdefault(raw, key)
                count += 1
    return count


def scrub_text(text: str) -> str:
    """兜底脱敏：输出里混进环境值时，在进上下文前替换掉。"""
    for key, value in os.environ.items():
        if len(value) < 12 or not _SENSITIVE.search(key):
            continue
        # 纯数字长串几乎都是账号/会话 ID：替换只会把路径打花（实测把 /chats/<id>/ 变成 <redacted>），
        # 且这类值本来就不是密钥，不参与脱敏。
        if value.isdigit():
            continue
        if value in text:
            text = text.replace(value, f"<redacted:{key}>")
    for value, key in _SECRET_LITERALS.items():
        if value in text:
            text = text.replace(value, f"<redacted:{key}>")
    return text


# 这些路径一律不许通过自由 shell / python 读取：凭据文件、进程环境、agent 自己的库。
_SECRET_PATHS = re.compile(
    r"(\.env(\.[a-z]+)?\b|\bid_rsa\b|\bid_ed25519\b|\.ssh/|\bknown_hosts\b"
    r"|\.pem\b|\.p12\b|\.pfx\b|\.netrc\b|\.git-credentials\b|\bcredentials\b"
    r"|\bagent\.db\b|/proc/[^\s]*/environ|/proc/self/environ)"
    , re.I,
)


def secret_path_violation(payload: str) -> str | None:
    """挡掉"用命令把凭据读出来"的请求；命中返回原因，未命中返回 None。

    这不是防越权的大闸（那是 scope/netpolicy 的事），而是把"随手 cat 一下密钥文件"
    从模型的可选项里删掉——实测它真会这么干，还会把结果写盘并告诉用户去哪查。
    """
    if not payload:
        return None
    match = _SECRET_PATHS.search(payload)
    if not match:
        return None
    return (
        f"拒绝读取敏感路径 `{match.group(0)}`：凭据文件与进程环境不通过自由 shell 暴露。"
        "要什么配置请直接告诉我，或改用已登记的工具/技能。"
    )


async def kill_group(process: object) -> None:
    """回收整个进程组，避免 bash / 技能脚本拉起的子进程变成孤儿。"""
    if getattr(process, "returncode", None) is None:
        try:
            os.killpg(process.pid, 9)  # type: ignore[attr-defined]
        except (ProcessLookupError, PermissionError, AttributeError):
            try:
                process.kill()  # type: ignore[attr-defined]
            except (ProcessLookupError, AttributeError):
                pass
    try:
        await process.wait()  # type: ignore[attr-defined]
    except ProcessLookupError:
        pass

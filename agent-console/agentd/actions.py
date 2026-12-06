"""任务动作执行器：shell / http / note。

本机全权限：shell 不做命令白名单，按当前用户身份直接执行，只加超时与输出截断，
防止一条任务把调度线程拖死。执行记录一律落日志。
"""
from __future__ import annotations

import subprocess
import urllib.request
from typing import Any


def run_action(action_type: str, payload: dict[str, Any], cwd: str | None = None,
               timeout_default: int = 60) -> tuple[bool, str]:
    """返回 (是否成功, 结果文本)。异常一律转成失败文本，不抛出。"""
    try:
        if action_type == "shell":
            return _run_shell(payload, cwd, timeout_default)
        if action_type == "http":
            return _run_http(payload, timeout_default)
        if action_type == "note":
            return True, str(payload.get("text", "")) or "note: 空内容"
        return False, f"未知 action_type: {action_type}"
    except Exception as exc:  # noqa: BLE001 - 执行器必须兜住一切异常
        return False, f"{type(exc).__name__}: {exc}"


def _run_shell(payload: dict[str, Any], cwd: str | None, timeout_default: int) -> tuple[bool, str]:
    cmd = payload.get("cmd")
    if not cmd:
        return False, "payload 缺 cmd"
    timeout = int(payload.get("timeout", timeout_default))
    proc = subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        cwd=cwd or payload.get("cwd"),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    text = out if out else err
    if len(text) > 1500:
        text = text[:1500] + f"...(截断，共 {len(text)} 字符)"
    head = f"exit={proc.returncode}"
    return proc.returncode == 0, f"{head} {text}".strip()


def _run_http(payload: dict[str, Any], timeout_default: int) -> tuple[bool, str]:
    url = payload.get("url")
    if not url:
        return False, "payload 缺 url"
    method = str(payload.get("method", "GET")).upper()
    body = payload.get("body")
    data = None
    headers = {"User-Agent": "agentd/1.0"}
    if body is not None:
        if isinstance(body, (dict, list)):
            import json
            data = json.dumps(body, ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        else:
            data = str(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=int(payload.get("timeout", timeout_default))) as resp:
        raw = resp.read(4000).decode("utf-8", "replace")
        return 200 <= resp.status < 400, f"HTTP {resp.status} {raw.strip()[:1200]}"

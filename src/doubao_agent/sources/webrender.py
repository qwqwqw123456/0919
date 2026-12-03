"""浏览器兜底门面：只在「必须执行 JS 才出内容」或「要页面留证」时开浏览器。

主路径永远是 HTTP 直连（net.http_probe 那一类）。这里保留 Playwright，
是因为有些页面内容确实只在 JS 跑完才出现；但每次调用都带超时、重试、
失败现场截图，不留挂死进程，也不给"点一下看一眼"的逐步驱动留口子。
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from ..core.preflight import _egress_allow
from ..types import Risk, SourceKind, ToolCall, ToolResult, ToolSpec

_ROOT = Path(__file__).resolve().parents[3]
_CLI = _ROOT / "browser" / "dist" / "cli.js"
_LOCAL = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}

_RENDER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "url": {"type": "string", "description": "http/https 绝对地址"},
        "wait_selector": {"type": "string", "description": "可选：等这个 CSS 选择器出现再取内容"},
        "timeout_ms": {"type": "integer", "minimum": 500, "maximum": 30000, "default": 15000},
        "retries": {"type": "integer", "minimum": 0, "maximum": 3, "default": 1},
        "max_chars": {"type": "integer", "minimum": 200, "maximum": 60000, "default": 8000},
    },
    "required": ["url"],
    "additionalProperties": False,
}

_SHOT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "url": {"type": "string"},
        "timeout_ms": {"type": "integer", "minimum": 500, "maximum": 30000, "default": 15000},
        "retries": {"type": "integer", "minimum": 0, "maximum": 3, "default": 1},
    },
    "required": ["url"],
    "additionalProperties": False,
}


def _host_of(url: str) -> str:
    body = url.split("//", 1)[-1]
    for sep in ("/", "?", "#", ":"):
        body = body.split(sep, 1)[0]
    return body.strip().lower()


def _authorized(url: str) -> str | None:
    host = _host_of(url)
    if not host or host in _LOCAL:
        return None
    allow = _egress_allow()
    if any(host == item or host.endswith("." + item) for item in allow):
        return None
    return f"目标 `{host}` 未授权：开浏览器访问外网同样要在 agent.yaml 的 egress_allow 点名"


class WebRenderSource:
    name = "webrender"

    def __init__(self, workspace: Path | None = None):
        self.workspace = Path(workspace) if workspace else Path(os.environ.get("AGENT_WORKSPACE", "."))

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="web.render",
                description="用 Playwright 渲染页面并取可见文本+截图（HTTP 拿不到 JS 内容时才用）",
                input_schema=_RENDER_SCHEMA,
                kind=SourceKind.BROWSER,
                risk=Risk.READ,
                source=self.name,
                idempotent=True,
            ),
            ToolSpec(
                name="web.screenshot",
                description="对指定 URL 截图留证（带超时、重试与失败现场）",
                input_schema=_SHOT_SCHEMA,
                kind=SourceKind.BROWSER,
                risk=Risk.READ,
                source=self.name,
                idempotent=True,
            ),
        ]

    async def list_tools(self) -> list[ToolSpec]:
        return self.specs()

    async def call_tool(self, call: ToolCall) -> ToolResult:
        args = call.arguments or {}
        if call.name not in ("web.render", "web.screenshot"):
            return ToolResult(call_id=call.call_id, ok=False, error=f"unknown tool: {call.name}")
        deny = _authorized(str(args.get("url") or ""))
        if deny:
            return ToolResult(call_id=call.call_id, ok=False, error=deny)
        if not _CLI.exists():
            return ToolResult(
                call_id=call.call_id,
                ok=False,
                error=f"浏览器执行器未编译：{_CLI}（cd browser && npm i && npx tsc -p tsconfig.json）",
            )
        payload = {
            "action": "render" if call.name == "web.render" else "screenshot",
            "url": args["url"],
            "wait_selector": args.get("wait_selector"),
            "timeout_ms": int(args.get("timeout_ms") or 15000),
            "retries": int(args.get("retries") if args.get("retries") is not None else 1),
            "max_chars": int(args.get("max_chars") or 8000),
            "evidence_dir": str(
                self.workspace / ".agent" / "browser-evidence" / time.strftime("%Y%m%d-%H%M%S")
            ),
        }
        started = time.monotonic()
        try:
            result = await asyncio.to_thread(_run_node, payload)
        except asyncio.TimeoutError:
            return ToolResult(call_id=call.call_id, ok=False, error="浏览器执行器整体超时，已中止")
        elapsed = int((time.monotonic() - started) * 1000)
        if not result.get("ok"):
            return ToolResult(
                call_id=call.call_id,
                ok=False,
                error=str(result.get("error") or "浏览器执行失败"),
                meta={"evidence": result.get("evidence") or [], "attempts": result.get("attempts")},
            )
        meta = {
            "final_url": result.get("final_url"),
            "title": result.get("title"),
            "attempts": result.get("attempts"),
            "evidence": result.get("evidence") or [],
        }
        if call.name == "web.screenshot":
            shots = meta["evidence"]
            return ToolResult(
                call_id=call.call_id,
                ok=True,
                content=f"截图 {len(shots)} 张：{shots[-1] if shots else '无'}",
                elapsed_ms=elapsed,
                meta=meta,
            )
        text = result.get("text") or ""
        return ToolResult(
            call_id=call.call_id,
            ok=True,
            content=json.dumps(
                {"title": result.get("title"), "final_url": result.get("final_url"),
                 "text": text, "evidence": meta["evidence"]},
                ensure_ascii=False,
            ),
            elapsed_ms=elapsed,
            meta=meta,
        )


def _run_node(payload: dict[str, Any]) -> dict[str, Any]:
    import subprocess

    proc = subprocess.run(
        ["node", str(_CLI)],
        input=json.dumps(payload).encode(),
        capture_output=True,
        timeout=45,
    )
    out = proc.stdout.decode("utf-8", "replace").strip().splitlines()
    if not out:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[:200] or "浏览器执行器无输出")
    return json.loads(out[-1])


def webrender_ready() -> bool:
    import shutil

    return _CLI.exists() and shutil.which("node") is not None


def webrender_specs(workspace: Path | None = None) -> list[ToolSpec]:
    return WebRenderSource(workspace).specs()

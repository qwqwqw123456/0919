"""网络执行器的 Python 门面：窄接口 + 授权闸，机械动作交给 Go 二进制。

分层理由：编排/判读留在 Python（模型只在这里出现），海量短连接、连接复用、
并发调度这类纯 IO 交给 engine/bin/netprobe。Python 不再自己写并发。
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path
from typing import Any

from ..core.preflight import _egress_allow
from ..types import Risk, SourceKind, ToolCall, ToolResult, ToolSpec

_BIN = Path(__file__).resolve().parents[3] / "engine" / "bin" / "netprobe"
_LOCAL = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
_MAX_SECONDS = 120

_SCAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "targets": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "IP / 域名 / CIDR（如 10.0.0.0/28），最多 1024 个",
        },
        "ports": {"type": "string", "description": "如 22,80,8000-8100，最多 4096 个"},
        "concurrency": {"type": "integer", "minimum": 1, "maximum": 1024, "default": 128},
        "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 30000, "default": 800},
    },
    "required": ["targets", "ports"],
    "additionalProperties": False,
}

_PROBE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "urls": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "完整 URL，最多 256 条",
        },
        "method": {"type": "string", "enum": ["GET", "HEAD"], "default": "GET"},
        "concurrency": {"type": "integer", "minimum": 1, "maximum": 1024, "default": 32},
        "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 30000, "default": 5000},
        "ignore_tls": {"type": "boolean", "default": False, "description": "自签证书目标才开"},
    },
    "required": ["urls"],
    "additionalProperties": False,
}


def _host_of(url: str) -> str:
    body = url.split("//", 1)[-1]
    for sep in ("/", "?", "#", ":"):
        body = body.split(sep, 1)[0]
    return body.strip().lower()


def _net_part(target: str) -> str:
    """把 10.0.0.0/28 或 host:port 归一成 host，供授权判断。"""
    body = target.strip().lower()
    if "://" in body:
        body = _host_of(body)
    body = body.split("/", 1)[0]
    if ":" in body and not body.count(":") > 1:
        body = body.split(":", 1)[0]
    return body


def _authorized(hosts: list[str]) -> str | None:
    allow = _egress_allow()
    for host in hosts:
        if not host or host in _LOCAL:
            continue
        if any(host == item or host.endswith("." + item) for item in allow):
            continue
        return (
            f"目标 `{host}` 未授权：扫描只能打本机或 agent.yaml 的 egress_allow "
            f"里点名的域名/网段（当前白名单：{sorted(allow) or '空'}）"
        )
    return None


class NetProbeSource:
    name = "netprobe"

    def __init__(self, binary: Path | None = None, max_seconds: int = _MAX_SECONDS):
        self.binary = Path(binary) if binary else Path(os.environ.get("DOUBAO_NETPROBE") or _BIN)
        self.max_seconds = max_seconds

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="net.tcp_scan",
                description="并发 TCP 连通性探测（Go 引擎），返回开放端口与握手耗时",
                input_schema=_SCAN_SCHEMA,
                kind=SourceKind.BUILTIN,
                risk=Risk.READ,
                source=self.name,
                idempotent=True,
            ),
            ToolSpec(
                name="net.http_probe",
                description="并发 HTTP 探测（共享连接池），返回状态码/最终 URL/标题/体积",
                input_schema=_PROBE_SCHEMA,
                kind=SourceKind.BUILTIN,
                risk=Risk.READ,
                source=self.name,
                idempotent=True,
            ),
        ]

    async def list_tools(self) -> list[ToolSpec]:
        return self.specs()

    async def call_tool(self, call: ToolCall) -> ToolResult:
        if call.name == "net.tcp_scan":
            return await self._scan(call)
        if call.name == "net.http_probe":
            return await self._probe(call)
        return ToolResult(call_id=call.call_id, ok=False, error=f"unknown tool: {call.name}")

    async def _scan(self, call: ToolCall) -> ToolResult:
        args = call.arguments or {}
        hosts = [_net_part(t) for t in args["targets"]]
        deny = _authorized(hosts)
        if deny:
            return ToolResult(call_id=call.call_id, ok=False, error=deny)
        payload = {
            "action": "scan",
            "targets": args["targets"],
            "ports": str(args["ports"]),
            "concurrency": int(args.get("concurrency") or 128),
            "timeout_ms": int(args.get("timeout_ms") or 800),
        }
        return await self._run(payload, call.call_id)

    async def _probe(self, call: ToolCall) -> ToolResult:
        args = call.arguments or {}
        urls = [str(u) for u in args["urls"]]
        hosts = [_host_of(u) for u in urls]
        deny = _authorized(hosts)
        if deny:
            return ToolResult(call_id=call.call_id, ok=False, error=deny)
        payload = {
            "action": "probe",
            "urls": urls,
            "method": str(args.get("method") or "GET"),
            "concurrency": int(args.get("concurrency") or 32),
            "timeout_ms": int(args.get("timeout_ms") or 5000),
            "ignore_tls": bool(args.get("ignore_tls") or False),
        }
        return await self._run(payload, call.call_id)

    async def _run(self, payload: dict[str, Any], call_id: str) -> ToolResult:
        binary = self.binary
        if not binary.exists():
            hint = "（可执行 `cd engine && go build -o bin/netprobe ./cmd/netprobe` 重建）"
            return ToolResult(call_id=call_id, ok=False, error=f"Go 执行器不存在：{binary}{hint}")
        if not os.access(binary, os.X_OK):
            return ToolResult(call_id=call_id, ok=False, error=f"执行器没有执行权限：{binary}")

        def run() -> tuple[int, str]:
            import subprocess

            proc = subprocess.run(
                [str(binary)],
                input=json.dumps(payload).encode(),
                capture_output=True,
                timeout=self.max_seconds,
            )
            return proc.returncode, proc.stdout.decode("utf-8", "replace")

        import time

        started = time.monotonic()
        try:
            code, out = await asyncio.to_thread(run)
        except asyncio.TimeoutError:
            return ToolResult(call_id=call_id, ok=False, error=f"执行器超过 {self.max_seconds}s 未返回，已中止")
        elapsed = int((time.monotonic() - started) * 1000)
        try:
            data = json.loads(out.strip().splitlines()[-1] or "{}")
        except (json.JSONDecodeError, IndexError):
            return ToolResult(call_id=call_id, ok=False, error=f"执行器输出无法解析：{out[:200]}")
        if not data.get("ok"):
            return ToolResult(call_id=call_id, ok=False, error=str(data.get("error") or "执行器失败"))
        results = data.get("results") or []
        return ToolResult(
            call_id=call_id,
            ok=True,
            content=json.dumps(data, ensure_ascii=False),
            elapsed_ms=elapsed,
            meta={
                "kind": data.get("kind"),
                "count": data.get("count", len(results)),
                "requested": data.get("requested"),
                "engine": "go/netprobe",
            },
        )


def available() -> bool:
    return _BIN.exists() or bool(os.environ.get("DOUBAO_NETPROBE")) or shutil.which("netprobe") is not None


def netprobe_specs() -> list[ToolSpec]:
    return NetProbeSource().specs()

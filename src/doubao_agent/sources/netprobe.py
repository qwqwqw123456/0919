"""网络执行器的 Python 门面：窄接口 + 授权闸，机械动作交给 Go 二进制。

分层理由：编排/判读留在 Python（模型只在这里出现），海量短连接、连接复用、
并发调度这类纯 IO 交给 engine/bin/netprobe。Python 不再自己写并发。
"""

from __future__ import annotations

import asyncio
import ipaddress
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


# 常见暴露面。不做大字典轰炸：这里只列"漏了就说明配置有问题"的项，
# 真要大字典请走专用工具（ffuf/nuclei），这个执行器不承担爆破。
_DEFAULT_PATHS = [
    "/robots.txt", "/sitemap.xml", "/.git/HEAD", "/.git/config", "/.svn/entries",
    "/.env", "/.env.bak", "/.DS_Store", "/web.config", "/config.php.bak",
    "/backup.zip", "/backup.tar.gz", "/db.sql", "/dump.sql", "/www.zip",
    "/admin/", "/login", "/wp-login.php", "/phpmyadmin/", "/server-status",
    "/actuator", "/actuator/env", "/swagger-ui.html", "/swagger.json", "/api/",
    "/phpinfo.php", "/info.php", "/test.php", "/console", "/debug",
    "/crossdomain.xml", "/README.md", "/LICENSE", "/package.json", "/composer.json",
    "/.well-known/security.txt", "/status", "/health", "/version", "/metrics",
]

_ENUM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "base_url": {"type": "string", "description": "http/https 绝对地址"},
        "paths": {"type": "array", "items": {"type": "string"}, "description": "可选，覆盖默认 40 条"},
        "concurrency": {"type": "integer", "minimum": 1, "maximum": 32, "default": 8},
        "timeout_ms": {"type": "integer", "minimum": 500, "maximum": 30000, "default": 5000},
    },
    "required": ["base_url"],
    "additionalProperties": False,
}


def _host_of(url: str) -> str:
    body = url.split("//", 1)[-1]
    for sep in ("/", "?", "#", ":"):
        body = body.split(sep, 1)[0]
    return body.strip().lower()


def _expand(targets: list[str], limit: int = 1024) -> list[str]:
    """把 CIDR 展开成具体地址。授权必须逐个地址判，不能拿网段头地址顶替整段。"""
    out: list[str] = []
    for raw in targets:
        item = str(raw).strip()
        if not item:
            continue
        if "/" in item:
            net = ipaddress.ip_network(item, strict=False)
            if net.num_addresses > limit:
                raise ValueError(f"{item} 有 {net.num_addresses} 个地址，超过单次上限 {limit}")
            out.extend(str(ip) for ip in net)
        else:
            out.append(item)
        if len(out) > limit:
            raise ValueError(f"目标数超过上限 {limit}")
    return list(dict.fromkeys(out))


def _ip_allowed(host: str, allow: list[str]) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    for item in allow:
        try:
            if "/" in item:
                if ip in ipaddress.ip_network(item, strict=False):
                    return True
            elif ip == ipaddress.ip_address(item):
                return True
        except ValueError:
            continue
    return False


def _authorized(hosts: list[str], scan_allow: list[str]) -> str | None:
    from ..core.grants import active

    allow = _egress_allow() | set(active())
    scan_allow = list(scan_allow) + [item for item in active() if item not in allow]
    for host in hosts:
        if not host or host in _LOCAL:
            continue
        if any(host == item or host.endswith("." + item) for item in allow):
            continue
        if _ip_allowed(host, scan_allow):
            continue
        return (
            f"目标 `{host}` 未授权：只能打本机、egress_allow 点名的域名，"
            f"或 scan_allow 里逐个列出的 IP（当前 scan_allow：{scan_allow or '空'}）"
        )
    return None


class NetProbeSource:
    name = "netprobe"

    def __init__(self, binary: Path | None = None, max_seconds: int = _MAX_SECONDS,
                 scan_allow: list[str] | None = None):
        self.binary = Path(binary) if binary else Path(os.environ.get("DOUBAO_NETPROBE") or _BIN)
        self.max_seconds = max_seconds
        self.scan_allow = list(scan_allow or [])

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
                name="net.http_enum",
                description="路径枚举：探测常见暴露面，软 404 按响应指纹剔除（不做爆破）",
                input_schema=_ENUM_SCHEMA,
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
        if call.name == "net.http_enum":
            return await self._enum(call)
        return ToolResult(call_id=call.call_id, ok=False, error=f"unknown tool: {call.name}")

    async def _scan(self, call: ToolCall) -> ToolResult:
        args = call.arguments or {}
        try:
            hosts = _expand([str(t) for t in args["targets"]])
        except ValueError as exc:
            return ToolResult(call_id=call.call_id, ok=False, error=str(exc))
        deny = _authorized(hosts, self.scan_allow)
        if deny:
            return ToolResult(call_id=call.call_id, ok=False, error=deny)
        payload = {
            "action": "scan",
            # 传展开后的具体地址：Go 不再自己展开网段，授权判断和实际打的地址是同一份
            "targets": hosts,
            "ports": str(args["ports"]),
            "concurrency": int(args.get("concurrency") or 128),
            "timeout_ms": int(args.get("timeout_ms") or 800),
        }
        return await self._run(payload, call.call_id)

    async def _probe(self, call: ToolCall) -> ToolResult:
        args = call.arguments or {}
        urls = [str(u) for u in args["urls"]]
        hosts = [_host_of(u) for u in urls]
        deny = _authorized(hosts, self.scan_allow)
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

    async def _enum(self, call: ToolCall) -> ToolResult:
        args = call.arguments or {}
        base_url = str(args["base_url"]).rstrip("/")
        deny = _authorized([_host_of(base_url)], self.scan_allow)
        if deny:
            return ToolResult(call_id=call.call_id, ok=False, error=deny)
        paths = [str(p) for p in (args.get("paths") or _DEFAULT_PATHS)]
        if len(paths) > 256:
            return ToolResult(call_id=call.call_id, ok=False, error="paths 上限 256 条")
        concurrency = int(args.get("concurrency") or 8)
        timeout_ms = int(args.get("timeout_ms") or 5000)

        # 先打一个必然不存在的路径，拿到"这站怎么报 404"的基线：软 404 站会一律 200，
        # 不做基线对比的话结果里全是假命中。
        import random

        baseline_path = f"/__probe_{random.randint(100000, 999999)}.html"
        base = await self._run(
            {"action": "probe", "urls": [base_url + baseline_path],
             "concurrency": 1, "timeout_ms": timeout_ms}, call.call_id
        )
        if not base.ok:
            return base
        base_row = (json.loads(base.content).get("results") or [{}])[0]
        base_status = base_row.get("status")
        base_len = base_row.get("bytes") or 0
        base_fp = base_row.get("fp") or ""

        run = await self._run(
            {"action": "enum", "base": base_url, "paths": paths,
             "concurrency": concurrency, "timeout_ms": timeout_ms}, call.call_id
        )
        if not run.ok:
            return run
        data = json.loads(run.content)
        hits, soft = [], 0
        for row in data.get("results") or []:
            if row.get("error"):
                continue
            status, size = row.get("status"), row.get("bytes") or 0
            fp = row.get("fp") or ""
            same_page = base_fp and fp == base_fp
            if base_status and status == base_status and (same_page or abs(size - base_len) <= 4):
                soft += 1
                continue
            path = row.get("url", "").replace(base_url, "") or "/"
            hits.append({
                "path": path, "status": status, "bytes": size,
                "location": row.get("title") or None,  # enum 里 title 存的是 Location
            })
        hits.sort(key=lambda x: (x["status"], x["path"]))
        data["results"] = hits
        data["soft_404"] = soft
        data["baseline"] = {"status": base_status, "bytes": base_len}
        return ToolResult(
            call_id=call.call_id,
            ok=True,
            content=json.dumps(data, ensure_ascii=False),
            meta={"kind": "enum", "hits": len(hits), "soft_404": soft, "engine": "go/netprobe"},
        )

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

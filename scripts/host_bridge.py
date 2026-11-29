#!/usr/bin/env python3
"""本地宿主桥：把宿主 MCP(:8091) 适配成本项目约定的 /capabilities + /invoke。

契约（见 src/doubao_agent/sources/bridge.py）：
  GET  {url}/capabilities -> {"capabilities":[{name, description, input_schema, risk, tags}]}
  POST {url}/invoke       <- {"capability": name, "payload": {...}} -> {"result": ...}
  鉴权：Authorization: Bearer <token>（配了 BRIDGE_TOKEN 才校验）

环境变量：HOST_MCP_URL（默认 http://127.0.0.1:8091/mcp）、BRIDGE_PORT（默认 8770）、BRIDGE_TOKEN
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MCP_URL = os.environ.get("HOST_MCP_URL", "http://127.0.0.1:8091/mcp")
BRIDGE_PORT = int(os.environ.get("BRIDGE_PORT", "8770"))
BRIDGE_TOKEN = os.environ.get("BRIDGE_TOKEN", "")

READ_HINTS = ("get", "info", "list", "read", "screenshot", "status", "query", "fetch")
HARD_HINTS = ("shell", "exec", "delete", "remove", "kill", "write_file")


def _risk(name: str) -> str:
    low = name.lower()
    if any(h in low for h in HARD_HINTS):
        return "DESTRUCTIVE"
    if any(h in low for h in READ_HINTS):
        return "READ"
    return "REVERSIBLE"


def _rpc(method: str, params: dict | None = None, rid: int = 1) -> dict:
    body = {"jsonrpc": "2.0", "id": rid, "method": method}
    if params is not None:
        body["params"] = params
    req = urllib.request.Request(
        MCP_URL,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode()
    if "\ndata:" in raw or raw.lstrip().startswith("event:"):
        for line in raw.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
    return json.loads(raw)


def list_capabilities() -> list[dict]:
    tools = (_rpc("tools/list").get("result") or {}).get("tools") or []
    caps = []
    for t in tools:
        meta = (t.get("_meta") or {}).get("_fastmcp") or {}
        caps.append(
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": t.get("inputSchema") or {"type": "object", "properties": {}},
                "risk": _risk(t["name"]),
                "tags": list(meta.get("tags") or ()),
            }
        )
    return caps


def invoke(capability: str, payload: dict) -> object:
    data = _rpc("tools/call", {"name": capability, "arguments": payload or {}})
    if "error" in data:
        raise RuntimeError(data["error"].get("message", "mcp error") if isinstance(data["error"], dict) else str(data["error"]))
    result = data.get("result") or {}
    parts = result.get("content") or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"]
    return "\n".join(texts) if texts else result


class Handler(BaseHTTPRequestHandler):
    server_version = "host-bridge/1.0"

    def _send(self, code: int, obj: object) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        if not BRIDGE_TOKEN:
            return True
        return self.headers.get("Authorization", "") == f"Bearer {BRIDGE_TOKEN}"

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] != "/capabilities":
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        try:
            self._send(200, {"capabilities": list_capabilities()})
        except Exception as exc:  # noqa: BLE001
            self._send(502, {"error": f"host mcp unreachable: {exc}"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?")[0] != "/invoke":
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
            capability = str(req.get("capability") or "")
            if not capability:
                self._send(400, {"error": "capability required"})
                return
            self._send(200, {"result": invoke(capability, req.get("payload") or {})})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)})

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[bridge] " + fmt % args + "\n")


def main() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", BRIDGE_PORT), Handler)
    print(f"host bridge on http://127.0.0.1:{BRIDGE_PORT} -> {MCP_URL}", file=sys.stderr)
    srv.serve_forever()


if __name__ == "__main__":
    main()

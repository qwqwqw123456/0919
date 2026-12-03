import asyncio
import json
import socket

import pytest

from doubao_agent.sources.netprobe import NetProbeSource
from doubao_agent.types import ToolCall

pytestmark = pytest.mark.asyncio


@pytest.fixture
def open_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    port = sock.getsockname()[1]
    yield port
    sock.close()


def _call(name, args):
    return ToolCall(call_id="t1", name=name, arguments=args)


async def test_tcp_scan_finds_open_port(open_port):
    src = NetProbeSource()
    result = await src.call_tool(
        _call("net.tcp_scan", {"targets": ["127.0.0.1"], "ports": f"{open_port},59999"})
    )
    assert result.ok, result.error
    data = json.loads(result.content)
    ports = [item["port"] for item in data["results"]]
    assert open_port in ports
    assert data["requested"] == 2


async def test_external_target_blocked_without_allowlist(monkeypatch, open_port):
    monkeypatch.delenv("AGENT_EGRESS_ALLOW", raising=False)
    src = NetProbeSource()
    result = await src.call_tool(_call("net.tcp_scan", {"targets": ["scanme.nmap.org"], "ports": "80"}))
    assert not result.ok
    assert "未授权" in result.error


async def test_allowlist_permits_matching_host(monkeypatch, open_port):
    monkeypatch.setenv("AGENT_EGRESS_ALLOW", "nmap.org")
    src = NetProbeSource()
    result = await src.call_tool(_call("net.tcp_scan", {"targets": ["scanme.nmap.org"], "ports": "1"}))
    # 授权通过后才会真的去打；这里只要求不再被授权闸拦下
    assert "未授权" not in (result.error or "")


async def test_missing_binary_reports_hint(tmp_path):
    src = NetProbeSource(binary=tmp_path / "nope")
    result = await src.call_tool(_call("net.tcp_scan", {"targets": ["127.0.0.1"], "ports": "1"}))
    assert not result.ok
    assert "go build" in result.error


async def test_http_probe_local_status():
    src = NetProbeSource()
    result = await src.call_tool(
        _call("net.http_probe", {"urls": ["http://127.0.0.1:8765/api/health"], "timeout_ms": 3000})
    )
    if not result.ok:
        pytest.skip(f"本机服务未启动：{result.error}")
    data = json.loads(result.content)
    assert data["results"][0]["status"] in (200, 401)


# --- 路径枚举：软 404 必须剔除，跳转不能吃掉 ---
def _enum_site():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = b"soft404 page body content here"
            if self.path == "/.git/config":
                body = b"[core]\n\trepositoryformatversion = 0\n"
                self._send(200, body)
                return
            if self.path == "/admin/":
                self.send_response(301)
                self.send_header("Location", "/admin/login")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send(200, body)

        def _send(self, code, body):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


async def test_http_enum_drops_soft_404_keeps_real_hits():
    srv = _enum_site()
    try:
        src = NetProbeSource()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        result = await src.call_tool(
            _call("net.http_enum", {"base_url": base, "timeout_ms": 2000})
        )
        assert result.ok, result.error
        data = json.loads(result.content)
        paths = {h["path"] for h in data["results"]}
        assert "/.git/config" in paths
        assert "/admin/" in paths
        assert data["soft_404"] >= 30
    finally:
        srv.shutdown()


async def test_http_enum_respects_scan_allow(monkeypatch):
    monkeypatch.delenv("AGENT_EGRESS_ALLOW", raising=False)
    src = NetProbeSource(scan_allow=[])
    result = await src.call_tool(_call("net.http_enum", {"base_url": "https://59-110-104-110.sslip.io"}))
    assert not result.ok
    assert "未授权" in result.error


async def test_cidr_is_expanded_and_neighbors_rejected(monkeypatch):
    monkeypatch.delenv("AGENT_EGRESS_ALLOW", raising=False)
    src = NetProbeSource(scan_allow=["10.1.2.3/32"])
    inside = await src.call_tool(_call("net.tcp_scan", {"targets": ["10.1.2.3"], "ports": "1", "timeout_ms": 200}))
    outside = await src.call_tool(_call("net.tcp_scan", {"targets": ["10.1.2.4"], "ports": "1"}))
    segment = await src.call_tool(_call("net.tcp_scan", {"targets": ["10.1.2.0/24"], "ports": "1"}))
    assert "未授权" not in (inside.error or "")
    assert "未授权" in outside.error
    assert "未授权" in segment.error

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

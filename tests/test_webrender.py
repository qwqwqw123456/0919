import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from doubao_agent.sources.webrender import WebRenderSource, webrender_ready
from doubao_agent.types import ToolCall

pytestmark = pytest.mark.asyncio

PAGE = "<html><head><title>试页</title></head><body><h1>标题</h1><p>正文内容</p></body></html>"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = PAGE.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()


@pytest.fixture(autouse=True)
def _skip_without_engine():
    if not webrender_ready():
        pytest.skip("浏览器执行器未编译或没有 node")


async def test_render_returns_text_and_evidence(site, tmp_path):
    src = WebRenderSource(tmp_path)
    result = await src.call_tool(ToolCall(call_id="r1", name="web.render", arguments={"url": site}))
    assert result.ok, result.error
    assert "正文内容" in result.content
    assert result.meta["title"] == "试页"
    assert any(p.endswith(".png") for p in result.meta["evidence"])


async def test_screenshot_writes_file(site, tmp_path):
    src = WebRenderSource(tmp_path)
    result = await src.call_tool(ToolCall(call_id="s1", name="web.screenshot", arguments={"url": site}))
    assert result.ok, result.error
    assert result.meta["evidence"][-1].endswith(".png")


async def test_external_url_blocked(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_EGRESS_ALLOW", raising=False)
    src = WebRenderSource(tmp_path)
    result = await src.call_tool(
        ToolCall(call_id="e1", name="web.render", arguments={"url": "https://example.com"})
    )
    assert not result.ok
    assert "未授权" in result.error

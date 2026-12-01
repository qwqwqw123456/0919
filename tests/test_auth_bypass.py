from __future__ import annotations

"""鉴权旁路回归：伪造凭证形状必须一律 401。

事故背景：2026-12-01 中间件曾把「带 x-agent-signature 头」当作整体放行条件，
未限定路径，导致任意进程加一个假签名头即可免令牌 ——
  /api/tools  200（拿到工具清单）
  /api/run    400（已进端点，只差参数即命令执行）
教训：只测「无令牌 401 / 正令牌 200」两类状态，等于没测。必须测第三种形状：伪造凭证。
本文件把这条教训钉成回归用例，任何回退都会在这里先红。
"""

from fastapi.testclient import TestClient

from doubao_agent.config import Config
from doubao_agent.server.app import create_app

TOKEN = "unit-test-token-1234567890"


def _config(tmp_path) -> Config:
    cfg = Config()
    cfg.workspace = tmp_path
    cfg.runs_dir = tmp_path / "runs"
    cfg.db_path = tmp_path / ".agent" / "agent.db"
    cfg.skills_dir = tmp_path / "skills"
    cfg.scheduler_enabled = False
    cfg.mcp_auto_discover = False
    cfg.model = {"provider": "mock"}
    cfg.auth_token = TOKEN
    cfg.ensure_dirs()
    return cfg


def _app(tmp_path):
    return TestClient(create_app(_config(tmp_path)))


def test_no_token_rejected(tmp_path) -> None:
    with _app(tmp_path) as c:
        assert c.get("/api/tools").status_code == 401


def test_wrong_token_rejected(tmp_path) -> None:
    with _app(tmp_path) as c:
        assert c.get("/api/tools", headers={"X-Agent-Token": "wrong"}).status_code == 401


def test_correct_token_accepted(tmp_path) -> None:
    with _app(tmp_path) as c:
        r = c.get("/api/tools", headers={"X-Agent-Token": TOKEN})
        assert r.status_code == 200


def test_forged_signature_header_does_not_bypass(tmp_path) -> None:
    """本次事故本体：假签名头不得放行任何非 webhook 路径。"""
    with _app(tmp_path) as c:
        assert c.get("/api/tools", headers={"x-agent-signature": "junk"}).status_code == 401
        assert (
            c.post("/api/run", json={}, headers={"x-agent-signature": "junk"}).status_code
            == 401
        )
        assert c.get("/api/health", headers={"x-agent-signature": "junk"}).status_code == 401
        # 后缀匹配的旁路已收紧为精确路径：任何别的 * /webhook 路径带假签名头仍须 401
        assert (
            c.get("/api/nope/webhook", headers={"x-agent-signature": "junk"}).status_code
            == 401
        )


def test_query_token_no_longer_accepted(tmp_path) -> None:
    """令牌走 URL 会落进访问日志与浏览器历史，已禁用。"""
    with _app(tmp_path) as c:
        assert c.get(f"/api/tools?token={TOKEN}").status_code == 401


def test_bearer_still_works(tmp_path) -> None:
    with _app(tmp_path) as c:
        r = c.get("/api/tools", headers={"Authorization": f"Bearer {TOKEN}"})
        assert r.status_code == 200


def test_webhook_rejects_bad_signature(tmp_path) -> None:
    """webhook 是唯一的签名旁路入口，必须自证签名，不能凭头存在就放行。"""
    with _app(tmp_path) as c:
        r = c.post(
            "/api/webhook",
            json={"text": "probe"},
            headers={"x-agent-signature": "aaa"},
        )
        assert r.status_code in (401, 403, 400), r.status_code


def test_ws_no_token_rejected(tmp_path) -> None:
    """WS 握手不走 HTTP 中间件：无令牌必须在 accept 前被断开，不能开语音通道。"""
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with _app(tmp_path) as c:
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/voice/ws"):
                pass


def test_ws_wrong_token_rejected(tmp_path) -> None:
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with _app(tmp_path) as c:
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/voice/ws", headers={"X-Agent-Token": "nope"}):
                pass


def test_ws_correct_token_accepted(tmp_path) -> None:
    """正令牌握手上屏；首帧 ready（语音在线）或 error（未启用）都算握手通过。"""
    with _app(tmp_path) as c:
        with c.websocket_connect("/voice/ws", headers={"X-Agent-Token": TOKEN}) as ws:
            msg = ws.receive_json()
            assert msg["type"] in ("ready", "error")


def test_ws_cookie_token_accepted(tmp_path) -> None:
    """浏览器 WS 带不了自定义头，凭据走 HttpOnly cookie，口径与 HTTP 一致。"""
    with _app(tmp_path) as c:
        with c.websocket_connect("/voice/ws", cookies={"agent_token": TOKEN}) as ws:
            msg = ws.receive_json()
            assert msg["type"] in ("ready", "error")


def test_no_auth_configured_stays_open(tmp_path) -> None:
    """没配令牌时仍放行（本机默认），这条锁死行为边界，避免误伤开发场景。"""
    cfg = _config(tmp_path)
    cfg.auth_token = ""
    with TestClient(create_app(cfg)) as c:
        assert c.get("/api/tools").status_code == 200


def test_same_dir_bare_filename_resolves(tmp_path) -> None:
    """产物核验：只报文件名的（「同目录 x.json」）必须在已找到产物同目录里再找一次。

    事故背景：step5 产物真在盘上（samples.json + 同目录 tools_raw.json），
    但判定器只做 roots 相对解析，判成「缺 2 个」，把完成动作误判成 no_progress。
    """
    from doubao_agent.core.artifacts import verify_claims

    d = tmp_path / "sessA"
    d.mkdir()
    (d / "samples.json").write_text("{}")
    (d / "tools_raw.json").write_text("{}")
    text = f"- 路径：`{d}/samples.json`\n- 同目录 tools_raw.json"
    r = verify_claims(text, [tmp_path])
    assert r["missing"] == []
    assert r["checked"] == 2


def test_missing_bare_filename_still_flagged(tmp_path) -> None:
    from doubao_agent.core.artifacts import verify_claims

    d = tmp_path / "sessB"
    d.mkdir()
    (d / "samples.json").write_text("{}")
    text = f"- 路径：`{d}/samples.json`\n- 同目录 never_written.json"
    r = verify_claims(text, [tmp_path])
    assert r["missing"] == ["never_written.json"]

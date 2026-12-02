from __future__ import annotations

import json

from fastapi.testclient import TestClient

from doubao_agent.config import Config
from doubao_agent.server.app import create_app


def _config(tmp_path, token: str = "") -> Config:
    cfg = Config()
    cfg.workspace = tmp_path
    cfg.runs_dir = tmp_path / "runs"
    cfg.db_path = tmp_path / ".agent" / "agent.db"
    cfg.skills_dir = tmp_path / "skills"
    cfg.scheduler_enabled = False
    cfg.mcp_auto_discover = False
    cfg.model = {"provider": "mock"}
    cfg.auth_token = token
    cfg.ensure_dirs()
    return cfg


def test_api_open_when_no_token_configured(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        response = client.get("/api/tools")
        assert response.status_code == 200
        assert isinstance(response.json(), list)


def test_api_requires_token_when_configured(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path, "s3cret"))) as client:
        assert client.get("/api/tools").status_code == 401
        assert client.get("/api/tools", headers={"X-Agent-Token": "wrong"}).status_code == 401
        assert client.get("/api/tools", headers={"X-Agent-Token": "s3cret"}).status_code == 200
        health = client.get("/api/health", headers={"Authorization": "Bearer s3cret"})
        assert health.status_code == 200


def test_health_reports_host_bridge(tmp_path) -> None:
    """宿主桥是单点：健康检查必须显式报配置、地址与 native 工具数。"""
    with TestClient(create_app(_config(tmp_path, "s3cret"))) as client:
        health = client.get("/api/health", headers={"Authorization": "Bearer s3cret"}).json()
        bridge = health["host_bridge"]
        assert set(bridge) == {
            "configured", "url", "fallback", "native_tools", "healthy", "mode", "exec_local"
        }
        assert isinstance(bridge["native_tools"], int)
        assert bridge["healthy"] == (bridge["native_tools"] > 0)


def test_query_token_rejected(tmp_path) -> None:
    """?token= 已禁用：令牌会落进访问日志与浏览器历史，只允许 header / cookie。"""
    with TestClient(create_app(_config(tmp_path, "s3cret"))) as client:
        assert client.get("/api/tools?token=s3cret").status_code == 401
        assert client.cookies.get("agent_token") is None
        # 显式带回 cookie 仍可用（不再由中间件下发，但读取分支保留）
        assert client.get("/api/tools", cookies={"agent_token": "s3cret"}).status_code == 200


def test_metrics_and_trace_endpoints(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        metrics = client.get("/api/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["spans"] == 0
        trace = client.get("/api/sessions/demo/trace")
        assert trace.status_code == 200
        assert trace.json() == []


def test_policy_endpoints_expose_and_apply(tmp_path) -> None:
    cfg = _config(tmp_path)
    policy_path = tmp_path / "agent.yaml"
    policy_path.write_text("policy:\n  preset: balanced\n", encoding="utf-8")
    cfg.config_path = policy_path
    with TestClient(create_app(cfg)) as client:
        body = client.get("/api/policy").json()
        assert "balanced" in body["presets"]
        assert len(body["rows"]) >= 20
        assert body["path"].endswith("agent.yaml")
        assert client.post("/api/policy/preset", json={"name": "nope"}).status_code == 400
        assert client.post("/api/policy/set", json={"items": {}}).status_code == 400
        assert client.post("/api/policy/set", json={"items": {"nope.x": 1}}).status_code == 400
        ok = client.post("/api/policy/set", json={"items": {"model.retries": 3}})
        assert ok.status_code == 200
        rows = client.get("/api/policy").json()["rows"]
        assert any(r["key"] == "model.retries" and int(r["value"]) == 3 for r in rows)


def test_perf_falls_back_when_agent_has_none(tmp_path) -> None:
    from types import SimpleNamespace

    from doubao_agent.server.app import _resolve_perf

    cfg = _config(tmp_path)
    path = tmp_path / "agent.yaml"
    path.write_text("policy:\n  preset: turbo\n", encoding="utf-8")
    agent = SimpleNamespace(perf=None)
    runtime = SimpleNamespace(agent=agent, config=SimpleNamespace(config_path=str(path)))
    perf = _resolve_perf(runtime)
    # 不再 404：现场补出来的策略表能直接用，且回挂到 agent 上供后续复用
    assert perf.snapshot()["preset"] == "turbo"
    assert agent.perf is perf


def test_tree_endpoints_expose_state_and_validate(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        body = client.get("/api/tree").json()
        assert body["levels"]["A"] + body["levels"]["P"] + body["levels"]["B"] == 29
        assert len(body["cats"]) == 29
        assert client.post("/api/tree/ingest", json={}).status_code == 400
        scan = client.post("/api/tree/scan", json={"limit": 1}).json()
        assert set(scan) == {"scanned", "written", "skipped", "failed"}
        exported = client.get("/api/tree/export").json()
        assert len(exported["EV"]) == 29


def test_run_endpoint_rejects_without_token(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path, "s3cret"))) as client:
        response = client.post("/api/run", json={"task": "查一下资料"})
        assert response.status_code == 401


def _sign(token: str, body: bytes) -> str:
    import hashlib
    import hmac

    return "sha256=" + hmac.new(token.encode(), body, hashlib.sha256).hexdigest()


def test_webhook_open_when_no_token_configured(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        response = client.post("/api/webhook", json={"task": "整理今日记录", "event": "manual"})
        assert response.status_code == 200
        assert response.json()["status"] == "started"
        assert response.json()["event"] == "manual"


def test_webhook_rejects_without_token_or_signature(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path, "s3cret"))) as client:
        assert client.post("/api/webhook", json={"task": "任务"}).status_code == 401


def test_webhook_accepts_valid_signature(tmp_path) -> None:
    body = json.dumps({"task": "整理今日记录", "event": "push"}, ensure_ascii=False).encode("utf-8")
    headers = {
        "X-Agent-Signature": _sign("s3cret", body),
        "content-type": "application/json",
    }
    with TestClient(create_app(_config(tmp_path, "s3cret"))) as client:
        response = client.post("/api/webhook", content=body, headers=headers)
        assert response.status_code == 200
        assert response.json()["event"] == "push"


def test_webhook_rejects_bad_signature(tmp_path) -> None:
    body = json.dumps({"task": "整理今日记录"}, ensure_ascii=False).encode("utf-8")
    headers = {"X-Agent-Signature": "sha256=deadbeef", "content-type": "application/json"}
    with TestClient(create_app(_config(tmp_path, "s3cret"))) as client:
        assert client.post("/api/webhook", content=body, headers=headers).status_code == 401


def test_webhook_requires_task(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        assert client.post("/api/webhook", json={"event": "x"}).status_code == 400

def test_tree_download_serves_agent_index(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        r = client.get("/api/tree/download?which=agent")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/json")
        body = r.json()
        assert body["total"] == 2667 and len(body["cats"]) == 29
        assert client.get("/api/tree/download?which=nope").status_code == 400


def test_tree_diff_and_triage_endpoints(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        diff = client.get("/api/tree/diff").json()
        assert "ok" in diff
        r = client.post("/api/tree/triage", json={})
        assert r.status_code == 200 and r.json()["ok"] is True
        assert "KEV 候选复现核查单" in r.json()["markdown"]


def test_approvals_api_lists_and_decides(tmp_path) -> None:
    from doubao_agent.core.approval import ApprovalStore

    cfg = _config(tmp_path)
    store = ApprovalStore(cfg.db_path)
    try:
        req = store.create(
            "host.sandbox_write_file", "L2 不可逆操作", args_summary="path=/home/user/x.md", risk="L2", timeout=120
        )
    finally:
        store.close()

    with TestClient(create_app(cfg)) as client:
        body = client.get("/api/approvals?status=pending").json()
        assert [item["id"] for item in body["items"]] == [req["id"]]
        assert "token" not in body["items"][0]

        ok = client.post(f"/api/approvals/{req['id']}", json={"decision": "allow", "by": "test"})
        assert ok.status_code == 200
        assert ok.json()["status"] == "approved"

        # 幂等：第二次点击不改写结果
        again = client.post(f"/api/approvals/{req['id']}", json={"decision": "deny"})
        assert again.status_code == 200
        assert again.json()["status"] == "approved"
        assert client.get("/api/approvals?status=pending").json()["items"] == []


def test_approvals_api_rejects_unknown_id(tmp_path) -> None:
    with TestClient(create_app(_config(tmp_path))) as client:
        assert client.post("/api/approvals/9999", json={"decision": "allow"}).status_code == 400

from __future__ import annotations

import asyncio
import time

import pytest

from doubao_agent.core.approval import ApprovalStore, summarize_arguments


@pytest.fixture()
def store(tmp_path):
    store = ApprovalStore(tmp_path / "agent.db")
    yield store
    store.close()


def test_create_and_list(store):
    req = store.create("host.sandbox_execute_bash", "L2 不可逆操作", args_summary="command=rm -rf x", risk="L2", timeout=300)
    assert req["status"] == "pending"
    assert req["token"]
    assert [row["id"] for row in store.list()] == [req["id"]]


def test_allow_is_idempotent(store):
    req = store.create("tool.a", "理由")
    first = store.decide(req["id"], True, by="user")
    assert first["status"] == "approved"
    second = store.decide(req["id"], False, by="user")
    assert second["status"] == "approved", "已决请求不能被第二次点击改写"


def test_token_mismatch_rejected(store):
    req = store.create("tool.a", "理由")
    with pytest.raises(ValueError):
        store.decide(req["id"], True, token="wrong-token")
    assert store.get(req["id"])["status"] == "pending"


def test_expired_by_timeout(store):
    req = store.create("tool.a", "理由", timeout=1)
    with store._lock:
        store._conn.execute("UPDATE approvals SET expires_at = ? WHERE id = ?", (time.time() - 1, req["id"]))
        store._conn.commit()
    assert store.get(req["id"])["status"] == "expired"


def test_wait_returns_after_decision(store):
    req = store.create("tool.a", "理由", timeout=3)

    async def decision():
        await asyncio.sleep(0.2)
        store.decide(req["id"], True, by="user")

    async def scenario():
        task = asyncio.create_task(decision())
        status = await store.wait(req["id"], timeout=3, interval=0.1)
        await task
        return status

    assert asyncio.run(scenario()) == "approved"


def test_wait_timeout_expires(store):
    req = store.create("tool.a", "理由", timeout=1)

    async def scenario():
        return await store.wait(req["id"], timeout=0.5, interval=0.1)

    assert asyncio.run(scenario()) == "expired"


def test_summarize_arguments_truncates():
    summary = summarize_arguments({"path": "/tmp/x", "payload": "y" * 200})
    assert "path='/tmp/x'" in summary
    assert "..." in summary


def test_pending_digest_lists_only_pending(tmp_path) -> None:
    store = ApprovalStore(tmp_path / "agent.db")
    try:
        first = store.create("host.sandbox_write_file", "L2", args_summary="path=/x", risk="L2", timeout=60)
        second = store.create("host.sandbox_execute_bash", "L3", args_summary="command=rm", risk="L3", timeout=60)
        store.decide(first["id"], True, by="t")
        digest = store.pending_digest()
        assert f"#{second['id']}" in digest
        assert f"#{first['id']} " not in digest
        store.decide(second["id"], True, by="t")
        assert store.pending_digest() == ""
    finally:
        store.close()

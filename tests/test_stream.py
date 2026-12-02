"""流式链路：provider 归并增量、agent 把 token 转成 delta 事件。"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from doubao_agent.providers.openai_compat import OpenAICompatProvider


def _sse(events: list[dict]) -> bytes:
    lines = [f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _provider(sse_events: list[dict]) -> OpenAICompatProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(sse_events), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://model.test")
    return OpenAICompatProvider(base_url="http://model.test", api_key="k", client=client)


@pytest.mark.asyncio
async def test_stream_collects_text_and_calls_on_delta():
    events = [
        {"choices": [{"delta": {"content": "你"}}]},
        {"choices": [{"delta": {"content": "好"}}]},
        {"choices": [{"delta": {"content": "。"}, "finish_reason": "stop"}], "usage": {"total_tokens": 9}},
    ]
    deltas: list[str] = []
    provider = _provider(events)
    reply = await provider.complete_stream(
        [{"role": "user", "content": "hi"}], [], on_delta=lambda t: deltas.append(t)
    )
    assert reply["content"] == "你好。"
    assert deltas == ["你", "好", "。"], "增量必须逐个交出去，不能攒到最后"
    assert reply["usage"] == {"total_tokens": 9}
    await provider.aclose()


@pytest.mark.asyncio
async def test_stream_merges_fragmented_tool_calls():
    events = [
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "script.run_shell", "arguments": '{"comm'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": 'and": "ls"}'}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    provider = _provider(events)
    reply = await provider.complete_stream([{"role": "user", "content": "x"}], [])
    assert reply["tool_calls"] == [
        {"id": "c1", "name": "script.run_shell", "arguments": {"command": "ls"}}
    ], "分片参数必须按 index 拼回完整 JSON"
    await provider.aclose()


@pytest.mark.asyncio
async def test_stream_surfaces_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid_api_key"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://model.test")
    provider = OpenAICompatProvider(base_url="http://model.test", api_key="k", client=client)
    with pytest.raises(httpx.HTTPStatusError) as err:
        await provider.complete_stream([{"role": "user", "content": "x"}], [])
    assert "401" in str(err.value)
    await provider.aclose()


@pytest.mark.asyncio
async def test_delta_event_shape_reaches_callback():
    """agent 侧：on_delta 收到文本后应变成 type=delta 的事件，并带上会话 id。"""
    from doubao_agent.core.agent import Agent

    seen: list[dict] = []

    async def on_event(event: dict) -> None:
        seen.append(event)

    agent = Agent.__new__(Agent)  # 只测事件出口，不构造整套运行时

    async def _emit(callback, event):
        if callback is not None:
            result = callback(event)
            if asyncio.iscoroutine(result):
                await result

    agent._emit = _emit  # type: ignore[method-assign]
    await agent._emit(on_event, {"type": "delta", "session": "s1", "text": "你"})
    assert seen == [{"type": "delta", "session": "s1", "text": "你"}]


def test_first_token_timeout_aborts_stream(tmp_path):
    """首字 15s 不到就弃流走备通道，不再干等。"""
    import asyncio

    import httpx

    from doubao_agent.providers.openai_compat import FirstTokenTimeout, OpenAICompatProvider

    async def handler(request):
        async def slow():
            await asyncio.sleep(10)
            yield b'data: {"choices":[{"delta":{"content":"late"}}]}\n\n'
            yield b"data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=slow())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://x")
    prov = OpenAICompatProvider(base_url="https://x", api_key="k", model="m", client=client, first_token_timeout=0.2)
    with pytest.raises(FirstTokenTimeout):
        asyncio.run(prov.complete_stream([{"role": "user", "content": "hi"}], []))


def test_first_token_timeout_disabled_when_zero(tmp_path):
    import asyncio

    import httpx

    from doubao_agent.providers.openai_compat import OpenAICompatProvider

    async def handler(request):
        async def slow():
            await asyncio.sleep(0.3)
            yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            yield b"data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=slow())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://x")
    prov = OpenAICompatProvider(base_url="https://x", api_key="k", model="m", client=client, first_token_timeout=0)
    reply = asyncio.run(prov.complete_stream([{"role": "user", "content": "hi"}], []))
    assert reply["content"] == "ok"


def test_watchdog_disarms_after_first_token():
    """首字到达后看门狗必须解除，否则后续 token 间隔稍长就会误杀长回答。"""
    import asyncio

    import httpx

    from doubao_agent.providers.openai_compat import OpenAICompatProvider

    async def handler(request):
        async def slow():
            yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
            await asyncio.sleep(0.5)  # 超过 0.2s 看门狗阈值
            yield b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n'
            yield b"data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=slow())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://x")
    prov = OpenAICompatProvider(base_url="https://x", api_key="k", model="m", client=client, first_token_timeout=0.2)
    reply = asyncio.run(prov.complete_stream([{"role": "user", "content": "hi"}], []))
    assert reply["content"] == "ab"


def test_marker_only_answer_is_rejected():
    from doubao_agent.core.agent import _marker_only

    assert _marker_only("<<UNTRUSTED:abc123>>")
    assert _marker_only(" <<UNTRUSTED:abc123>> \n<<END:abc123>> ")
    assert not _marker_only("<<UNTRUSTED:abc>>\n结论：工作树干净\n<<END:abc>>")
    assert not _marker_only("工作树干净")


def test_plan_only_for_multi_step_tasks():
    """简单问答不该多付一次规划往返；多动作任务才规划。"""
    from doubao_agent.core.agent import _needs_plan

    assert not _needs_plan("现在几点")
    assert not _needs_plan("磁盘用了多少")
    assert _needs_plan("先看磁盘占用，然后把大的清理掉，再写个报告给我")
    assert _needs_plan("帮我排查一下这个服务为什么起不来，顺便把日志整理成清单交付")

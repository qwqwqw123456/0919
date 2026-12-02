import asyncio
import types

import pytest

from doubao_agent.providers.litellm_impl import LiteLLMProvider


def _chunk(content=None, tool_calls=None, usage=None):
    delta = {}
    if content:
        delta["content"] = content
    if tool_calls:
        delta["tool_calls"] = tool_calls
    return types.SimpleNamespace(
        model_dump=lambda: {
            "model": "LongCat-2.5-Preview",
            "choices": [{"delta": delta}] if delta else [],
            "usage": usage,
        }
    )


@pytest.fixture()
def provider(monkeypatch):
    prov = LiteLLMProvider(base_url="https://api.example/v1", api_key="k", model="LongCat-2.5-Preview")

    async def fake(messages, tools, stream):
        async def gen():
            yield _chunk("你")
            yield _chunk("好")
            yield _chunk(tool_calls=[{"index": 0, "id": "call_1", "function": {"name": "run", "arguments": '{"a"'}}])
            yield _chunk(tool_calls=[{"index": 0, "function": {"arguments": ':1}'}}])
            yield _chunk(usage={"prompt_tokens": 10, "completion_tokens": 5})

        return gen()

    monkeypatch.setattr(prov._litellm, "acompletion", lambda **kw: fake(kw["messages"], kw.get("tools"), kw.get("stream", False)))
    return prov


def test_stream_delivers_increments_and_merges_tool_calls(provider):
    seen = []
    reply = asyncio.run(provider.complete_stream([{"role": "user", "content": "hi"}], [], seen.append))
    assert seen == ["你", "好"]
    msg = reply["choices"][0]["message"]
    assert msg["content"] == "你好"
    assert msg["tool_calls"][0]["function"]["name"] == "run"
    assert msg["tool_calls"][0]["function"]["arguments"] == '{"a":1}'
    assert reply["usage"]["prompt_tokens"] == 10


def test_stream_without_on_delta_still_returns_text(provider):
    reply = asyncio.run(provider.complete_stream([{"role": "user", "content": "hi"}], []))
    assert reply["choices"][0]["message"]["content"] == "你好"


def test_non_stream_normalizes_dict(provider):
    async def fake(**kw):
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 3}}

    provider._litellm.acompletion = lambda **kw: fake(**kw)
    reply = asyncio.run(provider.complete([{"role": "user", "content": "x"}], []))
    assert reply["choices"][0]["message"]["content"] == "ok"


def test_litellm_failure_raises_original_error():
    prov = LiteLLMProvider(base_url="https://api.example/v1", api_key="k", model="m")

    async def boom(**kw):
        raise RuntimeError("401 invalid_api_key")

    prov._litellm.acompletion = lambda **kw: boom(**kw)
    with pytest.raises(RuntimeError, match="401"):
        asyncio.run(prov.complete([{"role": "user", "content": "x"}], []))

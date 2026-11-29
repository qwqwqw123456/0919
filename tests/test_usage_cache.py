from __future__ import annotations

from conftest import FakeSource, _registry

from doubao_agent.core.agent import Agent, _usage_attrs
from doubao_agent.core.audit import AuditLog
from doubao_agent.core.memory import MemoryStore
from doubao_agent.core.permissions import PermissionPolicy
from doubao_agent.core.session import SessionStore
from doubao_agent.core.telemetry import Telemetry
from doubao_agent.core.usage import UsageMeter, cached_tokens_of
from doubao_agent.providers.mock import MockProvider


def test_cached_tokens_openai_shape() -> None:
    usage = {"prompt_tokens": 1000, "completion_tokens": 20,
             "prompt_tokens_details": {"cached_tokens": 800}}
    assert cached_tokens_of(usage) == 800


def test_cached_tokens_flat_and_anthropic_shape() -> None:
    assert cached_tokens_of({"prompt_tokens": 500, "cached_tokens": 320}) == 320
    assert cached_tokens_of({"prompt_tokens": 500, "cache_read_input_tokens": 480}) == 480


def test_cached_tokens_absent_is_zero_not_guessed() -> None:
    assert cached_tokens_of(None) == 0
    assert cached_tokens_of({"prompt_tokens": 300, "completion_tokens": 10}) == 0
    assert cached_tokens_of({"prompt_tokens_details": {"cached_tokens": "bad"}}) == 0


def test_meter_accumulates_cache_and_reports_rate() -> None:
    meter = UsageMeter()
    meter.record({"prompt_tokens": 1000, "completion_tokens": 10,
                  "prompt_tokens_details": {"cached_tokens": 900}})
    meter.record({"prompt_tokens": 1000, "completion_tokens": 10})
    assert meter.cached_tokens == 900
    assert meter.prompt_tokens == 2000
    assert meter.cache_hit_rate() == 0.45
    snapshot = meter.snapshot()
    assert snapshot["cached_tokens"] == 900
    assert snapshot["cache_hit_rate"] == 0.45
    assert snapshot["total_tokens"] == 2020


def test_meter_without_prompt_tokens_has_zero_rate() -> None:
    meter = UsageMeter()
    meter.record({})
    assert meter.cache_hit_rate() == 0.0


def test_usage_attrs_keeps_only_real_fields() -> None:
    assert _usage_attrs(None) == {}
    attrs = _usage_attrs({"prompt_tokens": 400, "completion_tokens": 8,
                          "prompt_tokens_details": {"cached_tokens": 100}})
    assert attrs == {"prompt_tokens": 400, "completion_tokens": 8,
                     "cached_tokens": 100, "cache_hit_rate": 0.25}


async def test_model_span_records_cache_hit(tmp_path) -> None:
    registry = await _registry(FakeSource())
    provider = MockProvider(
        script=[{
            "content": "完成",
            "tool_calls": [],
            "usage": {"prompt_tokens": 500, "completion_tokens": 12,
                      "prompt_tokens_details": {"cached_tokens": 375}},
        }]
    )
    db = tmp_path / "agent.db"
    telemetry = Telemetry(db)
    agent = Agent(
        registry=registry,
        provider=provider,
        policy=PermissionPolicy("auto"),
        sessions=SessionStore(db),
        audit=AuditLog(tmp_path / "runs"),
        memory=MemoryStore(db),
        max_steps=2,
        telemetry=telemetry,
    )
    try:
        result = await agent.run("随便说一句")
        assert result["usage"]["cached_tokens"] == 375
        spans = [s for s in telemetry.list(result["session_id"]) if s["name"] == "model.complete"]
        assert spans, "model.complete span 缺失"
        attrs = spans[-1]["attributes"]
        assert attrs["cached_tokens"] == 375
        assert attrs["cache_hit_rate"] == 0.75
    finally:
        telemetry.close()


def test_classify_cache_prefix_vs_exact_vs_none() -> None:
    from doubao_agent.core.usage import cache_verdict_text, classify_cache

    # 前缀缓存：尾部加一句仍命中
    assert classify_cache(2000, 1900, 2010, 1500) == "prefix"
    # 整段匹配：同请求命中，尾部加一句归零
    assert classify_cache(2000, 1900, 2010, 0) == "exact"
    # 没有缓存
    assert classify_cache(2000, 0, 2010, 0) == "none"
    # 没回报用量
    assert classify_cache(0, 0, 0, 0) == "unknown"
    assert "前缀" in cache_verdict_text("prefix")
    assert "整段" in cache_verdict_text("exact")

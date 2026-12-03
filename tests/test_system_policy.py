"""策略层：读得出来、改得动、越界要拒。"""
from __future__ import annotations

import asyncio

import pytest
import yaml

from doubao_agent.core.netpolicy import BOUNDS, Policy, PolicyError
from doubao_agent.sources.system import SystemSource
from doubao_agent.types import Risk, ToolCall


def _agent(tmp_path):
    return SystemSource(tmp_path, perf=Policy(None))


def _call(name, **args):
    return ToolCall(call_id="c", name=name, arguments=args)


def test_policy_tool_lists_values_source_and_bounds(tmp_path) -> None:
    src = _agent(tmp_path)
    tools = asyncio.run(src.list_tools())
    names = {t.name: t for t in tools}
    assert names["policy"].risk == Risk.READ
    assert names["tune"].risk == Risk.REVERSIBLE

    out = asyncio.run(src.call_tool(_call("policy", section="model")))
    assert out.ok
    assert "model.first_byte" in out.content
    assert "范围" in out.content
    assert all(r["key"].startswith("model.") for r in out.meta["policy"]["rows"])


@pytest.mark.parametrize(
    "key,value",
    [("model.timeout", 0), ("net.retries", 9), ("model.first_byte", 200), ("net.jitter", 2)],
)
def test_out_of_bounds_is_rejected(tmp_path, key, value) -> None:
    src = _agent(tmp_path)
    out = asyncio.run(src.call_tool(_call("tune", reason="压测", changes={key: value})))
    assert not out.ok
    assert "越界" in out.error
    assert BOUNDS[key][0] <= BOUNDS[key][1]


def test_tune_applies_and_reports_diff(tmp_path) -> None:
    src = _agent(tmp_path)
    out = asyncio.run(
        src.call_tool(_call("tune", reason="首字节等太久", changes={"model.first_byte": 8}))
    )
    assert out.ok
    assert out.meta["tune"]["diff"]["model.first_byte"] == [20.0, 8.0]
    assert src.perf.model.first_byte == 8.0
    # 越界后不允许留在中间态
    bad = asyncio.run(
        src.call_tool(_call("tune", reason="再压", changes={"model.first_byte": 999}))
    )
    assert not bad.ok and src.perf.model.first_byte == 8.0


def test_tune_requires_reason(tmp_path) -> None:
    src = _agent(tmp_path)
    out = asyncio.run(src.call_tool(_call("tune", changes={"net.retries": 2})))
    assert not out.ok and "reason" in out.error


def test_first_byte_over_timeout_is_flagged() -> None:
    perf = Policy(None)
    perf.set("model.timeout", 6.0)          # 单项改动允许，避免顺序依赖
    assert perf.check_consistency()          # 但组合自相矛盾，要报出来
    perf.set("model.first_byte", 6.0)
    assert perf.check_consistency() == []


def test_tune_rolls_back_inconsistent_combination(tmp_path) -> None:
    src = _agent(tmp_path)
    out = asyncio.run(
        src.call_tool(_call("tune", reason="收紧整体超时", changes={"model.timeout": 6.0}))
    )
    assert not out.ok and "回滚" in out.error
    assert src.perf.model.timeout == 120.0
    assert src.perf.model.first_byte == 20.0


def test_preset_survives_persist(tmp_path) -> None:
    cfg = tmp_path / "agent.yaml"
    cfg.write_text(yaml.safe_dump({"workspace": "/tmp/x"}, allow_unicode=True), encoding="utf-8")
    src = SystemSource(tmp_path, perf=Policy(cfg))
    out = asyncio.run(src.call_tool(_call("tune", reason="追延迟", preset="turbo")))
    assert out.ok
    saved = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert saved["policy"]["preset"] == "turbo"
    assert saved["workspace"] == "/tmp/x"     # 其余配置不许被写坏
    assert Policy(cfg).model.first_byte == 8.0


def test_stats_splits_total_and_first_byte() -> None:
    """首包与总时长必须分开：拿总时长去压 first_byte 会误杀。"""
    perf = Policy(None)
    for _ in range(2):
        perf.record("model", 30.0, ok=True, first=3.0)
    st = perf.stats()["model"]
    assert st["p50"] == 30.0 and st["first_p50"] == 3.0
    assert st["p90"] >= st["p50"]        # 小样本下 p90 不能反过来小于 p50
    tip = [t for t in perf.suggest() if t["key"] == "model.first_byte"]
    assert tip and tip[0]["to"] < perf.model.first_byte

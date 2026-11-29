from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_CACHE_KEYS = ("cached_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def cached_tokens_of(usage: dict[str, Any] | None) -> int:
    """从 provider 返回的 usage 里取命中前缀缓存的 token 数。

    兼容三种口径：OpenAI 的 `prompt_tokens_details.cached_tokens`、
    顶层 `cached_tokens`、Anthropic 的 `cache_read_input_tokens`。
    取不到就返回 0，不猜。
    """
    if not usage:
        return 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        value = details.get("cached_tokens")
        if value is not None:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                return 0
    for key in _CACHE_KEYS[:2]:
        value = usage.get(key)
        if value is not None:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                return 0
    return 0


@dataclass
class UsageMeter:
    """进程级调用计量：调用次数 + token + 缓存命中，并可设置预算上限（0 表示不限）。"""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    max_calls: int = 0
    max_tokens: int = 0

    def record(self, usage: dict[str, Any] | None) -> None:
        self.calls += 1
        if not usage:
            return
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.cached_tokens += cached_tokens_of(usage)

    def exceeded(self) -> str | None:
        """超出预算时返回原因，未超限返回 None。"""
        if self.max_calls and self.calls >= self.max_calls:
            return f"调用预算已用尽（{self.calls}/{self.max_calls} 次）"
        if self.max_tokens and self.prompt_tokens + self.completion_tokens >= self.max_tokens:
            total = self.prompt_tokens + self.completion_tokens
            return f"token 预算已用尽（{total}/{self.max_tokens}）"
        return None

    def cache_hit_rate(self) -> float:
        """已命中缓存的 prompt token 占比；没有 prompt token 时记 0，不臆造。"""
        if self.prompt_tokens <= 0:
            return 0.0
        return round(self.cached_tokens / self.prompt_tokens, 4)

    def snapshot(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_rate": self.cache_hit_rate(),
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "max_calls": self.max_calls,
            "max_tokens": self.max_tokens,
        }


def classify_cache(
    exact_prompt: int,
    exact_cached: int,
    prefix_prompt: int,
    prefix_cached: int,
) -> str:
    """按两次实测结果判定通道的缓存口径：none / exact / prefix。

    - 同一请求重发都命中不到两成 → 视为没有可用的缓存；
    - 重发命中、但尾部改一句就归零 → 只做整段逐字匹配；
    - 尾部改一句仍有命中 → 前缀增量缓存可用。
    判定只用实测数字，不做推断。
    """
    if exact_prompt <= 0:
        return "unknown"
    exact_rate = exact_cached / exact_prompt
    if exact_rate < 0.2:
        return "none"
    if prefix_prompt > 0 and prefix_cached / prefix_prompt >= 0.2:
        return "prefix"
    return "exact"


_VERDICTS = {
    "prefix": "前缀增量缓存可用：稳住前缀（固定 system + 固定工具清单）就能吃到红利",
    "exact": "只按整段逐字匹配命中：同一请求重复跑能省，多步 Agent 循环拿不到红利",
    "none": "没有可用缓存：该通道不报或不启用缓存，省不了",
    "unknown": "测不出（prompt token 为 0，通道没回报用量）",
}


def cache_verdict_text(verdict: str) -> str:
    return _VERDICTS.get(verdict, f"未知判定：{verdict}")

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

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import Any

from .core.limits import RateLimiter
from .sources.base import CapabilitySource
from .types import Risk, ToolCall, ToolResult, ToolSpec
from .utils import dumps
from .core.schema import check as schema_check
from .core.schema import flatten as schema_flatten


class CapabilityRegistry:
    """Single entry point for every capability, regardless of its channel."""

    def __init__(
        self,
        cache_ttl: float = 60.0,
        cache_max: int = 128,
        channel_concurrency: int = 3,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._sources: dict[str, CapabilitySource] = {}
        self._specs: dict[str, ToolSpec] = {}
        self._dispatch: dict[str, tuple[CapabilitySource, str]] = {}
        self._errors: dict[str, str] = {}
        # 幂等只读工具的结果缓存：写工具与非幂等工具不缓存。
        self._cache: dict[str, tuple[float, ToolResult]] = {}
        self._cache_ttl = max(0.0, cache_ttl)
        self._cache_max = max(0, cache_max)
        # 按通道并发上限；<=0 表示不限制。
        self._channel_concurrency = max(0, channel_concurrency)
        self._channel_semaphores: dict[str, asyncio.Semaphore] = {}
        self.rate_limiter = rate_limiter

    def add_source(self, source: CapabilitySource) -> None:
        self._sources[source.name] = source

    def source(self, name: str) -> CapabilitySource | None:
        return self._sources.get(name)

    def has_source(self, name: str) -> bool:
        return name in self._sources

    @property
    def errors(self) -> dict[str, str]:
        return dict(self._errors)

    async def refresh(self) -> None:
        specs: dict[str, ToolSpec] = {}
        dispatch: dict[str, tuple[CapabilitySource, str]] = {}
        errors: dict[str, str] = {}

        for source in self._sources.values():
            try:
                tools = await source.list_tools()
            except Exception as exc:  # noqa: BLE001 - one bad channel must not kill the rest
                errors[source.name] = f"{type(exc).__name__}: {exc}"
                continue
            for spec in tools:
                # A namespaced name (e.g. browser.open, demo.health) is kept as-is;
                # bare names get the source prefix (e.g. echo.add).
                qualified = spec.name if "." in spec.name else f"{source.name}.{spec.name}"
                specs[qualified] = replace(spec, name=qualified, source=source.name)
                dispatch[qualified] = (source, spec.name)

        self._specs = specs
        self._dispatch = dispatch
        self._errors = errors

    def list_tools(self) -> list[ToolSpec]:
        return sorted(self._specs.values(), key=lambda s: s.name)

    def get(self, name: str) -> ToolSpec | None:
        key = self.resolve(name)
        return self._specs.get(key) if key else None

    def resolve(self, name: str) -> str | None:
        if name in self._specs:
            return name
        suffix = "." + name
        matches = [k for k in self._specs if k.endswith(suffix)]
        return matches[0] if len(matches) == 1 else None

    async def call(self, call: ToolCall, use_cache: bool = True) -> ToolResult:
        key = self.resolve(call.name)
        if key is None:
            return ToolResult(call_id=call.call_id, ok=False, error=f"unknown tool: {call.name}")
        source, original = self._dispatch[key]
        if self.rate_limiter is not None and not self.rate_limiter.allow(source.name):
            return ToolResult(
                call_id=call.call_id,
                ok=False,
                error=(
                    f"rate limited: {source.name} 超过 "
                    f"{self.rate_limiter.limit_for(source.name)} 次/分钟"
                ),
            )
        spec = self._specs[key]
        # 接口是窄的：schema 声明了什么就只接受什么，多传/少传/类型不对一律在入口拦，
        # 别让各源自己 if 判断，错法各不相同还查不出来。
        issues = schema_check(spec.input_schema, call.arguments)
        if issues:
            return ToolResult(
                call_id=call.call_id,
                ok=False,
                error=f"{key} 参数不合规，按 schema 改一次：\n{schema_flatten(issues)}",
            )
        cache_key = self._cache_key(key, call.arguments) if self._cacheable(spec) else None
        if cache_key is not None and use_cache:
            hit = self._cache_get(cache_key)
            if hit is not None:
                return replace(hit, call_id=call.call_id, meta={**hit.meta, "cached": True})
        sem = self._semaphore_for(source.name)
        if sem is not None:
            async with sem:
                result = await self._invoke(source, original, call)
        else:
            result = await self._invoke(source, original, call)
        if cache_key is not None and result.ok:
            self._cache_put(cache_key, result)
        return result

    async def _invoke(
        self, source: CapabilitySource, original: str, call: ToolCall
    ) -> ToolResult:
        try:
            return await source.call_tool(
                ToolCall(
                    name=original,
                    arguments=call.arguments,
                    call_id=call.call_id,
                    cancel_event=call.cancel_event,
                )
            )
        except Exception as exc:  # noqa: BLE001 - 工具异常必须变成工具结果，不许带崩整轮
            return ToolResult(
                call_id=call.call_id,
                ok=False,
                error=f"工具执行异常 {type(exc).__name__}: {exc}",
            )

    def _semaphore_for(self, source_name: str) -> asyncio.Semaphore | None:
        if self._channel_concurrency <= 0:
            return None
        sem = self._channel_semaphores.get(source_name)
        if sem is None:
            sem = asyncio.Semaphore(self._channel_concurrency)
            self._channel_semaphores[source_name] = sem
        return sem

    def _cacheable(self, spec: ToolSpec) -> bool:
        return self._cache_ttl > 0 and spec.idempotent and spec.risk == Risk.READ

    @staticmethod
    def _cache_key(name: str, arguments: dict[str, Any]) -> str:
        return dumps({"n": name, "a": arguments}, sort_keys=True)

    def _cache_get(self, key: str) -> ToolResult | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        expires, result = entry
        if time.time() >= expires:
            self._cache.pop(key, None)
            return None
        return result

    def _cache_put(self, key: str, result: ToolResult) -> None:
        if len(self._cache) >= self._cache_max:
            oldest = next(iter(self._cache))
            self._cache.pop(oldest, None)
        self._cache[key] = (time.time() + self._cache_ttl, result)

    async def cancel(self) -> None:
        """Best-effort cancellation across all sources (e.g. kill running scripts)."""
        for source in self._sources.values():
            cancel = getattr(source, "cancel", None)
            if callable(cancel):
                try:
                    await cancel()
                except Exception:  # noqa: BLE001 - best-effort
                    pass

    async def health(self) -> list[dict[str, Any]]:
        rows = []
        for name, source in self._sources.items():
            try:
                ok, detail = await source.health()
            except Exception as exc:  # noqa: BLE001
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            rows.append({"source": name, "ok": ok, "detail": detail})
        return rows

    def snapshot(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for spec in self._specs.values():
            by_kind[spec.kind.value] = by_kind.get(spec.kind.value, 0) + 1
        return {
            "sources": list(self._sources),
            "tools": len(self._specs),
            "by_kind": by_kind,
            "errors": self._errors,
        }

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai() for spec in self.list_tools()]

    async def aclose(self) -> None:
        for source in self._sources.values():
            try:
                await source.aclose()
            except BaseException:  # noqa: BLE001 - 关停阶段连异常组一起吞，不能让清理把进程带崩
                pass

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return dumps(self.snapshot())

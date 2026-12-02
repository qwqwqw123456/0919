from __future__ import annotations

import os
from typing import Any, Callable

from .openai_compat import _model_lock


def _as_dict(obj: Any) -> dict[str, Any]:
    """LiteLLM 返回 pydantic 对象，测试里是 dict；统一成 dict 再取字段。"""
    if isinstance(obj, dict):
        return obj
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return dump()
    return {}


class LiteLLMProvider:
    """LiteLLM 通道：把「重试、流式解析、分片归并、用量统计」交给成熟库。

    对本项目只保留三件事：同一把模型锁（LongCat 并发会 401）、返回结构与
    OpenAICompatProvider 完全一致、错误原样抛给上层（不吞成通用异常）。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        api_key_env: str = "OPENAI_API_KEY",
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        policy: Any = None,
    ) -> None:
        import litellm

        litellm.suppress_debug_info = True
        self._litellm = litellm
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.model = model
        self.temperature = temperature
        self.policy = policy

    def _timeout(self) -> float | None:
        if self.policy is None:
            return None
        try:
            timeout = self.policy.httpx_timeout("model")
            return float(getattr(timeout, "read", None) or getattr(timeout, "connect", None) or 0) or None
        except Exception:  # noqa: BLE001 - 策略给不出超时就交给库默认
            return None

    def _kwargs(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], stream: bool) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": f"openai/{self.model}",
            "api_base": self.base_url,
            "custom_llm_provider": "openai",
            "messages": messages,
            "temperature": self.temperature,
            "max_retries": 0,
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if stream:
            kwargs["stream"] = True
        timeout = self._timeout()
        if timeout:
            kwargs["timeout"] = timeout
        return kwargs

    @staticmethod
    def _normalize(resp: Any) -> dict[str, Any]:
        data = _as_dict(resp)
        return {
            "choices": data.get("choices") or [{"message": {"content": "", "tool_calls": []}}],
            "usage": data.get("usage") or {},
            "model": data.get("model") or "",
        }

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        async with _model_lock():
            resp = await self._litellm.acompletion(**self._kwargs(messages, tools, stream=False))
        return self._normalize(resp)

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_delta: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """流式：文本增量即时交给 on_delta，tool_calls 分片按 index 归并后一次性返回。"""
        chunks: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        model_name = ""
        async with _model_lock():
            stream = await self._litellm.acompletion(**self._kwargs(messages, tools, stream=True))
            async for chunk in stream:
                data = _as_dict(chunk)
                model_name = data.get("model") or model_name
                if data.get("usage"):
                    usage = data["usage"]
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = _as_dict(choices[0].get("delta") or choices[0].get("message") or {})
                text = delta.get("content") or ""
                if text:
                    chunks.append(text)
                    if on_delta is not None:
                        result = on_delta(text)
                        if hasattr(result, "__await__"):
                            await result
                for piece in delta.get("tool_calls") or []:
                    piece = _as_dict(piece)
                    idx = int(piece.get("index") or 0)
                    slot = calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if piece.get("id"):
                        slot["id"] = piece["id"]
                    fn = _as_dict(piece.get("function") or {})
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
        tool_calls = [calls[idx] for idx in sorted(calls)]
        message: dict[str, Any] = {"role": "assistant", "content": "".join(chunks) or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"choices": [{"message": message}], "usage": usage, "model": model_name}

    async def aclose(self) -> None:
        return None

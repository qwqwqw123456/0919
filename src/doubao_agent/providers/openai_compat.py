from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
from typing import Any, Callable

import httpx

_LOCKS: dict[int, asyncio.Lock] = {}


class FirstTokenTimeout(Exception):
    """首字迟迟不来：直接放弃本通道，交给上层换备通道，而不是继续干等。"""


def _model_lock() -> asyncio.Lock:
    """同一事件循环内串行化模型请求。

    LongCat 这类端点对同一 key 的并发请求直接回 401 invalid_api_key（实测 3 并发全 401、
    单发 200），并发打过去等于整批失败，只能排队发；同进程的自主循环与定时任务共用这把锁。
    """
    loop = asyncio.get_running_loop()
    lock = _LOCKS.get(id(loop))
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[id(loop)] = lock
    return lock


class OpenAICompatProvider:
    """OpenAI 兼容端点。

    超时、重试、退避、连接池参数全部来自 `core.netpolicy.Policy`（policy=None 时用内置默认）。
    provider 只负责「同一次请求内的瞬时错误」（网络错、429、5xx），
    模型级重试交给 Agent._complete，两层不叠加放大。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        api_key_env: str = "OPENAI_API_KEY",
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        extra_headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        policy: Any = None,
        first_token_timeout: float = 0.0,
    ) -> None:
        self.model = model
        # 0 = 不设上限；>0 时首字超过该秒数就弃流走备通道（实测主通道会 6s 与 69s 横跳）
        self.first_token_timeout = float(first_token_timeout or 0.0)
        self.temperature = temperature
        self.policy = policy
        key = api_key or os.environ.get(api_key_env, "")
        headers = {"Content-Type": "application/json", **(extra_headers or {})}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if client is not None:
            self._client = client
            self._client_kw: dict[str, Any] | None = None
        else:
            snap = policy.snapshot() if policy is not None else None
            n = snap["net"] if snap else None
            limits = (
                httpx.Limits(
                    max_keepalive_connections=n.keepalive,
                    max_connections=n.max_connections,
                )
                if n is not None
                else httpx.Limits()
            )
            timeout = (
                policy.httpx_timeout("model") if policy is not None else httpx.Timeout(120.0)
            )
            self._client_kw = dict(
                base_url=base_url.rstrip("/"),
                headers=headers,
                timeout=timeout,
                trust_env=True,
                limits=limits,
                http2=bool(n.http2) if n is not None else False,
            )
            self._client = httpx.AsyncClient(**self._client_kw)

    async def _recycle_client(self) -> None:
        """丢掉旧连接池重建。

        宿主代理会掐掉空闲 keep-alive 连接，长驻进程复用这些死连接时 httpx 只能
        等到超时才报错（前台 run 是新进程所以看不出问题）。传输层报错后重建，
        下一次请求就能拿到活连接。
        """
        if self._client_kw is None:
            return
        try:
            await self._client.aclose()
        except Exception:  # noqa: BLE001 - 关不掉也不影响重建
            pass
        self._client = httpx.AsyncClient(**self._client_kw)

    def _spec(self) -> tuple[Any, Any]:
        if self.policy is None:
            return None, None
        snap = self.policy.snapshot()
        return snap["net"], snap["model"]

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        net, model = self._spec()
        attempts = (net.retries + 1) if net is not None else 1
        timeout = self.policy.httpx_timeout("model") if self.policy is not None else None
        last: Exception | None = None
        started = time.perf_counter()
        # 常驻进程里连接池会被宿主代理掐死（复用即 ReadTimeout）。这里按请求独立建连接：
        # 多一次 TLS 握手的代价（~0.3s）换掉"整个任务等 90s 才失败"，长驻场景划算。
        live = self._client
        temp = None
        if self._client_kw is not None:
            temp = httpx.AsyncClient(**self._client_kw)
            live = temp
        async with _model_lock():
            try:
                return await self._complete_with(live, payload, timeout, attempts, net, started)
            finally:
                if temp is not None:
                    await temp.aclose()

    async def _complete_with(self, live, payload, timeout, attempts, net, started):
        last: Exception | None = None
        for attempt in range(attempts):
            try:
                kwargs: dict[str, Any] = {"json": payload}
                if timeout is not None:
                    kwargs["timeout"] = timeout
                response = await live.post("/chat/completions", **kwargs)
                if response.status_code >= 400:
                    body_text = response.text or ""
                    # 厂商把「同 key 并发」也回成 401 invalid_api_key：串行锁只在本进程生效，
                    # 跨进程（手动 run + 守护进程）撞上了靠退避重试接住，不能一律当密钥失效。
                    concurrent_auth = response.status_code == 401 and "invalid_api_key" in body_text
                    retryable = concurrent_auth or (
                        net is not None and response.status_code in net.retry_status
                    )
                    # 用异常把状态码带上，避免上层只能看字符串
                    err = httpx.HTTPStatusError(
                        f"HTTP {response.status_code}: {(response.text or '')[:400]}",
                        request=response.request,
                        response=response,
                    )
                    if retryable and attempt + 1 < attempts:
                        last = err
                        delay = (
                            self.policy.sleep_backoff("net", attempt + 1)
                            if self.policy is not None
                            else 1.0 + attempt
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise err
                body = response.json()
                if self.policy is not None:
                    elapsed = time.perf_counter() - started
                    self.policy.record("model", elapsed, ok=True, first=elapsed)
                break
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last = exc
                timed_out = isinstance(exc, httpx.TimeoutException)
                can_retry = not timed_out or (net is not None and net.retry_on_timeout)
                if can_retry and attempt + 1 < attempts and self.policy is not None:
                    # 连接池里的死连接先换掉，否则重试仍然命中同一条断链
                    await self._recycle_client()
                    await asyncio.sleep(self.policy.sleep_backoff("net", attempt + 1))
                    continue
                if timed_out and attempt == 0 and attempts > 1 and self._client_kw is not None:
                    # 超时默认不重试是对的（端点真卡死会 ×N 等），但常驻进程首次超时
                    # 多半是代理掐掉的空闲连接：换一条连接重试一次，且只一次。
                    await self._recycle_client()
                    continue
                if self.policy is not None:
                    self.policy.record("model", time.perf_counter() - started, ok=False)
                raise
        else:  # pragma: no cover - 上面的分支都会 break/raise
            if last is not None:
                raise last

        choices = body.get("choices") or []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}

        tool_calls: list[dict[str, Any]] = []
        for call in message.get("tool_calls") or []:
            raw_args = call["function"].get("arguments") or "{}"
            try:
                arguments = json.loads(raw_args)
            except json.JSONDecodeError:
                arguments = {"_raw": raw_args}
            tool_calls.append(
                {"id": call.get("id", ""), "name": call["function"]["name"], "arguments": arguments}
            )
        return {
            "content": message.get("content"),
            "tool_calls": tool_calls,
            "usage": body.get("usage"),
        }


    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_delta: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """流式版本：边收边把增量文本交给 on_delta，返回结构与 complete() 一致。

        tool_calls 在流式里是按 index 分片下发的（id/name 先到、arguments 一片片拼），
        这里按 index 归并，保证上层看到的结构和非流式完全一样。
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        net, _ = self._spec()
        timeout = self.policy.httpx_timeout("model") if self.policy is not None else None
        started = time.perf_counter()
        live = self._client
        temp = None
        if self._client_kw is not None:
            temp = httpx.AsyncClient(**self._client_kw)
            live = temp
        content_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] | None = None
        first_at: float | None = None
        try:
            async with _model_lock():
                kwargs: dict[str, Any] = {"json": payload}
                if timeout is not None:
                    kwargs["timeout"] = timeout
                async with live.stream("POST", "/chat/completions", **kwargs) as response:
                    if response.status_code >= 400:
                        body = (await response.aread()).decode("utf-8", "replace")
                        err = httpx.HTTPStatusError(
                            f"HTTP {response.status_code}: {body[:400]}",
                            request=response.request,
                            response=response,
                        )
                        if self.policy is not None:
                            self.policy.record("model", time.perf_counter() - started, ok=False)
                        raise err
                    lines = response.aiter_lines()
                    watchdog = self.first_token_timeout if self.first_token_timeout > 0 else None
                    seen_first = watchdog is None
                    while True:
                        try:
                            if not seen_first:
                                line = await asyncio.wait_for(lines.__anext__(), timeout=watchdog)
                            else:
                                line = await lines.__anext__()
                        except StopAsyncIteration:
                            break
                        except asyncio.TimeoutError as exc:
                            raise FirstTokenTimeout(
                                f"首字 {watchdog:.0f}s 内未到，弃流走备通道"
                            ) from exc
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        text = delta.get("content")
                        if text:
                            if not seen_first:
                                first_at = time.perf_counter() - started
                            seen_first = True
                            content_parts.append(text)
                            if on_delta is not None:
                                result = on_delta(text)
                                if inspect.isawaitable(result):
                                    await result
                        for part in delta.get("tool_calls") or []:
                            if not seen_first:
                                first_at = time.perf_counter() - started
                            seen_first = True
                            idx = int(part.get("index") or 0)
                            slot = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if part.get("id"):
                                slot["id"] = part["id"]
                            fn = part.get("function") or {}
                            if fn.get("name"):
                                slot["name"] = fn["name"]
                            if fn.get("arguments"):
                                slot["arguments"] += fn["arguments"]
            if self.policy is not None:
                # 流结束但既没内容也没工具调用 = 空响应，属于失败样本：
                # 记成 ok=True 会把 p50 拉低（实测混进 0.97s 的样本），后面的建议全被带偏
                ok = bool(content_parts) or bool(calls)
                self.policy.record(
                    "model", time.perf_counter() - started, ok=ok, first=first_at
                )
        finally:
            if temp is not None:
                await temp.aclose()

        tool_calls: list[dict[str, Any]] = []
        for idx in sorted(calls):
            slot = calls[idx]
            try:
                arguments = json.loads(slot["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {"_raw": slot["arguments"]}
            tool_calls.append({"id": slot["id"], "name": slot["name"], "arguments": arguments})
        return {
            "content": "".join(content_parts) or None,
            "tool_calls": tool_calls,
            "usage": usage,
        }

    async def aclose(self) -> None:
        await self._client.aclose()

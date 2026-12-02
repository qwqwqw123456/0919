from __future__ import annotations

from typing import Any, Protocol


class ModelProvider(Protocol):
    """Minimal chat-completion interface with tool calling."""

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Return {"content": str | None, "tool_calls": [{"id","name","arguments"}]}"""
        ...

    async def aclose(self) -> None: ...


def build_provider(cfg: dict[str, Any], bridge: Any = None, policy: Any = None) -> ModelProvider:
    provider = (cfg or {}).get("provider", "mock")
    if provider in ("host", "doubao", "native"):
        from .host import HostProvider

        if bridge is None:
            # 未配置宿主桥时退回 mock，避免运行时崩溃；仅用于本地无宿主开发。
            from .mock import MockProvider

            return MockProvider(script=cfg.get("script") if cfg else None)
        return HostProvider(
            bridge=bridge,
            capability=cfg.get("capability", "model.complete"),
            model=cfg.get("model"),
            temperature=float(cfg.get("temperature", 0.2)),
        )
    if provider == "litellm":
        # 这条通道已删除：LiteLLM 自带连接池，在本机代理环境实测 4/6 次断流（MidStreamFallbackError），
        # 真实任务 240 秒零输出。显式报错而不是静默退回，避免配置写着 litellm 却跑在别处。
        raise ValueError(
            "model.provider=litellm 已移除（本机实测断流 4/6）；请改回 openai，"
            "或换到无代理直连环境并重新验证 20 次以上"
        )

    if provider in ("openai", "openai-compatible", "openai_compat"):
        from .openai_compat import OpenAICompatProvider

        base_url = str((cfg or {}).get("base_url") or "").strip()
        if not base_url:
            # 没有地址就不猜：避免误连 api.openai.com 产生意外费用。
            import sys

            print(
                "[warn] model.provider=openai 但未配置 model.base_url，已退回 mock",
                file=sys.stderr,
            )
            from .mock import MockProvider

            return MockProvider(script=cfg.get("script") if cfg else None)
        return OpenAICompatProvider(
            base_url=base_url,
            api_key=cfg.get("api_key", ""),
            api_key_env=cfg.get("api_key_env", "OPENAI_API_KEY"),
            model=cfg.get("model", "gpt-4o-mini"),
            temperature=float(cfg.get("temperature", 0.2)),
            extra_headers=cfg.get("headers") or {},
            policy=policy,
            first_token_timeout=float(cfg.get("first_token_timeout") or 0.0),
        )
    from .mock import MockProvider

    return MockProvider(script=cfg.get("script") if cfg else None)

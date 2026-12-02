from __future__ import annotations

import time
from typing import Any

from ..types import Risk, SourceKind, ToolCall, ToolResult, ToolSpec
from ..utils import dumps, infer_risk, jsonable
from .bridge import HostBridge
from .browser import browser_specs
from .desktop import desktop_specs


class NativeSource:
    """Every Doubao native capability, discovered from the host manifest.

    Discovery comes first, so new host capabilities need no code change.
    If the host exposes no manifest, fall back to the built-in browser/desktop
    catalog so the agent still has eyes and hands.
    """

    name = "native"
    kind = SourceKind.NATIVE

    #: 宿主桥不可达时仍可原地执行的通用执行器：命令/代码跑在本机，不依赖宿主进程
    _LOCAL_EXEC = {
        "host.sandbox_execute_bash": "run_shell",
        "host.sandbox_execute_code": "run_python",
    }

    def __init__(
        self,
        bridge: HostBridge | None,
        fallback: bool = True,
        local_exec: Any = None,
    ) -> None:
        self.bridge = bridge
        self.fallback = fallback
        self.local_exec = local_exec
        self._discovered: list[ToolSpec] = []
        self._mode = "unavailable"

    def _to_spec(self, capability: dict[str, Any]) -> ToolSpec:
        name = str(capability["name"])
        description = str(capability.get("description") or "")
        schema = (
            capability.get("input_schema")
            or capability.get("inputSchema")
            or capability.get("parameters")
            or {"type": "object", "properties": {}}
        )
        raw_risk = capability.get("risk")
        risk: Risk
        if raw_risk:
            try:
                risk = Risk(str(raw_risk).upper())
            except ValueError:
                risk = infer_risk(name, description)
        else:
            risk = infer_risk(name, description)
        return ToolSpec(
            name=name,
            description=description,
            input_schema=schema,
            kind=SourceKind.NATIVE,
            risk=risk,
            source=self.name,
            idempotent=risk is Risk.READ,
            tags=tuple(capability.get("tags") or ()),
        )

    async def list_tools(self) -> list[ToolSpec]:
        if self.bridge is None:
            self._mode = "unavailable"
            return []

        bridge_up = True
        probe = getattr(self.bridge, "probe", None)
        if callable(probe):
            try:
                bridge_up = bool(await probe())
            except Exception:  # noqa: BLE001
                bridge_up = False
        try:
            capabilities = await self.bridge.list_capabilities()
        except Exception:  # noqa: BLE001 - discovery is best-effort
            capabilities = []

        if capabilities:
            self._discovered = [self._to_spec(c) for c in capabilities]
            self._mode = f"discovered:{len(self._discovered)}"
            return list(self._discovered)

        self._discovered = []
        if not bridge_up:
            # 宿主桥不在：浏览器/桌面这些必须宿主进程托底的能力一律不暴露，
            # 只留能就地跑的执行器，避免模型选中一个注定失败的工具。
            self._mode = "local exec only"
            return _local_exec_specs(self.name)
        self._discovered = []
        if not self.fallback:
            self._mode = "manifest empty"
            return []
        self._mode = "fallback catalog"
        return browser_specs(self.name) + desktop_specs(self.name)

    async def call_tool(self, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        if self.bridge is None:
            return ToolResult(call_id=call.call_id, ok=False, error="host bridge not configured")
        try:
            result = await self.bridge.invoke(call.name, dict(call.arguments))
        except Exception as exc:  # noqa: BLE001
            local_name = self._LOCAL_EXEC.get(call.name)
            if local_name and self.local_exec is not None:
                # 宿主进程不在时，命令/代码这类通用执行就落到本机跑，不整单失败
                local_call = ToolCall(
                    name=local_name,
                    arguments=dict(call.arguments),
                    call_id=call.call_id,
                    cancel_event=call.cancel_event,
                )
                return await self.local_exec(local_call)
            return ToolResult(
                call_id=call.call_id,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        content = result if isinstance(result, str) else dumps(jsonable(result))
        return ToolResult(
            call_id=call.call_id,
            ok=True,
            content=content,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    async def health(self) -> tuple[bool, str]:
        if self.bridge is None:
            return False, "host bridge not configured"
        if self._mode == "unavailable":
            return True, "host bridge connected (manifest pending)"
        if self._mode == "local exec only":
            return True, "host bridge unreachable; exec tools run locally"
        return True, f"{self._mode} @ host bridge"

    async def aclose(self) -> None:
        close = getattr(self.bridge, "aclose", None)
        if callable(close):
            await close()


def _local_exec_specs(source_name: str) -> list[ToolSpec]:
    """宿主桥不可达时暴露的本机执行器（命令与代码）。"""
    return [
        ToolSpec(
            name="host.sandbox_execute_bash",
            description="执行 shell 命令（只读命令走只读白名单；宿主桥不可达时在本机执行）",
            input_schema={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "要执行的 shell 命令"},
                    "cwd": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["command"],
            },
            kind=SourceKind.NATIVE,
            risk=Risk.READ,
            source=source_name,
            idempotent=False,
        ),
        ToolSpec(
            name="host.sandbox_execute_code",
            description="执行 Python 代码（宿主桥不可达时在本机执行）",
            input_schema={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "要执行的 Python 代码"},
                    "cwd": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["code"],
            },
            kind=SourceKind.NATIVE,
            risk=Risk.REVERSIBLE,
            source=source_name,
            idempotent=False,
        ),
    ]

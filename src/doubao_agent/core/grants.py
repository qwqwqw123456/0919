"""任务级临时授权：一次运行有效，结束即收回。

永久白名单（agent.yaml 的 egress_allow / scan_allow）适合"长期要打的固定目标"。
临时目标更适合"这次授权只测这一个站"：任务入口显式声明，运行期间放行，
任务结束自动失效，不污染配置文件，也不会泄漏给并发跑的其它任务
（用 contextvar，asyncio 每个任务一份 context）。

只在入口（/api/run 收任务那一步）解析，不在 agent 内部解析：
任务文本后面会混进网页内容、工具输出，那些不可信，不能靠它们给自己扩权。
"""

from __future__ import annotations

import ipaddress
import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

# 只认这一种写法，且必须在任务开头：`[AUTHORIZED: host, 1.2.3.4/32] 正文`
_TAG = re.compile(r"^\s*\[AUTHORIZED:\s*([^\]]{1,200})\]\s*", re.IGNORECASE)
_CURRENT: ContextVar[tuple[str, ...]] = ContextVar("agent_grants", default=())


def normalize(raw: list[str] | tuple[str, ...] | str) -> list[str]:
    """只留"精确域名 / 单个 IP / /32"；宽网段、通配域、协议头一律不收。"""
    if isinstance(raw, str):
        items = re.split(r"[,;\s]+", raw)
    else:
        items = list(raw)
    out: list[str] = []
    for item in items:
        token = str(item).strip().lower()
        if not token:
            continue
        if "://" in token:
            token = token.split("//", 1)[-1]
        for sep in ("/", "?", "#"):
            if sep == "/" and token.count("/") == 1 and token.split("/")[-1].isdigit():
                continue  # 形如 1.2.3.4/32，保留
            token = token.split(sep, 1)[0]
        token = token.split(":", 1)[0]
        if "*" in token or not token:
            continue
        if "/" in token:
            try:
                net = ipaddress.ip_network(token, strict=False)
            except ValueError:
                continue
            if net.prefixlen != net.max_prefixlen:   # 只收 /32
                continue
            out.append(str(net.network_address))
            continue
        try:
            out.append(str(ipaddress.ip_address(token)))
            continue
        except ValueError:
            pass
        if "." not in token or len(token) > 253:
            continue
        out.append(token)
    return list(dict.fromkeys(out))


def parse(task: str) -> tuple[str, list[str]]:
    """入口解析：返回（去掉标记的任务, 授权目标）。没标记就原样返回。"""
    match = _TAG.match(task or "")
    if not match:
        return task, []
    targets = normalize(match.group(1))
    cleaned = (task or "")[match.end():].strip()
    return cleaned, targets


@contextmanager
def grant(targets: list[str] | tuple[str, ...] | str) -> Iterator[list[str]]:
    granted = normalize(targets)
    token = _CURRENT.set(tuple(granted))
    try:
        yield granted
    finally:
        _CURRENT.reset(token)


def active() -> frozenset[str]:
    return frozenset(_CURRENT.get())

from __future__ import annotations

import asyncio
import os
import platform
import resource
import shutil
from pathlib import Path
from typing import Any

from ..types import Risk, SourceKind, ToolCall, ToolResult, ToolSpec


def _meminfo() -> dict[str, int]:
    """解析 /proc/meminfo，返回 kB 为单位的键值；非 Linux 或读不到时为空。"""
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    info[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        return info
    return info


def _thread_count() -> int | None:
    """读取本进程线程数；非 Linux 或读不到时返回 None。"""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def _collect(path: str) -> dict[str, Any]:
    mem = _meminfo()
    total_kb = mem.get("MemTotal")
    avail_kb = mem.get("MemAvailable")
    du = shutil.disk_usage(path) if path and os.path.isdir(path) else None
    # ru_maxrss 在 Linux 单位为 KB，macOS 为字节；这里按 KB 标注，跨平台仅作参考。
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics: dict[str, Any] = {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "pid": os.getpid(),
        "threads": _thread_count(),
        "memory_kb": {"total": total_kb, "available": avail_kb},
        "process_rss_kb": rss_kb,
    }
    if du is not None:
        metrics["disk"] = {"path": path, "total": du.total, "used": du.used, "free": du.free}
    return metrics


def _format(metrics: dict[str, Any]) -> str:
    mem = metrics["memory_kb"]
    lines = [
        f"平台：{metrics['platform']}",
        f"CPU 核数：{metrics['cpu_count']}",
        f"本进程 PID：{metrics['pid']}（线程 {metrics['threads'] if metrics['threads'] is not None else '未知'}）",
    ]
    if mem["total"] is not None:
        avail = mem["available"] if mem["available"] is not None else "未知"
        lines.append(f"内存：总 {mem['total']} KB / 可用 {avail} KB")
    else:
        lines.append("内存：当前平台不可读 /proc/meminfo")
    lines.append(f"本进程 RSS：{metrics['process_rss_kb']} KB")
    disk = metrics.get("disk")
    if disk:
        lines.append(
            f"磁盘（{disk['path']}）：总 {disk['total']} 字节 / 已用 {disk['used']} / 空闲 {disk['free']}"
        )
    return "\n".join(lines)



def _snapshot(workspace: str) -> dict[str, Any]:
    """一次拿齐常用状态：CPU/内存/磁盘/负载/开机时长/监听端口/内存 Top 进程。

    目的很直接：把"查系统状态"从 5–7 轮工具调用压成 1 次。
    全部读 /proc 与 os 接口，不起子进程，实测 < 20ms。
    """
    data: dict[str, Any] = {"workspace": workspace}
    try:
        data["loadavg"] = [round(v, 2) for v in os.getloadavg()]
    except (OSError, AttributeError):
        data["loadavg"] = None
    try:
        with open("/proc/uptime", encoding="utf-8") as fh:
            up = float(fh.read().split()[0])
        data["uptime_hours"] = round(up / 3600, 1)
    except (OSError, ValueError, IndexError):
        data["uptime_hours"] = None
    data.update(_collect(workspace))

    ports: list[int] = []
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(name, encoding="utf-8") as fh:
                for line in fh.readlines()[1:]:
                    fields = line.split()
                    if len(fields) > 3 and fields[3] == "0A":  # 0A = LISTEN
                        ports.append(int(fields[1].split(":")[1], 16))
        except (OSError, ValueError, IndexError):
            continue
    data["listening_ports"] = sorted(set(ports))[:30]

    tops: list[dict[str, Any]] = []
    try:
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                with open(f"/proc/{entry.name}/statm", encoding="utf-8") as fh:
                    rss_pages = int(fh.read().split()[1])
                with open(f"/proc/{entry.name}/comm", encoding="utf-8") as fh:
                    comm = fh.read().strip()[:24]
            except (OSError, ValueError, IndexError):
                continue
            tops.append({"pid": int(entry.name), "name": comm, "rss_kb": rss_pages * 4})
    except OSError:
        pass
    tops.sort(key=lambda item: -item["rss_kb"])
    data["top_processes"] = tops[:5]
    return data


def _format_snapshot(data: dict[str, Any]) -> str:
    mem = data.get("memory_kb") or {}
    lines = [
        f"CPU：{data.get('cpu_count')} 核 · 负载 {data.get('loadavg')} · 已运行 {data.get('uptime_hours')} 小时",
        f"内存：总 {(mem.get('total') or 0) // 1024} MB / 可用 {(mem.get('available') or 0) // 1024} MB",
    ]
    disk = data.get("disk")
    if disk:
        lines.append(
            f"磁盘（{disk['path']}）：总 {disk['total'] // 2**30} GB / 已用 {disk['used'] // 2**30} GB "
            f"/ 使用率 {disk['used'] / disk['total'] * 100:.1f}%"
        )
    if data.get("listening_ports"):
        lines.append(f"监听端口：{', '.join(str(p) for p in data['listening_ports'])}")
    tops = data.get("top_processes") or []
    if tops:
        lines.append("内存最大进程：" + "；".join(f"{t['name']}({t['pid']}) {t['rss_kb'] // 1024}MB" for t in tops))
    return "\n".join(lines)


def _session_counts(db_path: str) -> dict[str, Any]:
    """只读打开 agent.db，返回会话按状态的计数。"""
    import sqlite3

    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute("SELECT status, COUNT(*) FROM sessions GROUP BY status").fetchall()
    counts = {str(k): int(v) for k, v in rows}
    return {"by_status": counts, "total": sum(counts.values())}


def _audit_today(runs_dir: str, day: str) -> dict[str, Any]:
    """统计指定日期的审计事件条数，按文件增量缓存。

    本机单文件 open 约 9ms，904 个文件全量读要 8s，问一次就白等一次。
    缓存里存「路径 → (mtime, size, 总行数)」和「日期 → 路径 → 命中行数」：
    文件没变直接用旧值，只有正在写入的那个 audit.jsonl 需要重读。
    """
    import json as _json
    import os

    needle = f'"ts": "{day}'
    root = Path(runs_dir)
    if not root.is_dir():
        return {"files": 0, "total": 0, "matched": 0, "error": "runs 目录不存在"}

    cache_path = root.parent / ".agent" / "audit-cache.json"
    try:
        cache = _json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    lines_c = cache.get("lines") if isinstance(cache.get("lines"), dict) else {}
    hits_c = cache.get("hits") if isinstance(cache.get("hits"), dict) else {}
    day_hits = hits_c.get(day) if isinstance(hits_c.get(day), dict) else {}

    files = matched = 0
    new_lines: dict[str, list] = {}
    new_hits: dict[str, list] = {}
    for entry in os.scandir(root):
        if not entry.is_dir():
            continue
        target = os.path.join(entry.path, "audit.jsonl")
        try:
            st = os.stat(target)
        except OSError:
            continue
        files += 1
        sig = [round(st.st_mtime, 6), st.st_size]
        cached_lines = lines_c.get(target)
        cached_hits = day_hits.get(target)
        if (
            isinstance(cached_lines, list) and cached_lines[:2] == sig
            and isinstance(cached_hits, list) and cached_hits[:2] == sig
        ):
            new_lines[target] = cached_lines
            new_hits[target] = cached_hits
            matched += int(cached_hits[2])
            continue
        count = hit = 0
        try:
            with open(target, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    count += 1
                    if needle in line:
                        hit += 1
        except OSError:
            continue
        new_lines[target] = [*sig, count]
        new_hits[target] = [*sig, hit]
        matched += hit

    total = sum(int(v[2]) for v in new_lines.values() if isinstance(v, list) and len(v) >= 3)
    cache["lines"] = new_lines
    hits_c[day] = new_hits
    cache["hits"] = hits_c
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(_json.dumps(cache), encoding="utf-8")
    except OSError:
        pass
    return {"files": files, "total": total, "matched": matched, "day": day}


def _overview(workspace: str, db_path: str | None, runs_dir: str | None, day: str) -> dict[str, Any]:
    data = _snapshot(workspace)
    data["day"] = day
    if db_path and Path(db_path).exists():
        try:
            data["sessions"] = _session_counts(db_path)
        except Exception as exc:  # noqa: BLE001
            data["sessions"] = {"error": f"{type(exc).__name__}: {exc}"}
    if runs_dir:
        data["audit"] = _audit_today(runs_dir, day)
    return data


def _format_overview(data: dict[str, Any]) -> str:
    lines = [_format_snapshot(data)]
    sess = data.get("sessions") or {}
    if "by_status" in sess:
        parts = "、".join(f"{k} {v}" for k, v in sorted(sess["by_status"].items()))
        lines.append(f"会话（共 {sess['total']} 条）：{parts}")
    elif "error" in sess:
        lines.append(f"会话：统计失败 {sess['error']}")
    audit = data.get("audit") or {}
    if "matched" in audit:
        lines.append(
            f"审计（{audit.get('day')}）：当天 {audit['matched']} 条 / 累计 {audit['total']} 条（{audit['files']} 个文件）"
        )
    return "\n".join(lines)

async def _probe_tcp(host: str, port: int, timeout: float) -> dict[str, Any]:
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout
        )
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass
        return {"reachable": True, "host": host, "port": port, "timeout": timeout}
    except (OSError, asyncio.TimeoutError) as exc:
        return {
            "reachable": False,
            "host": host,
            "port": port,
            "timeout": timeout,
            "error": f"{type(exc).__name__}: {exc}",
        }


class SystemSource:
    """只读系统指标通道：供规划判断资源与可行性，不依赖 shell。"""

    name = "system"
    kind = SourceKind.BUILTIN

    def __init__(
        self,
        workspace: str | Path,
        db_path: str | Path | None = None,
        runs_dir: str | Path | None = None,
        perf: Any = None,
    ) -> None:
        self.workspace = str(workspace)
        self.db_path = str(db_path) if db_path else None
        self.runs_dir = str(runs_dir) if runs_dir else None
        self.perf = perf

    async def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="status",
                description=(
                    "读取当前运行环境的只读系统指标：CPU 核数、内存总量/可用、本进程 PID/线程/RSS、磁盘用量。"
                    "判断任务可行性、资源是否紧张时先查，不要凭感觉估算。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "要查磁盘用量的目录，默认工作区；可选",
                        }
                    },
                },
                kind=self.kind,
                risk=Risk.READ,
                idempotent=True,
                source=self.name,
            ),
            ToolSpec(
                name="overview",
                description=(
                    "一次性拿齐 Agent 自身运行全貌：会话按状态计数、当天审计事件条数、CPU/负载、内存、磁盘、"
                    "监听端口、内存 Top5 进程。凡是“统计一下现在有多少会话/今天跑了多少/系统状态如何”的复合问题，"
                    "只调它一次就够，不要再自己读 agent.db（会被安全策略拦）或用 shell 遍历 runs 目录。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "day": {"type": "string", "description": "审计日期 YYYY-MM-DD，默认今天"},
                        "path": {"type": "string", "description": "要查磁盘用量的目录，默认工作区；可选"},
                    },
                },
                kind=self.kind,
                risk=Risk.READ,
                idempotent=True,
                source=self.name,
            ),
            ToolSpec(
                name="snapshot",
                description=(
                    "一次性拿齐运行环境状态：CPU/负载/开机时长、内存、磁盘、监听端口、内存 Top5 进程。"
                    "凡是“看下系统状态/够不够用/哪里吃资源”这类问题，先用它一次拿全，"
                    "不要拆成多次 status 或 shell 反复查。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "要查磁盘用量的目录，默认工作区；可选"}
                    },
                },
                kind=self.kind,
                risk=Risk.READ,
                idempotent=True,
                source=self.name,
            ),
            ToolSpec(
                name="net_check",
                description=(
                    "对指定主机端口做一次只读 TCP 连通探测，判断网络可达性。"
                    "只建连后立即关闭，不发送业务数据；不可达返回原因。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "host": {"type": "string", "description": "主机名或 IP"},
                        "port": {"type": "integer", "description": "端口号"},
                        "timeout": {
                            "type": "number",
                            "description": "连接超时秒数，默认 3",
                            "default": 3.0,
                        },
                    },
                    "required": ["host", "port"],
                },
                kind=self.kind,
                risk=Risk.READ,
                idempotent=True,
                source=self.name,
            ),
            ToolSpec(
                name="policy",
                description=(
                    "读当前「网络通信 / 模型等待」策略：每项的值与来源（default/preset/agent.yaml/env）、"
                    "实测模型延迟 p50/p90 与失败数、允许的取值边界、以及基于实测的调整建议。"
                    "觉得慢、或想提速之前，先读它拿数据，不要凭感觉调参。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "section": {
                            "type": "string",
                            "enum": ["all", "net", "model"],
                            "description": "只看某一族，默认 all",
                        }
                    },
                },
                kind=self.kind,
                risk=Risk.READ,
                idempotent=True,
                source=self.name,
            ),
            ToolSpec(
                name="tune",
                description=(
                    "改「网络通信 / 模型等待」策略并立即生效、写回 agent.yaml：给 preset"
                    "（turbo 追延迟 / balanced 默认 / careful 追成功率），或给 changes 逐项改，"
                    "如「model.first_byte」→ 8、「net.retries」→ 2。越界会被拒绝并告知允许范围。"
                    "必须写 reason。改的是运行参数、不是任务内容，改完用同一任务复测才算提速成立。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "preset": {"type": "string", "description": "turbo / balanced / careful"},
                        "changes": {
                            "type": "object",
                            "description": "逐项改写，「族.字段」→ 值，例：{'model.first_byte': 8}",
                        },
                        "reason": {"type": "string", "description": "为什么改，要能被审计看懂"},
                        "persist": {
                            "type": "boolean",
                            "description": "是否写回 agent.yaml，默认 true；false 只影响本进程",
                        },
                    },
                    "required": ["reason"],
                },
                kind=self.kind,
                risk=Risk.REVERSIBLE,
                idempotent=False,
                source=self.name,
            ),
        ]

    async def call_tool(self, call: ToolCall) -> ToolResult:
        args = call.arguments or {}
        if call.name == "status":
            path = str(args.get("path") or self.workspace)
            try:
                metrics = _collect(path)
            except Exception as exc:  # noqa: BLE001 - 采集失败降级为错误结果，不炸主链路
                return ToolResult(
                    call_id=call.call_id, ok=False, error=f"{type(exc).__name__}: {exc}"
                )
            return ToolResult(
                call_id=call.call_id, ok=True, content=_format(metrics), meta={"metrics": metrics}
            )

        if call.name == "overview":
            from datetime import date

            day = str(args.get("day") or date.today().isoformat())
            path = str(args.get("path") or self.workspace)
            try:
                data = await asyncio.to_thread(_overview, path, self.db_path, self.runs_dir, day)
            except Exception as exc:  # noqa: BLE001
                return ToolResult(call_id=call.call_id, ok=False, error=f"{type(exc).__name__}: {exc}")
            return ToolResult(
                call_id=call.call_id, ok=True, content=_format_overview(data), meta={"overview": data}
            )

        if call.name == "snapshot":
            path = str(args.get("path") or self.workspace)
            try:
                data = await asyncio.to_thread(_snapshot, path)
            except Exception as exc:  # noqa: BLE001
                return ToolResult(call_id=call.call_id, ok=False, error=f"{type(exc).__name__}: {exc}")
            return ToolResult(
                call_id=call.call_id, ok=True, content=_format_snapshot(data), meta={"snapshot": data}
            )

        if call.name == "net_check":
            host = str(args.get("host") or "").strip()
            port_raw = args.get("port")
            try:
                port = int(port_raw)
            except (TypeError, ValueError):
                return ToolResult(call_id=call.call_id, ok=False, error="port 必须是整数")
            if not host:
                return ToolResult(call_id=call.call_id, ok=False, error="host 不能为空")
            timeout = float(args.get("timeout") or 3.0)
            probe = await _probe_tcp(host, port, timeout)
            content = (
                f"{host}:{port} 可达"
                if probe["reachable"]
                else f"{host}:{port} 不可达：{probe.get('error', '未知原因')}"
            )
            return ToolResult(
                call_id=call.call_id,
                ok=True,
                content=content,
                meta={"probe": probe},
            )

        if call.name == "policy":
            return self._policy_report(str(args.get("section") or "all"))

        if call.name == "tune":
            return await self._tune(args)

        return ToolResult(call_id=call.call_id, ok=False, error=f"unknown system tool: {call.name}")

    async def health(self) -> tuple[bool, str]:
        metrics = _collect(self.workspace)
        return True, f"cpu={metrics['cpu_count']} · rss={metrics['process_rss_kb']} KB"

    async def aclose(self) -> None:
        return None

    # ---------- 策略读写 ----------
    def _policy_report(self, section: str = "all") -> ToolResult:
        perf = self.perf
        if perf is None:
            return ToolResult(
                call_id="policy", ok=False, error="策略层未挂载：当前进程跑的是内置默认值，改不了"
            )
        from ..core.netpolicy import BOUNDS, PRESETS

        snap = perf.snapshot()
        rows = [r for r in perf.explain() if section == "all" or r["key"].startswith(section + ".")]
        stats = perf.stats()
        tips = perf.suggest()
        lines = [
            f"preset={snap.get('preset') or '（未设）'} version={snap.get('version')}",
            "实测：" + "；".join(
                (f"{fam} n={v['n']} 总时长 p50={v['p50']} p90={v['p90']} 失败={v['fails']}"
                 f"｜首包 n={v.get('first_n', 0)} p50={v.get('first_p50')} p90={v.get('first_p90')}")
                for fam, v in stats.items()
            ),
            "",
            "[当前值]",
        ]
        for r in rows:
            bounds = BOUNDS.get(r["key"])
            limit = f"  范围 {bounds[0]}~{bounds[1]}" if bounds else ""
            lines.append(f"{r['key']} = {r['value']}  ({r['source']}){limit}")
        tune = perf.last_tune()
        if tune:
            lines.append("")
            lines.append(f"[最近一次改动] {tune['at']} {tune['reason'][:120]}")
        lines.append("")
        lines.append("[可选 preset] " + ", ".join(sorted(PRESETS)))
        if tips:
            lines.append("")
            lines.append("[按实测的建议，只建议不自动改]")
            for tip in tips:
                lines.append(f"{tip['key']} → {tip['to']}：{tip['why']}")
        else:
            lines.append("")
            lines.append("[按实测的建议] 暂无（实测样本不足或当前值已贴合）")
        return ToolResult(
            call_id="policy",
            ok=True,
            content="\n".join(lines),
            meta={"policy": {"snapshot": {"preset": snap.get("preset"), "version": snap.get("version")},
                             "rows": rows, "stats": stats, "suggestions": tips}},
        )

    async def _tune(self, args: dict[str, Any]) -> ToolResult:
        perf = self.perf
        if perf is None:
            return ToolResult(
                call_id="tune", ok=False, error="策略层未挂载：当前进程跑的是内置默认值，改不了"
            )
        from ..core.netpolicy import PolicyError

        reason = str(args.get("reason") or "").strip()
        if not reason:
            return ToolResult(call_id="tune", ok=False, error="必须写 reason，说明为什么改")
        before = {r["key"]: r["value"] for r in perf.explain()}
        before_snap = perf.snapshot()
        persist = bool(args.get("persist", True))
        preset = str(args.get("preset") or "").strip()
        changes = args.get("changes") or {}
        if not preset and not isinstance(changes, dict):
            return ToolResult(call_id="tune", ok=False, error="changes 必须是「族.字段」→ 值的对象")
        if not preset and not changes:
            return ToolResult(call_id="tune", ok=False, error="preset 和 changes 至少给一个")
        try:
            if preset:
                perf.preset(preset, persist=persist)
            if changes:
                for key, value in changes.items():
                    # 逐项走 set()：_assign 里的边界与交叉校验在这一层，非法值当场拒
                    perf.set(key, value, persist=False)
                if persist and perf.path is not None:
                    perf._persist()
        except PolicyError as exc:
            return ToolResult(call_id="tune", ok=False, error=f"拒绝改动：{exc}")
        issues = perf.check_consistency()
        if issues:
            # 组合非法：把改动整体还原，不留半套配置
            from dataclasses import fields

            snap_before = perf.snapshot()
            for fam in ("net", "model"):
                for f in fields(snap_before[fam]):
                    perf.set(f"{fam}.{f.name}", getattr(before_snap[fam], f.name), persist=False)
            if persist and perf.path is not None:
                perf._persist()
            return ToolResult(
                call_id="tune",
                ok=False,
                error="改动组合不合法，已整体回滚：" + "；".join(issues),
            )
        after = {r["key"]: r["value"] for r in perf.explain()}
        diff = {
            k: [before.get(k), after.get(k)]
            for k in after
            if before.get(k) != after.get(k)
        }
        if diff:
            perf.note_tune(reason, {k: {"from": v[0], "to": v[1]} for k, v in diff.items()})
        if not diff:
            return ToolResult(
                call_id="tune", ok=True, content="值没变化（可能已经是目标值）",
                meta={"tune": {"reason": reason, "diff": {}, "persisted": persist}},
            )
        now = perf.snapshot()
        lines = [f"preset={now.get('preset') or '（保持）'} version={now.get('version')}", f"reason={reason}", ""]
        for k, (old_v, new_v) in diff.items():
            lines.append(f"{k}: {old_v} → {new_v}")
        lines.append("")
        lines.append(
            "注意：正在执行的这次调用用的是改动前的快照，新值从下一次网络/模型调用起生效；"
            "提没提速要用同一任务复测对比，不能凭感觉宣布。"
        )
        return ToolResult(
            call_id="tune",
            ok=True,
            content="\n".join(lines),
            meta={"tune": {"reason": reason, "diff": diff, "persisted": persist,
                           "version": perf.version}},
        )

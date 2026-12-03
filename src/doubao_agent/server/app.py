from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from ..config import Config
from ..core.netpolicy import PRESETS, PolicyError
from ..core.approval import ApprovalStore
from ..core.a2a import A2AHandler
from ..core.watcher import _run_watcher
from ..runtime import Runtime
from ..voice.ws import handle_voice_ws
from ..types import ToolSpec

STATIC_DIR = Path(__file__).parent / "static"


def _resolve_perf(runtime: Runtime) -> Any:
    """策略层缺失时现场补一份，控制台永远不该因为「没挂 perf」而 404。"""
    perf = getattr(getattr(runtime, "agent", None), "perf", None)
    if perf is not None:
        return perf
    from ..core.netpolicy import Policy

    path = getattr(getattr(runtime, "config", None), "config_path", None)
    perf = Policy(str(path) if path else None)
    agent = getattr(runtime, "agent", None)
    if agent is not None:
        try:
            agent.perf = perf
        except Exception as exc:  # noqa: BLE001 - 挂不上就退回默认策略，但必须可见
            print(f"[warn] 性能策略未能挂载：{type(exc).__name__}: {exc}", file=sys.stderr)
    return perf


def _base_url(config: Config) -> str:
    host = (config.serve_host or "127.0.0.1").strip() or "127.0.0.1"
    port = int(getattr(config, "port", 0) or 8765)
    return f"http://{host}:{port}"


def _tool_dict(spec: ToolSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "kind": spec.kind.value,
        "risk": spec.risk.value,
        "source": spec.source,
        "schema": spec.input_schema,
    }


def _verify_webhook_signature(token: str, body: bytes, header: str) -> bool:
    """校验入站 webhook 签名（``X-Agent-Signature: sha256=<hexdigest>``）。

    未带签名头表示不走签名，交由令牌中间件把关；带了签名头但未配令牌则无法验签。
    """
    if not header:
        return True
    if not token:
        return False
    expected = hmac.new(token.encode(), body, hashlib.sha256).hexdigest()
    supplied = header.split("=", 1)[1].strip() if "=" in header else header.strip()
    return hmac.compare_digest(expected, supplied)


class EventBus:
    """Fan-out of agent events to SSE subscribers (bounded, drop-on-full)."""

    def __init__(self) -> None:
        self._subs: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subs.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subs.discard(queue)

    def publish(self, event: dict[str, Any]) -> None:
        for queue in list(self._subs):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass


FRESH_INTERVAL = 20 * 3600  # 20 小时；避免同一天重复抓


async def _run_tree_fresh(runtime: Runtime) -> None:
    """每天最多一次抓 CISA KEV 进 P 队列；失败只记日志，不影响服务。"""
    from ..core.freshness import Freshness
    from ..core.skilltree import TreeLedger

    while True:
        try:
            root = Path(runtime.config.workspace) / "tree"
            mark = root / "fresh-last.json"
            due = True
            if mark.is_file():
                try:
                    last = float(json.loads(mark.read_text(encoding="utf-8")).get("ts") or 0)
                    due = time.time() - last >= FRESH_INTERVAL
                except (OSError, ValueError, json.JSONDecodeError):
                    due = True
            if due and root.is_dir():
                ledger = TreeLedger(root)
                res = await asyncio.to_thread(Freshness(ledger).fetch, days=30, limit=40)
                mark.write_text(json.dumps({"ts": round(time.time(), 3), "ok": res.get("ok"),
                                            "added": res.get("added", 0), "total": res.get("total", 0),
                                            "error": res.get("error", "")}, ensure_ascii=False),
                                encoding="utf-8")
        except Exception as exc:  # 后台任务不能把服务带下去
            print(f"[tree-fresh] {type(exc).__name__}: {exc}", flush=True)
        await asyncio.sleep(3600)


async def _run_scheduler(runtime: Runtime, bus: EventBus) -> None:
    """Poll due cron schedules and dispatch them concurrently (bounded, non-blocking)."""

    interval = runtime.config.scheduler_interval
    # 后台并发单独一份额度：前台手动任务不跟 cron 抢，cron 反过来在前台忙时让路
    semaphore = asyncio.Semaphore(
        max(1, int(getattr(runtime.config, "background_concurrency", 2) or 2))
    )
    inflight: set[str] = set()
    tasks: set[asyncio.Task[Any]] = set()

    async def dispatch(schedule: dict[str, Any], task: str | None = None) -> None:
        schedule_id = schedule["id"]
        if getattr(runtime, "foreground", 0) > 0:
            # 有人正等着结果：这轮先不跑，也不 mark_ran，下一轮轮询自然重试
            inflight.discard(schedule_id)
            return
        async with semaphore:
            try:
                bus.publish(
                    {"type": "schedule_start", "id": schedule_id, "name": schedule["name"]}
                )
                await runtime.start_run(task or schedule["task"], foreground=False)
            except Exception as exc:  # noqa: BLE001 - one schedule must not kill the loop
                # 吞异常可以，但必须留证据：否则失败任务在库里只有 "failed"，无从诊断
                import traceback

                print(
                    f"[schedule] #{schedule_id} {schedule['name']} failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                traceback.print_exc()
            finally:
                runtime.scheduler.mark_ran(schedule_id)
                inflight.discard(schedule_id)

    # 停机窗口里错过的触发先补回来：每个计划补跑一次，错过次数落进 schedule_skips
    try:
        for schedule in runtime.scheduler.catch_up():
            bus.publish(
                {
                    "type": "schedule_missed",
                    "id": schedule["id"],
                    "name": schedule["name"],
                    "missed": schedule["missed"],
                }
            )
            print(
                f"[catch-up] {schedule['name']} 错过 {schedule['missed']} 次，补跑一次",
                flush=True,
            )
            inflight.add(schedule["id"])
            task = asyncio.create_task(
                dispatch(schedule, task=f"（补跑：停机期间错过 {schedule['missed']} 次）{schedule['task']}")
            )
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    except Exception as exc:  # noqa: BLE001 - 补跑失败不影响正常轮询
        print(f"[catch-up] skipped: {type(exc).__name__}: {exc}", flush=True)

    try:
        while True:
            try:
                for schedule in runtime.scheduler.due():
                    if schedule["id"] in inflight:
                        continue
                    inflight.add(schedule["id"])
                    task = asyncio.create_task(dispatch(schedule))
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
            except Exception:  # noqa: BLE001 - the loop must never die
                pass
            await asyncio.sleep(interval)
    finally:
        for task in list(tasks):
            task.cancel()


async def _run_autopilot(runtime: Runtime, bus: EventBus) -> None:
    """常驻自主推进：按节拍挑目标往下走，前台有人等着就让路。"""
    from ..core.autopilot import step_once

    while True:
        try:
            if getattr(runtime, "foreground", 0) == 0:
                out = await step_once(runtime, hook=bus.publish)
                if out.get("verdict"):
                    print(
                        f"[autopilot] goal #{out.get('goal')} {out.get('verdict')} "
                        f"progress={out.get('progress')}pct session={out.get('session_id')}",
                        flush=True,
                    )
        except Exception as exc:  # noqa: BLE001 - 自主循环不能因为一轮失败就死
            import traceback

            print(f"[autopilot] failed: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
        await asyncio.sleep(max(30.0, float(runtime.config.autopilot_interval)))


def create_app(config: Config) -> FastAPI:
    state: dict[str, Runtime] = {}
    bus = EventBus()
    # 持有后台任务强引用，避免事件循环在任务完成前将其回收。
    _bg_tasks: set[asyncio.Task[Any]] = set()

    def _spawn(coro: Any) -> None:
        task = asyncio.create_task(coro)
        _bg_tasks.add(task)
        task.add_done_callback(_bg_tasks.discard)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 无人值守入口也得有审批人：否则 _ask 一律硬拒，任务做不完只会被反复重开
        from ..core.suspend import SuspendApprover

        approver = SuspendApprover(config.db_path, getattr(config, "approval_timeout", 1800.0) or 1800.0)
        runtime = await Runtime.build(config, approver)
        state["runtime"] = runtime
        # 上次进程被杀留下的 running 会话会一直占着并发位，看起来像“新任务排队不动”。
        # 启动时统一收尾：进程都不在了，这些会话不可能再推进。
        try:
            runtime.agent.sessions.reap_stale_running()
        except Exception:  # noqa: BLE001 - 收尾失败不该挡住启动
            pass
        state["a2a"] = A2AHandler(runtime, _base_url(config))
        scheduler_task = None
        watcher_task = None
        fresh_task = asyncio.create_task(_run_tree_fresh(runtime))
        autopilot_task = None
        if getattr(runtime.config, "autopilot_enabled", False):
            autopilot_task = asyncio.create_task(_run_autopilot(runtime, bus))
        if runtime.config.scheduler_enabled:
            scheduler_task = asyncio.create_task(_run_scheduler(runtime, bus))
        if runtime.config.watch_enabled:
            watcher_task = asyncio.create_task(_run_watcher(runtime, bus))
        try:
            yield
        finally:
            for task in list(_bg_tasks):
                task.cancel()
            if autopilot_task is not None:
                autopilot_task.cancel()
            if scheduler_task is not None:
                scheduler_task.cancel()
            if watcher_task is not None:
                watcher_task.cancel()
            fresh_task.cancel()
            await runtime.aclose()

    app = FastAPI(title="Doubao Agent Console", lifespan=lifespan)

    auth_token = (config.auth_token or "").strip()

    def _extract_provided(headers: Any, cookies: Any) -> str:
        """从请求头/cookie 取凭据；WS 握手与 HTTP 请求共用同一口径。

        只认已配置的共享令牌这一种真实凭据；任何客户端可伪造的身份头
        （Remote-User / X-Forwarded-User / X-Real-IP 之类）都不进授权判断。
        """
        bearer = headers.get("authorization", "")
        if bearer.lower().startswith("bearer "):
            bearer = bearer[7:]
        return headers.get("x-agent-token") or bearer or cookies.get("agent_token", "")

    def _authorized(request: Request) -> bool:
        """与 /api 中间件同一套凭据口径，供 A2A 端点复用。"""
        if not auth_token:
            return True
        provided = _extract_provided(request.headers, request.cookies)
        return bool(provided) and hmac.compare_digest(provided, auth_token)

    @app.middleware("http")
    async def require_token(request, call_next):
        """配置了 auth_token 时，所有 /api/* 需携带令牌。

        令牌可来自 X-Agent-Token、Authorization: Bearer、查询参数 ?token= 或 cookie；
        用查询参数通过一次后会种下 HttpOnly cookie，方便浏览器直接打开控制台。
        静态页本身不拦，页面里由 JS 从 localStorage 读取令牌。
        """
        if not auth_token or not request.url.path.startswith("/api/"):
            return await call_next(request)
        provided = _extract_provided(request.headers, request.cookies)
        # 签名旁路只对 webhook 端点开放：其它路径带个假 x-agent-signature 就能免令牌（实测绕过）。
        # 路径必须精确匹配，不能用后缀匹配——否则任何 /api/xxx/webhook 新路径都会白捡一条旁路。
        sig_bypass = (
            request.url.path == "/api/webhook"
            and bool(request.headers.get("x-agent-signature"))
        )
        if not provided and not sig_bypass:
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        if provided and not hmac.compare_digest(provided, auth_token):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        response = await call_next(request)
        return response

    def rt() -> Runtime:
        return state["runtime"]

    @app.websocket("/voice/ws")
    async def voice_ws(websocket: WebSocket):
        """手机/浏览器一路麦：发 PCM16 20ms 帧，收事件 JSON 与回复音频二进制。

        WS 握手不经过上面的 HTTP 中间件，必须在这里单独过一遍同一套凭据校验；
        未授权直接在 accept 前断开（1008），不能先握手再拒。
        """
        if auth_token:
            provided = _extract_provided(websocket.headers, websocket.cookies)
            if not provided or not hmac.compare_digest(provided, auth_token):
                await websocket.close(code=1008)
                return
        await websocket.accept()
        runtime = rt()
        if getattr(runtime, "voice", None) is None:
            await websocket.send_json({"type": "error", "text": "语音通道未启用"})
            await websocket.close()
            return
        session = runtime.voice.make_session()
        pending: list[Any] = []

        async def recv():
            if pending:
                return pending.pop(0)
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                return None
            if msg.get("bytes") is not None:
                return msg["bytes"]
            return msg.get("text")

        async def send_json(payload):
            await websocket.send_json(payload)

        async def send_bytes(data):
            await websocket.send_bytes(data)

        try:
            await handle_voice_ws(recv, send_json, send_bytes, session)
        except WebSocketDisconnect:
            pass
        finally:
            session.close()

    def _bridge_report(runtime: Any) -> dict[str, Any]:
        """宿主桥是单点：健康检查必须显式报它的状态，别等能力塌了才发现。

        configured=False 表示压根没配（能力面先天缺一块）；
        native_tools 掉到 0 表示桥连不上且没有本地兜底 —— 这就是事故信号。
        """
        cfg = getattr(runtime.config, "bridge", {}) or {}
        native = [
            spec for spec in runtime.registry.list_tools() if getattr(spec, "source", "") == "native"
        ]
        native_source = runtime.registry.source("native")
        mode = str(getattr(native_source, "_mode", "") or "")
        # 桥连不上但本地能跑命令 → 能力没塌，但宿主侧（浏览器/桌面）确实没了，
        # 别把这种情况报成 healthy，否则「任务莫名失败」永远查不到源头。
        local_only = mode == "local exec only"
        return {
            "configured": bool(cfg.get("enabled") and cfg.get("url")),
            "url": str(cfg.get("url") or ""),
            "fallback": bool(cfg.get("fallback", True)),
            "native_tools": len(native),
            "mode": mode,
            "exec_local": local_only,
            "healthy": len(native) > 0 and not local_only,
        }

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        runtime = rt()
        try:
            # 僵尸会话：只有 start、没有任何终态。这类「看起来还在跑」的空转
            # 以前不会出现在任何告警里，健康检查直接报数。
            # 审计日志不会写终态，只看日志会把已取消/已完成的历史会话也算进来，
            # 所以以会话库状态为准：库里不是 running 的不算僵尸。
            dangling = runtime.agent.audit.dangling(min_age_sec=600)
            store = getattr(runtime.agent, "sessions", None)
            if store is not None:
                # 会话库是活着的唯一凭据：库里没有记录＝早于库重建的历史日志，不可能在跑；
                # 库里有记录但不是 running＝已结束。只有库里仍标 running 的才是真僵尸。
                dangling = [
                    item for item in dangling
                    if (store.get(item["session"]) or {}).get("status") == "running"
                ]
        except Exception:  # noqa: BLE001 - 健康检查不能因为审计读失败而挂
            dangling = []
        return {
            "status": "ok",
            "registry": runtime.registry.snapshot(),
            "sources": await runtime.registry.health(),
            "usage": runtime.usage.snapshot(),
            "host_bridge": _bridge_report(runtime),
            "dangling_sessions": len(dangling),
            "oldest_dangling_sec": dangling[0]["age_sec"] if dangling else 0,
        }

    @app.get("/api/tools")
    async def tools() -> list[dict[str, Any]]:
        return [_tool_dict(spec) for spec in rt().registry.list_tools()]

    @app.get("/api/skills")
    async def skills() -> list[dict[str, Any]]:
        return [
            {
                "name": skill.name,
                "description": skill.description,
                "version": skill.version,
                "tags": list(skill.tags),
                "executable": skill.executable,
                "entry": skill.entry,
                "risk": skill.risk,
            }
            for skill in rt().skills.list()
        ]

    @app.get("/api/knowledge")
    async def knowledge_list() -> list[dict[str, Any]]:
        return rt().knowledge.list_documents()

    @app.post("/api/knowledge")
    async def knowledge_add(payload: dict[str, Any]) -> dict[str, Any]:
        title = (payload or {}).get("title", "").strip()
        text = (payload or {}).get("text", "").strip()
        if not title or not text:
            raise HTTPException(status_code=400, detail="title and text are required")
        doc_id = rt().knowledge.add_text(
            title,
            text,
            source=(payload or {}).get("source", ""),
            domain=(payload or {}).get("domain", ""),
        )
        return {"id": doc_id}

    @app.get("/api/knowledge/search")
    async def knowledge_search(q: str = "", limit: int = 4, domain: str = "") -> list[dict[str, Any]]:
        return await rt().knowledge.asearch(q, limit=limit, domain=domain or None)

    @app.delete("/api/knowledge/{doc_id}")
    async def knowledge_remove(doc_id: int) -> dict[str, Any]:
        if not rt().knowledge.remove(doc_id):
            raise HTTPException(status_code=404, detail="document not found")
        return {"deleted": doc_id}

    @app.get("/api/sessions")
    async def sessions() -> list[dict[str, Any]]:
        return rt().sessions.list()

    @app.get("/api/sessions/{session_id}")
    async def session_detail(session_id: str) -> dict[str, Any]:
        runtime = rt()
        info = runtime.sessions.get(session_id)
        if info is None:
            raise HTTPException(status_code=404, detail="session not found")
        return {
            "session": info,
            "messages": runtime.sessions.messages(session_id),
            "artifacts": runtime.sessions.artifacts(session_id),
        }

    @app.get("/api/sessions/{session_id}/audit")
    async def session_audit(session_id: str) -> list[dict[str, Any]]:
        return rt().agent.audit.read(session_id)

    @app.get("/api/metrics")
    async def metrics(session: str | None = None) -> dict[str, Any]:
        return rt().telemetry.summary(session)

    @app.get("/api/sessions/{session_id}/trace")
    async def session_trace(session_id: str) -> list[dict[str, Any]]:
        return rt().telemetry.list(session_id)

    def _perf() -> Any:
        return _resolve_perf(rt())
        return perf

    @app.get("/api/policy")
    async def policy_show() -> dict[str, Any]:
        perf = _perf()
        snap = perf.snapshot()
        return {
            "preset": snap.get("preset", ""),
            "version": snap.get("version", 0),
            "presets": sorted(PRESETS),
            "rows": perf.explain(),
            "stats": perf.stats(),
            "suggest": perf.suggest(),
            "path": str(perf.path) if perf.path else "",
        }

    @app.post("/api/policy/preset")
    async def policy_preset(payload: dict[str, Any]) -> dict[str, Any]:
        name = str((payload or {}).get("name", "")).strip()
        try:
            return _perf().preset(name)
        except PolicyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/policy/set")
    async def policy_set(payload: dict[str, Any]) -> dict[str, Any]:
        items = (payload or {}).get("items")
        if not isinstance(items, dict) or not items:
            raise HTTPException(status_code=400, detail="items 需要是 {key: value} 的非空对象")
        try:
            return _perf().set_many(items)
        except PolicyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _tree() -> Any:
        tree = getattr(rt(), "tree", None)
        if tree is None or not tree.ready:
            raise HTTPException(status_code=404, detail="技能树台账未启用")
        return tree

    @app.get("/api/tree")
    async def tree_state() -> dict[str, Any]:
        return _tree().state()

    @app.post("/api/tree/ingest")
    async def tree_ingest(payload: dict[str, Any]) -> dict[str, Any]:
        session_id = str((payload or {}).get("session", "")).strip()
        if not session_id:
            raise HTTPException(status_code=400, detail="session 不能为空")
        rec = rt().ingest_tree(session_id)
        return {"ingested": bool(rec), "record": rec}

    @app.post("/api/tree/scan")
    async def tree_scan(payload: dict[str, Any]) -> dict[str, Any]:
        limit = int((payload or {}).get("limit", 20) or 20)
        rows = rt().sessions.list()[: max(1, min(limit, 200))]
        done, skipped, failed = 0, 0, 0
        for row in rows:
            try:
                rec = rt().ingest_tree(str(row.get("id") or ""))
            except Exception:  # noqa: BLE001 - 单条失败不能中断扫描
                failed += 1
                continue
            done += 1 if rec else 0
            skipped += 0 if rec else 1
        return {"scanned": len(rows), "written": done, "skipped": skipped, "failed": failed}

    @app.post("/api/tree/fresh")
    async def tree_fresh(payload: dict[str, Any]) -> dict[str, Any]:
        from ..core.freshness import Freshness

        days = int((payload or {}).get("days", 30) or 30)
        limit = int((payload or {}).get("limit", 50) or 50)
        fresh = Freshness(_tree())
        return await asyncio.to_thread(fresh.fetch, days=max(0, days), limit=max(1, min(limit, 200)))

    @app.get("/api/tree/export")
    async def tree_export() -> dict[str, Any]:
        tree = _tree()
        path = tree.export(tree.root / "tree-export.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_path"] = str(path)
        return payload

    @app.get("/api/tree/lookup")
    async def tree_lookup(q: str = "", limit: int = 20) -> dict[str, Any]:
        from ..core.wordindex import lookup

        return lookup(q, limit=limit)

    @app.get("/api/tree/diff")
    async def tree_diff() -> dict[str, Any]:
        return _tree().diff()

    @app.get("/api/tree/pulse")
    async def tree_pulse(q: str = "", limit: int = 6) -> dict[str, Any]:
        """任务文本 → 推演路径（T0→T4），页面据此跑流光。"""
        return _tree().pulse(q, limit=max(1, min(limit, 10)))

    @app.get("/api/tree/tools")
    async def tree_tools(no: int = 0) -> dict[str, Any]:
        state = _tree().state()
        if no:
            cat = state["cats"].get(str(no))
            if cat is None:
                raise HTTPException(status_code=404, detail=f"没有第 {no} 类")
            return {"ok": True, "no": no, "tools": cat.get("tools_detail") or [],
                    "fails": cat.get("fails") or 0, "fail_last": cat.get("fail_last"),
                    "host": state["host"]}
        return {"ok": True, "tools": state["tool_totals"], "host": state["host"],
                "strategy": state["strategy"]}

    @app.get("/api/tree/auto")
    async def tree_auto(min_count: int = 2, min_sessions: int = 2) -> dict[str, Any]:
        """按给定门槛试算自动边，不改图谱；用于判断降门槛后会多出多少连线。"""
        st = _tree().state(edge_min_count=max(1, min(min_count, 20)),
                           edge_min_sessions=max(1, min(min_sessions, 20)))
        return {"ok": True, "min_count": min_count, "min_sessions": min_sessions,
                "auto": st["auto_edges"], "tool_edges": st["tool_edges"],
                "counts": {"auto": len(st["auto_edges"]), "tool": len(st["tool_edges"]),
                           "curated": len(st["edges"])}}

    @app.get("/api/tree/fails")
    async def tree_fails(no: int = 0) -> dict[str, Any]:
        data = _tree().fails()
        if no:
            return {"ok": True, "traces": [t for t in data["traces"] if t["no"] == no]}
        return data

    @app.get("/api/tree/strategy")
    async def tree_strategy_get() -> dict[str, Any]:
        return {"ok": True, **_tree().strategy()}

    @app.post("/api/tree/strategy")
    async def tree_strategy_set(payload: dict[str, Any]) -> dict[str, Any]:
        from ..core.skilltree import parse_strategy

        text = str((payload or {}).get("text") or "")
        if (payload or {}).get("preview"):
            # 只预览，不落盘、不动权限层
            return {"ok": True, "preview": True, **parse_strategy(text)}
        strat = await asyncio.to_thread(_tree().save_strategy, text)
        # 立刻灌进权限层，下一次工具调用就按新策略拦
        try:
            rt().agent.policy.deny = _tree().deny_rules()
        except Exception:  # noqa: BLE001 - 热更新失败不回滚已保存策略
            pass
        return {"ok": True, **strat}

    @app.post("/api/tree/triage")
    async def tree_triage(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        from ..core.freshness import triage_markdown

        only = str((payload or {}).get("id", "") or "")
        path = await asyncio.to_thread(triage_markdown, _tree(), None, only=only)
        return {"ok": True, "path": str(path), "markdown": path.read_text(encoding="utf-8")}

    @app.get("/api/tree/download")
    async def tree_download(which: str = "agent") -> FileResponse:
        """词条库 / Agent 索引原始 JSON，本地直出，不依赖远端 CDN。"""
        name = {"agent": "sec-agent-index.json", "words": "sec-words.json"}.get(which)
        if name is None:
            raise HTTPException(status_code=400, detail="which 只能是 agent 或 words")
        path = Path(__file__).resolve().parents[3] / "data" / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"缺少 {name}")
        return FileResponse(path, media_type="application/json",
                            filename=("网安Agent索引-2667条.json" if which == "agent" else "网安词条库-2667条.json"))

    @app.post("/api/sessions/{session_id}/resume")
    async def resume_session(session_id: str) -> dict[str, Any]:
        runtime = rt()
        info = runtime.sessions.get(session_id)
        if info is None:
            raise HTTPException(status_code=404, detail="session not found")

        async def _background() -> None:
            try:
                await runtime.start_run(info["task"], session_id, on_event=bus.publish)
            except Exception as exc:  # noqa: BLE001 - keep the console alive
                runtime.sessions.finish(session_id, f"{type(exc).__name__}: {exc}", "failed")

        _spawn(_background())
        return {"session_id": session_id, "status": "resuming"}

    @app.post("/api/sessions/{session_id}/cancel")
    async def cancel_session(session_id: str) -> dict[str, Any]:
        runtime = rt()
        if runtime.sessions.get(session_id) is None:
            raise HTTPException(status_code=404, detail="session not found")
        cancelled = runtime.cancel_session(session_id)
        return {"session_id": session_id, "status": "cancelling" if cancelled else "idle"}

    @app.get("/api/approvals")
    async def list_approvals(status: str = "pending") -> dict[str, Any]:
        """控制台弹窗的数据源：只看不改，点了才调下面的 POST。"""
        store = ApprovalStore(rt().config.db_path)
        try:
            items = [dict(item) for item in store.list(status)]
            for item in items:
                item.pop("token", None)  # 一次性凭证不下发前端
            return {"items": items}
        finally:
            store.close()

    @app.post("/api/approvals/{request_id}")
    async def decide_approval(request_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        decision = str((payload or {}).get("decision") or "").strip().lower()
        allow = decision in ("allow", "approved", "yes", "true", "1")
        store = ApprovalStore(rt().config.db_path)
        try:
            request = store.decide(
                request_id,
                allow,
                token=str((payload or {}).get("token") or ""),
                by=str((payload or {}).get("by") or "console"),
                note=str((payload or {}).get("note") or ""),
            )
            return request
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            store.close()

    @app.post("/api/run")
    async def run(payload: dict[str, Any]) -> dict[str, Any]:
        from ..core import grants

        raw_task = (payload or {}).get("task", "").strip()
        # 入口解析（只在这里解析）：任务开头的 [AUTHORIZED: ...] 标记 + payload 显式字段，
        # 两者取并集；任务正文里的标记会被剥掉，免得模型把它当内容复述。
        task, tagged = grants.parse(raw_task)
        explicit = (payload or {}).get("allow_targets") or []
        allow_targets = grants.normalize(list(explicit) + tagged) if explicit or tagged else []
        if not task:
            raise HTTPException(status_code=400, detail="task is required")
        runtime = rt()
        session_id = runtime.sessions.create(task)

        async def _background() -> None:
            try:
                await runtime.start_run(task, session_id, on_event=bus.publish, allow_targets=allow_targets)
            except Exception as exc:  # noqa: BLE001 - keep the console alive
                runtime.sessions.finish(session_id, f"{type(exc).__name__}: {exc}", "failed")

        _spawn(_background())
        return {"session_id": session_id, "status": "started"}

    @app.post("/api/webhook")
    async def webhook(request: Request) -> dict[str, Any]:
        """入站事件触发：外部系统带令牌或 HMAC 签名起一个任务。

        body: ``{"task": "...", "event": "可选事件名", "payload": {...}}``。
        签名头 ``X-Agent-Signature: sha256=<raw body 的 HMAC-SHA256 摘要>``。
        """
        runtime = rt()
        body = await request.body()
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="invalid JSON")
        task = str((payload or {}).get("task", "")).strip()
        if not task:
            raise HTTPException(status_code=400, detail="task is required")
        if not _verify_webhook_signature(auth_token, body, request.headers.get("x-agent-signature", "")):
            raise HTTPException(status_code=401, detail="invalid signature")

        session_id = runtime.sessions.create(task)
        event = str((payload or {}).get("event", "")).strip()

        async def _background() -> None:
            try:
                await runtime.start_run(task, session_id, on_event=bus.publish)
            except Exception as exc:  # noqa: BLE001 - keep the console alive
                runtime.sessions.finish(session_id, f"{type(exc).__name__}: {exc}", "failed")

        _spawn(_background())
        bus.publish({"type": "webhook_start", "session": session_id, "event": event})
        return {"session_id": session_id, "status": "started", "event": event}

    @app.post("/api/parallel")
    async def parallel(payload: dict[str, Any]) -> dict[str, Any]:
        task = (payload or {}).get("task", "").strip()
        if not task:
            raise HTTPException(status_code=400, detail="task is required")
        subtasks = (payload or {}).get("subtasks")
        if subtasks is not None and isinstance(subtasks, list):
            subtasks = [str(s).strip() for s in subtasks if str(s).strip()]
        review = bool((payload or {}).get("review", False))

        runtime = rt()

        async def _background() -> None:
            try:
                await runtime.make_coordinator().run_parallel(
                    task, subtasks=subtasks, on_event=bus.publish, review=review
                )
            except Exception as exc:  # noqa: BLE001 - keep the console alive
                bus.publish({"type": "finish", "task": task, "answer": f"{type(exc).__name__}: {exc}"})

        _spawn(_background())
        return {"task": task, "status": "started"}

    @app.get("/api/events")
    async def events() -> StreamingResponse:
        queue = bus.subscribe()

        async def generator():
            try:
                while True:
                    event = await queue.get()
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except asyncio.CancelledError:
                raise
            finally:
                bus.unsubscribe(queue)

        return StreamingResponse(generator(), media_type="text/event-stream")

    @app.get("/api/schedules")
    async def schedules() -> list[dict[str, Any]]:
        return rt().scheduler.list()

    @app.post("/api/schedules")
    async def add_schedule(payload: dict[str, Any]) -> dict[str, Any]:
        name = (payload or {}).get("name", "").strip() or "schedule"
        cron = (payload or {}).get("cron", "").strip()
        task = (payload or {}).get("task", "").strip()
        if not cron or not task:
            raise HTTPException(status_code=400, detail="cron and task are required")
        try:
            schedule_id = rt().scheduler.add(name, cron, task)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"id": schedule_id, "next_run": rt().scheduler.get(schedule_id)["next_run"]}

    @app.delete("/api/schedules/{schedule_id}")
    async def remove_schedule(schedule_id: int) -> dict[str, Any]:
        if not rt().scheduler.remove(schedule_id):
            raise HTTPException(status_code=404, detail="schedule not found")
        return {"deleted": schedule_id}

    @app.post("/api/schedules/{schedule_id}/toggle")
    async def toggle_schedule(schedule_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        enabled = bool((payload or {}).get("enabled", True))
        if not rt().scheduler.set_enabled(schedule_id, enabled):
            raise HTTPException(status_code=404, detail="schedule not found")
        return {"id": schedule_id, "enabled": enabled}

    @app.post("/api/schedules/{schedule_id}/run")
    async def run_schedule(schedule_id: int) -> dict[str, Any]:
        runtime = rt()
        schedule = runtime.scheduler.get(schedule_id)
        if schedule is None:
            raise HTTPException(status_code=404, detail="schedule not found")
        bus.publish({"type": "schedule_start", "id": schedule_id, "name": schedule["name"]})
        _spawn(runtime.start_run(schedule["task"], on_event=bus.publish))
        runtime.scheduler.mark_ran(schedule_id, now=time.time())
        return {"id": schedule_id, "status": "started"}

    @app.get("/.well-known/agent-card.json")
    @app.get("/agent.json")
    async def agent_card() -> JSONResponse:
        """A2A Agent Card：公开可读，只暴露名称/能力清单，不含令牌与路径。"""
        return JSONResponse(state["a2a"].card())

    @app.get("/a2a")
    async def a2a_card() -> JSONResponse:
        return JSONResponse(state["a2a"].card())

    @app.post("/a2a")
    async def a2a_endpoint(request: Request):
        """A2A JSON-RPC 入口；``message/stream`` 走 SSE，其余返回单个 JSON-RPC 响应。"""
        if not _authorized(request):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        try:
            payload = json.loads(await request.body() or b"{}")
        except json.JSONDecodeError:
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "invalid JSON"},
                }
            )
        handler = state["a2a"]
        method = str((payload or {}).get("method") or "") if isinstance(payload, dict) else ""
        if method == "message/stream":
            async def generator():
                async for item in handler.stream(payload):
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

            return StreamingResponse(generator(), media_type="text/event-stream")
        return JSONResponse(await handler.handle(payload))

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/static/tree.html")
    async def tree_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "tree.html")

    return app

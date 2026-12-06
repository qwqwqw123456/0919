"""HTTP 服务：REST API + 控制台页面。只依赖标准库。"""
from __future__ import annotations

import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import cron
from .registry import Registry
from .runtime import Runtime, next_epoch
from .store import Store

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
LOCK = threading.RLock()


def _json(handler: BaseHTTPRequestHandler, obj: Any, code: int = 200) -> None:
    body = json.dumps(obj, ensure_ascii=False, default=str).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def _text(handler: BaseHTTPRequestHandler, text: str, code: int = 200,
          ctype: str = "text/plain; charset=utf-8") -> None:
    body = text.encode()
    handler.send_response(code)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class App:
    """把 store / registry / runtime 组装成可路由的应用。"""

    def __init__(self, db_path: str, interval: int = 20):
        self.store = Store(db_path)
        self.registry = Registry(db_path)
        # shell 动作默认在工程根目录执行，任务里可用相对路径，搬目录不会断
        self.runtime = Runtime(self.store, self.registry, interval=interval,
                               cwd=str(WEB_DIR.parent))
        self.started_at = int(time.time())
        self.seeded = self.registry.seed_defaults()

    def stats(self) -> dict[str, Any]:
        out = {"ok": True, "uptime_s": int(time.time()) - self.started_at,
               "runtime_running": self.runtime.running,
               "ticks": self.runtime.ticks, "executed": self.runtime.executed,
               "seeded_agents": self.seeded, "now": int(time.time())}
        out.update(self.store.stats())
        out.update(self.registry.stats())
        return out


class Handler(BaseHTTPRequestHandler):
    app: App = None  # type: ignore[assignment]
    server_version = "agentd/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,PATCH,DELETE,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/":
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path == "/api/health":
                return _json(self, {"ok": True, "ts": int(time.time())})
            if path == "/api/stats":
                with LOCK:
                    return _json(self, self.app.stats())
            if path == "/api/agents":
                with LOCK:
                    return _json(self, {"ok": True,
                                        "agents": [a.as_dict() for a in self.app.registry.list()]})
            if path.startswith("/api/agents/") and path.endswith("/runs"):
                aid = int(path.split("/")[3])
                with LOCK:
                    return _json(self, {"ok": True, "runs": self.app.registry.runs(aid)})
            if path.startswith("/api/agents/"):
                aid = int(path.split("/")[3])
                with LOCK:
                    agent = self.app.registry.get(aid)
                return _json(self, {"ok": agent is not None,
                                    "agent": agent.as_dict() if agent else None},
                             200 if agent else 404)
            if path == "/api/tasks":
                with LOCK:
                    return _json(self, {"ok": True,
                                        "tasks": [t.as_dict() for t in self.app.store.list_tasks()]})
            if path.startswith("/api/tasks/"):
                tid = int(path.split("/")[3])
                with LOCK:
                    task = self.app.store.get_task(tid)
                return _json(self, {"ok": task is not None,
                                    "task": task.as_dict() if task else None},
                             200 if task else 404)
            if path == "/api/logs":
                with LOCK:
                    return _json(self, {"ok": True, "logs": self.app.store.recent_logs(80)})
            return _text(self, "not found", 404)
        except Exception as exc:  # noqa: BLE001
            return _json(self, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        body = self._body()
        try:
            if path == "/api/agents":
                with LOCK:
                    agent = self.app.registry.create(
                        name=str(body.get("name", "")),
                        role=str(body.get("role", "")),
                        system_prompt=str(body.get("system_prompt", "")),
                        model=str(body.get("model", "")),
                        skills=list(body.get("skills") or []),
                        meta=dict(body.get("meta") or {}),
                    )
                    self.app.store.log(f"新建 agent: {agent.name}")
                return _json(self, {"ok": True, "agent": agent.as_dict()}, 201)
            if path == "/api/tasks":
                return self._create_task(body)
            if path.startswith("/api/tasks/") and path.endswith("/run"):
                tid = int(path.split("/")[3])
                from . import actions
                with LOCK:
                    task = self.app.store.get_task(tid)
                    if not task:
                        return _json(self, {"ok": False, "error": "任务不存在"}, 404)
                    ok, result = actions.run_action(task.action_type, task.payload)
                    nxt = next_epoch(task.schedule_type, task.schedule)
                    self.app.store.mark_run(tid, ok, result, nxt)
                    if task.schedule_type == "once":
                        self.app.store.update_task(tid, status="done")
                    self.app.store.log(
                        f"[手动执行 {tid}] {'成功' if ok else '失败'}: {result[:300]}",
                        task_id=tid, level="info" if ok else "error")
                return _json(self, {"ok": ok, "result": result})
            if path.startswith("/api/agents/") and path.endswith("/touch"):
                aid = int(path.split("/")[3])
                with LOCK:
                    self.app.registry.touch(aid, ok=bool(body.get("ok", True)),
                                            summary=str(body.get("summary", "")))
                return _json(self, {"ok": True})
            return _text(self, "not found", 404)
        except ValueError as exc:
            return _json(self, {"ok": False, "error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            return _json(self, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_PATCH(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        body = self._body()
        try:
            if path.startswith("/api/agents/"):
                aid = int(path.split("/")[3])
                with LOCK:
                    agent = self.app.registry.update(aid, **body)
                if not agent:
                    return _json(self, {"ok": False, "error": "agent 不存在"}, 404)
                return _json(self, {"ok": True, "agent": agent.as_dict()})
            if path.startswith("/api/tasks/"):
                tid = int(path.split("/")[3])
                with LOCK:
                    ok = self.app.store.update_task(tid, **body)
                return _json(self, {"ok": ok}, 200 if ok else 404)
            return _text(self, "not found", 404)
        except ValueError as exc:
            return _json(self, {"ok": False, "error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            return _json(self, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_DELETE(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        try:
            if path.startswith("/api/agents/"):
                aid = int(path.split("/")[3])
                with LOCK:
                    ok = self.app.registry.delete(aid)
                return _json(self, {"ok": ok})
            if path.startswith("/api/tasks/"):
                tid = int(path.split("/")[3])
                with LOCK:
                    ok = self.app.store.delete_task(tid)
                return _json(self, {"ok": ok})
            return _text(self, "not found", 404)
        except Exception as exc:  # noqa: BLE001
            return _json(self, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

    def _create_task(self, body: dict[str, Any]) -> None:
        title = str(body.get("title", "")).strip()
        if not title:
            return _json(self, {"ok": False, "error": "title 不能为空"}, 400)
        stype = str(body.get("schedule_type", "manual"))
        sched = str(body.get("schedule", ""))
        if stype == "cron":
            cron.Cron(sched)
        nxt = next_epoch(stype, sched)
        with LOCK:
            tid = self.app.store.add_task(
                title=title, schedule_type=stype, schedule=sched,
                action_type=str(body.get("action_type", "shell")),
                payload=dict(body.get("payload") or {}),
                confirm_level=str(body.get("confirm_level", "auto")),
                next_run_at=nxt)
            self.app.store.log(f"新建任务 {tid}: {title}")
        task = self.app.store.get_task(tid)
        return _json(self, {"ok": True, "task": task.as_dict() if task else None}, 201)

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        raw = self.rfile.read(min(n, 8 << 20))
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _static(self, rel: str) -> None:
        p = (WEB_DIR / rel).resolve()
        if not str(p).startswith(str(WEB_DIR.resolve())) or not p.is_file():
            return _text(self, "not found", 404)
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        body = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def serve(host: str, port: int, db_path: str, interval: int = 20,
          start_runtime: bool = True) -> ThreadingHTTPServer:
    app = App(db_path, interval=interval)
    Handler.app = app
    if start_runtime:
        app.runtime.start()
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    return httpd

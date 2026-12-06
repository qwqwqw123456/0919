"""调度运行时：后台线程扇描到期任务并执行，结果落库落日志。

设计约束：
- 单线程串行执行，避免同一任务被并发拉起；
- 每轮 tick 可单独调用（测试不必起线程）；
- 执行异常只记日志，绝不终止调度循环。
"""
from __future__ import annotations

import threading
import time
from datetime import datetime
from typing import Optional

from . import actions, cron
from .registry import Registry
from .store import Store

DEFAULT_INTERVAL = 20


def next_epoch(schedule_type: str, schedule: str, now: Optional[int] = None) -> Optional[int]:
    """算出下一次触发的 epoch；instant/manual 返回 None。"""
    now = int(time.time()) if now is None else now
    if schedule_type in ("manual", "instant"):
        return None
    if schedule_type == "once":
        try:
            return int(float(schedule))
        except (TypeError, ValueError):
            return None
    if schedule_type == "cron":
        try:
            c = cron.Cron(schedule)
        except ValueError:
            return None
        nxt = c.next_run(datetime.fromtimestamp(now))
        return int(nxt.timestamp()) if nxt else None
    if schedule_type == "interval":
        try:
            sec = int(float(schedule))
        except (TypeError, ValueError):
            return None
        return now + max(sec, 5)
    return None


class Runtime:
    def __init__(self, store: Store, registry: Registry,
                 interval: int = DEFAULT_INTERVAL, cwd: str | None = None):
        self.store = store
        self.registry = registry
        self.interval = interval
        self.cwd = cwd
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.ticks = 0
        self.executed = 0

    # ---------- 生命周期 ----------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="agentd-runtime", daemon=True)
        self._thread.start()
        self.store.log("runtime 已启动，tick 间隔 %ds" % self.interval)

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        self.store.log("runtime 已停止")

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick_once()
            except Exception as exc:  # noqa: BLE001 - 循环必须活下来
                try:
                    self.store.log(f"tick 异常: {type(exc).__name__}: {exc}", level="error")
                except Exception:  # noqa: BLE001
                    pass
            self._stop.wait(self.interval)

    # ---------- 执行 ----------
    def tick_once(self, now: Optional[int] = None) -> int:
        """执行一批到期任务，返回执行数量。"""
        self.ticks += 1
        now = int(time.time()) if now is None else int(now)
        due = self.store.due_tasks(now)
        for task in due:
            ok, result = actions.run_action(
                task.action_type, task.payload, cwd=self.cwd)
            nxt = next_epoch(task.schedule_type, task.schedule, now)
            if task.schedule_type == "once":
                nxt = None
            self.store.mark_run(task.id, ok, result, nxt)
            if task.schedule_type not in ("cron", "interval") and nxt is None:
                self.store.update_task(task.id, status="done")
            self.store.log(
                f"[任务 {task.id}] {task.title} → {'成功' if ok else '失败'}: {result[:200]}",
                task_id=task.id, level="info" if ok else "error")
            self.executed += 1
        return len(due)

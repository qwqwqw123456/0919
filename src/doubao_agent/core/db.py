"""SQLite 统一入口：一处管连接、锁与忙等超时。

并发口径：daemon / 定时任务 / CLI / 自主推进会在同一进程里开十几条连接读写同一个
agent.db。两个坑都实测过：

1) 每条 Store 各开一条连接并发写 → 立刻 `database is locked`（18 连接 × 100 事务 100% 失败，
   DELETE 模式下必死）。
2) WAL 的共享内存(-shm)在网络挂载上多连接共享时会随机报 malformed / disk I/O error，但
   单连接实测 300 次写 0 错、1.3 秒。

所以这里固定：同一路径共享一条底层连接 + 所有语句过同一把可重入锁（进程内只留一个连接）
+ DELETE 回滚日志 + FULL 同步。单连接下 DELETE 没有锁竞争，也不碰 -shm，最抗坏；
实测单连接 DELETE 300 次写 0 错。
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT = 30.0

_LOCK = threading.RLock()
_CONNS: dict[str, sqlite3.Connection] = {}


class GuardedConn:
    """共享底层连接的薄壳：语句与事务走同一把锁，close 只是放手。"""

    __slots__ = ("_raw", "_rf")

    def __init__(self, raw: sqlite3.Connection, row_factory: Any = None) -> None:
        object.__setattr__(self, "_raw", raw)
        object.__setattr__(self, "_rf", row_factory)

    def _apply(self) -> None:
        rf = object.__getattribute__(self, "_rf")
        raw = object.__getattribute__(self, "_raw")
        if rf is not None and raw.row_factory is not rf:
            raw.row_factory = rf

    def execute(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        raw = object.__getattribute__(self, "_raw")
        with _LOCK:
            self._apply()
            return raw.execute(*args, **kwargs)

    def executemany(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        raw = object.__getattribute__(self, "_raw")
        with _LOCK:
            self._apply()
            return raw.executemany(*args, **kwargs)

    def executescript(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        raw = object.__getattribute__(self, "_raw")
        with _LOCK:
            self._apply()
            return raw.executescript(*args, **kwargs)

    def cursor(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        raw = object.__getattribute__(self, "_raw")
        with _LOCK:
            self._apply()
            return raw.cursor(*args, **kwargs)

    def commit(self) -> None:
        raw = object.__getattribute__(self, "_raw")
        with _LOCK:
            raw.commit()

    def rollback(self) -> None:
        raw = object.__getattribute__(self, "_raw")
        with _LOCK:
            raw.rollback()

    def close(self) -> None:
        """共享连接不由单个使用方关闭，避免别的 Store 拿到已关闭连接。"""

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_raw"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_rf":
            object.__setattr__(self, "_rf", value)
            return
        with _LOCK:
            setattr(object.__getattribute__(self, "_raw"), name, value)


def connect(
    path: Path | str,
    *,
    check_same_thread: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    row_factory: Any = None,
) -> GuardedConn:
    key = str(Path(path).resolve())
    with _LOCK:
        raw = _CONNS.get(key)
        if raw is None:
            raw = sqlite3.connect(key, check_same_thread=False, timeout=timeout)
            try:
                raw.execute("PRAGMA journal_mode=DELETE")
                raw.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
                raw.execute("PRAGMA synchronous=FULL")
            except sqlite3.DatabaseError:
                # 内存库或只读介质不支持时保持默认，不阻断启动
                pass
            _CONNS[key] = raw
    return GuardedConn(raw, row_factory)

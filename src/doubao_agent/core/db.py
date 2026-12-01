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
import time
import threading
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT = 30.0


class DatabaseCorruptionError(sqlite3.DatabaseError):
    """打开时健康检查未通过：库文件损坏或畸形。

    坏连接不进缓存；调用方应停止写这个库，先留副本/从最近备份恢复，
    不要就地 REINDEX/VACUUM——轻量修复可能把损坏扩散到更多页。
    """


_LOCK = threading.RLock()
_CONNS: dict[str, sqlite3.Connection] = {}


def _quick_check(raw: sqlite3.Connection) -> None:
    """打开即体检（quick_check，O(N)，跳过 UNIQUE/索引一致性）。

    健康返回单行 'ok'；其余输出是损坏描述。解析层直接报 malformed /
    file is not a database 时同样按损坏处理，包成 DatabaseCorruptionError。
    """
    try:
        rows = raw.execute("PRAGMA quick_check").fetchall()
    except sqlite3.DatabaseError as exc:
        raise DatabaseCorruptionError(f"库文件不可读/畸形: {exc}") from exc
    first = str(rows[0][0]).strip().lower() if rows else "ok"
    if first != "ok":
        detail = "; ".join(str(r[0]) for r in rows[:5])
        raise DatabaseCorruptionError(f"quick_check 未通过: {detail}")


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

    def _retry(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """网络盘会瞬时抖 I/O error；瞬时性错误退避重试，不让一次抖动打死整个常驻循环。

        只重试明确可恢复的两类：disk I/O error / database is locked。
        """
        last: Exception | None = None
        for attempt in range(3):
            try:
                return fn(*args, **kwargs)
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if "disk i/o error" not in msg and "database is locked" not in msg:
                    raise
                last = exc
                time.sleep(0.05 * (attempt + 1))
        raise last if last else RuntimeError("retry exhausted")

    def execute(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        raw = object.__getattribute__(self, "_raw")
        with _LOCK:
            self._apply()
            return self._retry(raw.execute, *args, **kwargs)

    def executemany(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        raw = object.__getattribute__(self, "_raw")
        with _LOCK:
            self._apply()
            return self._retry(raw.executemany, *args, **kwargs)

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
    check_integrity: bool = True,
) -> GuardedConn:
    key = str(Path(path).resolve())
    is_memory = str(path).strip() == ":memory:"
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
            if check_integrity and not is_memory:
                try:
                    _quick_check(raw)
                except DatabaseCorruptionError:
                    raw.close()
                    raise
            _CONNS[key] = raw
    return GuardedConn(raw, row_factory)


def backup_database(conn: GuardedConn, target: Path | str) -> Path:
    """在线一致性备份：走 SQLite backup API 逐页快照，禁止 cp/rsync 热拷活跃库。

    backup API 在持有共享读锁的前提下把整库复制成独立文件；目标副本落盘后
    再跑一次 quick_check，损坏副本不冒充成功备份。
    """
    raw = object.__getattribute__(conn, "_raw")
    target = Path(target)
    src_name = raw.execute("PRAGMA database_list").fetchone()[2]
    target.parent.mkdir(parents=True, exist_ok=True)
    if src_name and str(Path(src_name).resolve()) == str(target.resolve()):
        raise ValueError("备份目标不能与源库同路径")
    tgt = sqlite3.connect(str(target))
    try:
        with _LOCK:
            raw.backup(tgt)
        rows = tgt.execute("PRAGMA quick_check").fetchall()
        if str(rows[0][0]).strip().lower() != "ok":
            raise DatabaseCorruptionError("备份副本未通过 quick_check")
    except BaseException:
        tgt.close()
        raise
    tgt.close()
    return target

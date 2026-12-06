"""最小 cron 解析与匹配：标准 5 段（分 时 日 月 周），支持 * / a / a-b / a-b/n / 列表。

只依赖标准库，用于本地调度器。
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable

MAX_SCAN_MINUTES = 366 * 24 * 60


def _parse_field(expr: str, lo: int, hi: int) -> tuple[set[int], bool]:
    expr = expr.strip()
    wild = expr in ("*", "?")
    values: set[int] = set()
    for part in expr.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"空字段片段: {expr!r}")
        step = 1
        if "/" in part:
            part, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError(f"步长非法: {expr!r}")
        if part in ("*", "?"):
            start, end = lo, hi
        elif "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a), int(b)
        else:
            start = end = int(part)
        if start > end:
            raise ValueError(f"区间反序: {part!r}")
        for v in range(start, end + 1, step):
            if not (lo <= v <= hi):
                raise ValueError(f"取值越界 {v}: {expr!r}")
            values.add(v)
    return values, wild


class Cron:
    """5 段 cron 表达式。"""

    def __init__(self, expr: str):
        fields = expr.split()
        if len(fields) != 5:
            raise ValueError(f"cron 需要 5 段，实际 {len(fields)} 段: {expr!r}")
        self.expr = expr
        self.minute, _ = _parse_field(fields[0], 0, 59)
        self.hour, _ = _parse_field(fields[1], 0, 23)
        self.dom, self.dom_wild = _parse_field(fields[2], 1, 31)
        self.month, self.month_wild = _parse_field(fields[3], 1, 12)
        dow_vals, dow_wild = _parse_field(fields[4], 0, 7)
        self.dow = {0 if v == 7 else v for v in dow_vals}
        self.dow_wild = dow_wild

    def match(self, dt: datetime) -> bool:
        if dt.minute not in self.minute or dt.hour not in self.hour:
            return False
        if dt.month not in self.month:
            return False
        cron_dow = (dt.weekday() + 1) % 7
        dom_ok = dt.day in self.dom
        dow_ok = cron_dow in self.dow
        if self.dom_wild or self.dow_wild:
            return dom_ok and dow_ok
        return dom_ok or dow_ok

    def next_run(self, from_dt: datetime, inclusive: bool = False) -> datetime | None:
        cur = from_dt.replace(second=0, microsecond=0)
        if inclusive:
            cur -= timedelta(minutes=1)
        for _ in range(MAX_SCAN_MINUTES):
            cur += timedelta(minutes=1)
            if self.match(cur):
                return cur
        return None


def next_runs(expr: str, from_dt: datetime, limit: int = 5) -> list[datetime]:
    cron = Cron(expr)
    out: list[datetime] = []
    cur = from_dt
    while len(out) < limit:
        nxt = cron.next_run(cur)
        if nxt is None:
            break
        out.append(nxt)
        cur = nxt
    return out


def describe(expr: str) -> str:
    parts: Iterable[str] = expr.split()
    return "分{0} 时{1} 日{2} 月{3} 周{4}".format(*parts)

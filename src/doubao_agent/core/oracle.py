"""任务结果的可判定验收（oracle）。

学习机制的瓶颈不在“存”，而在“什么是学对了”。没有裁判时，配方只知道
“我这么跑过一次且没崩”，把错答案也一起固化了。这里给能自证的任务类型
定义最小判据：结果里有没有真数字、有没有明确失败信号。

三态返回：
    pass    —— 形态符合，可以当经验用
    fail    —— 有明确失败信号（报错/超时/未验证），这条经验必须作废
    unknown —— 判不了（开放式结论），既不背书也不作废
"""

from __future__ import annotations

import re
from typing import Any

_FAIL_SIGNALS = (
    "traceback",
    "error:",
    "exception",
    "timeout after",
    "fatal:",
    "permission denied",
    "command not found",
    "no such file",
    "未验证",
    "执行前拦截",
)

_NUM = re.compile(r"\d+(?:\.\d+)?")
_SIZE = re.compile(r"\d+(?:\.\d+)?\s*(?:[KMGT]i?B|bytes|%)", re.IGNORECASE)
_INT_WORDS = re.compile(r"(\d+)\s*(?:条|个|次|行|sessions?|count)", re.IGNORECASE)

# 任务类型 → 结果里必须出现的形状
_SHAPES = {
    "disk": (_SIZE, "磁盘类结论必须带容量或百分比数字"),
    "port": (_NUM, "端口类结论必须带端口号"),
    "count": (_INT_WORDS, "计数类结论必须带“N 条/个”这样的数字"),
}


def classify(task: str) -> str:
    """粗分任务类型；分不出来就是 unknown，不硬套判据。"""
    text = task.lower()
    if any(k in text for k in ("磁盘", "空间", "占用", "disk", "du ", "df ")):
        return "disk"
    if any(k in text for k in ("端口", "监听", "port", "listen")):
        return "port"
    if any(k in text for k in ("多少条", "几条", "多少个", "数量", "会话数", "count how many")):
        return "count"
    return "unknown"


def verify(task: str, answer: str, strict: bool = True) -> str:
    """返回 pass / fail / unknown。只对“能判的”下结论。

    strict=False 用于重放：配方入库时已过形状验收，重放只查“明确失败信号”，
    不因输出措辞变化把一条好配方废掉（形态不符降为 unknown）。
    """
    text = (answer or "").strip()
    if not text:
        return "fail"
    lowered = text.lower()
    for signal in _FAIL_SIGNALS:
        if signal in lowered:
            return "fail"
    if not strict:
        return "unknown"
    kind = classify(task)
    shape = _SHAPES.get(kind)
    if shape is None:
        # 判不了的类型：只要给了非空结论，就当“没用错、但没背书”
        return "unknown"
    pattern, _ = shape
    if pattern.search(text):
        return "pass"
    return "fail"


def reason(task: str, verdict: str) -> str:
    """给审计用的一句话理由，别在日志里堆长文。"""
    kind = classify(task)
    if verdict == "fail":
        shape = _SHAPES.get(kind)
        return shape[1] if shape else "结果含明确失败信号或为空"
    if verdict == "pass":
        return f"{kind} 类结果形态符合"
    return "开放式结论，无法判定"


def verified_flag(verdict: str) -> int:
    """写库用：1 通过、0 作废、-1 未判定（历史默认按 1 处理，不误伤）。"""
    return {"pass": 1, "fail": 0}.get(verdict, -1)

"""毫秒级快路径：确定性指令不经模型，直接跑一条命令。

为什么要有它：模型链路每次冷启动要先读近 1 万 token（93% 是 50 个工具说明），
实测 10 秒；同一件事真要做的只是 ls / df / ps 这种毫秒级动作。

边界（故意做得很窄）：
- 只认少量确定的形态，认不出就返回 None，老老实实走模型；
- 命中多步、交付物、风险信号的句子一律不接；
- 命令模板固定，不把用户原文拼进 shell（防注入）；
- 仍然走 _execute，所以权限门、审计、删除兜底一个都不少。
"""

from __future__ import annotations

import re
from typing import Callable

# 命中即拒：交给模型处理，快路径不赌
_BLOCK_WORDS = (
    "然后", "接着", "并", "同时", "分别", "对比", "比较", "整理", "汇总", "分析",
    "报告", "表格", "文档", "脚本", "代码", "图片", "视频", "网页", "网站", "部署",
    "安装", "删除", "删掉", "清空", "移动", "重命名", "覆盖", "下载", "上传",
    "修改", "写入", "上传", "发送", "邮件", "支付", "下单",
)

# 路径只认 ASCII 形态：中文词（磁盘、内存）绝不能被当成路径拼进命令。
_ABS_PATH = r"(?P<path>(?:/|~/)[A-Za-z0-9._/\-]*)"
_REL_PATH = r"(?P<path>[A-Za-z0-9._\-]+(?:/[A-Za-z0-9._\-]+)*)"

# 每条：(正则, 命令构造函数)。顺序即优先级，具体命令必须排在通配的目录规则前面。
_RULES: list[tuple[re.Pattern[str], Callable[[re.Match[str]], str]]] = [
    # 显式直跑：! 开头，唯一透传形态，命令是用户自己写的
    (re.compile(r"^!\s*(?P<cmd>.{1,200})$"), lambda m: m.group("cmd")),
    # 磁盘
    (re.compile(r"^(?:查看|看看|查)?(?:一下)?\s*(?:磁盘|硬盘)(?:空间)?(?:占用|使用|够不够|剩多少|剩余)?(?:情况)?$"
                r"|^df$"), lambda m: "df -h"),
    # 内存
    (re.compile(r"^(?:查看|看看|查)?(?:一下)?\s*(?:内存|memory)(?:情况|占用|使用|够不够)?$"),
     lambda m: "free -h"),
    # 负载 / 运行时长
    (re.compile(r"^(?:查看|看看|查)?(?:一下)?\s*(?:负载|uptime|开机多久|运行多久)(?:情况)?$"),
     lambda m: "uptime"),
    # 进程
    (re.compile(r"^(?:查看|列出|看看|查)?(?:一下)?\s*(?:进程|ps)(?:列表|情况)?$"),
     lambda m: "ps aux --sort=-%mem | head -12"),
    # 端口
    (re.compile(r"^(?:查看|列出|看看|查)?(?:一下)?\s*(?:端口|port)(?:占用|监听|情况)?$"),
     lambda m: "ss -ltn 2>/dev/null | head -20"),
    # git 状态
    (re.compile(r"^git\s*状态$|^(?:看)?(?:一下)?\s*git\s*(?:状态|status)$"),
     lambda m: "git status -sb"),
    # 最大的文件（可带路径与条数）
    (re.compile(rf"^(?:查看|列出|看看|找出|显示)?(?:一下)?\s*(?:最大的|占空间最大的|最占空间的)?\s*(?:前\s*(?P<n>\d+)\s*个)?\s*"
                rf"(?:最大的)?\s*(?:文件|大文件)\s*(?:在)?\s*(?:{_ABS_PATH})?\s*(?:下|里)?(?:的)?\s*(?:前\s*(?P<n2>\d+)\s*个)?$"),
     # 目录里文件多到 1800+ 时全深度遍历要 9 秒；只扫两层 + 只挑 >1MB 的，100ms 内出结果
     lambda m: "find %s -maxdepth 2 -type f -size +1M -printf '%%s %%p\\n' 2>/dev/null "
               "| sort -rn | head -%s | numfmt --field=1 --to=iec"
               % (m.group("path") or ".", m.group("n") or m.group("n2") or 10)),
    # 日期 / 时间
    (re.compile(r"^(?:今天|现在)?(?:几号|几点|什么日期|什么时间|日期|时间)(?:了|是)?$"
                r"|^(?:查)?(?:一下)?\s*date$"),
     lambda m: "date '+%Y-%m-%d %H:%M:%S %Z'"),
    # 绝对/家目录路径的目录内容
    (re.compile(rf"^(?:查看|列出|列一下|看看|显示|查询|ls)?(?:一下)?\s*{_ABS_PATH}\s*(?:的)?\s*(?:目录|文件夹)?\s*(?:的)?\s*(?:内容|文件)?$"),
     lambda m: f"ls -la -- {m.group('path')}"),
    # 明确说"目录/文件夹"
    (re.compile(rf"^(?:查看|列出|列一下|看看|显示|查询|ls)?(?:一下)?\s*(?:当前)?(?:目录|文件夹)(?:内容|里有什么|下有什么|文件)?\s*(?:{_REL_PATH})?\s*$"),
     lambda m: f"ls -la -- {m.group('path') or '.'}"),
]

_MAX_TASK_CHARS = 60


def match(command_task: str) -> str | None:
    """任务 -> 可直接执行的 shell 命令；认不出返回 None。"""
    if not command_task:
        return None
    # 只去尾部标点：开头的 "!" 是显式直跑标记，不能被剥掉
    text = command_task.strip().rstrip("。，,！？!?").strip()
    if not text or len(text) > _MAX_TASK_CHARS:
        return None
    lowered = text.lower()
    if any(word in lowered for word in _BLOCK_WORDS):
        return None
    for pattern, build in _RULES:
        found = pattern.match(text)
        if found:
            try:
                return build(found)
            except (IndexError, re.error):
                return None
    return None

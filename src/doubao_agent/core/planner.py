from __future__ import annotations

import asyncio

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..providers import ModelProvider
from ..skills import SkillManager
from ..types import ToolSpec
from .usage import UsageMeter

PLANNER_PROMPT = """你是任务规划器。你只做一次规划，不执行，也不与用户对话。

根据任务和可用工具，输出**严格 JSON**（不要 Markdown 代码块，不要任何解释文字）：
- 能用一段非交互脚本完成的多步操作：
  {"mode":"script","language":"python","code":"..."}
- 必须调用外部工具（MCP / API / 浏览器 / 原生能力）：
  {"mode":"tools","steps":[{"tool":"工具名","arguments":{...}}]}
- 无需任何操作，只需回答：
  {"mode":"answer","answer":"..."}

规则：
1. 优先 script 模式：把多步操作合并进一段脚本，一次执行完成。
2. 最多 8 步；参数不确定就不要编造，改用 answer 说明缺什么。
3. 脚本必须非交互，关键结果用 print 输出。
4. 工具名必须来自下面的清单，不得臆造。
5. 步骤有先后依赖时可加 "id" 与 "depends_on":["上游id"]；无依赖不要加，执行时会自动顺序跑。
6. 脚本必须在 60 秒内跑完：禁止 `du -a /`、`du -ah /home`、`find /` 之类无界遍历；目录/占用统计只在指定路径做有界统计（`du -x --max-depth=1 <路径>`、`os.scandir` 单层、`st_size` 抽样）。无界扫描会直接超时，整单判失败——这是实测过的。
7. 输出要短：只 print 结论（前 20 行内），不要把原始清单全量打印。
8. 参考记忆里若记着同类任务失败过（超时/报错），不代表这次不能做：换成更小的有界方案重做（限路径、限深度、限条数），不许直接以"历史上失败过"为由拒绝交付。

可用工具：
{catalog}"""

@dataclass
class Plan:
    mode: str
    language: str = "python"
    code: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""


def parse_plan(text: str) -> Plan | None:
    """容错解析模型输出；任何不合规都返回 None，由调用方决定是否回退。"""
    if not text:
        return None
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    mode = str(data.get("mode", "")).strip().lower()
    if mode == "answer":
        return Plan(mode="answer", answer=str(data.get("answer", "")))

    if mode == "script":
        code = data.get("code")
        if not isinstance(code, str) or not code.strip():
            return None
        language = str(data.get("language", "python")).strip().lower()
        language = "shell" if language in ("shell", "bash", "sh") else "python"
        return Plan(mode="script", language=language, code=code)

    if mode == "tools":
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            return None
        steps: list[dict[str, Any]] = []
        for item in raw_steps[:8]:
            if not isinstance(item, dict):
                return None
            tool = item.get("tool")
            if not isinstance(tool, str) or not tool.strip():
                return None
            arguments = item.get("arguments") or {}
            if not isinstance(arguments, dict):
                return None
            step: dict[str, Any] = {"tool": tool.strip(), "arguments": arguments}
            depends = item.get("depends_on")
            if isinstance(depends, list) and depends:
                step["depends_on"] = [str(d) for d in depends]
            if item.get("id"):
                step["id"] = str(item["id"])
            steps.append(step)
        return Plan(mode="tools", steps=steps)

    return None



# 一次规划就到位：执行前先验计划，不许拿"跑一遍再说"当校验手段。
_DANGEROUS = (
    "rm -rf /*", "mkfs", "dd if=", "> /dev/sd", "shutdown", "reboot",
    ":(){:|:&};:",
)
# 根目录删除必须精确：`rm -rf /tmp/x` 是删子目录，`rm -rf /` 才是清盘。
# 子串匹配会把前者误判成后者，导致合法的删除请求一律被拒。
_DANGEROUS_RE = re.compile(
    r"\brm\s+(-[-\w]+\s+)*/['\"]?($|[\s;&|)\"'`]|--)"
)
# 硬拦只针对“根目录全盘”：有界（find /home -name x、du -x /home）交给提示词约束，
# 一律拦会把常规查文件也堵死，反而逼模型绕路写脚本。
_UNBOUNDED = (
    "du -a /", "du -ah /", "find / ", "os.walk('/')", 'os.walk("/")',
)
# argv 列表写法（subprocess.run(["du","-a","/"])）绕得过上面的子串匹配，这里按形状再兜一层
_UNBOUNDED_RE = re.compile(
    r"(du\W{0,8}-[ah]+\W{0,6}/['\"\s]|find\W{0,6}/['\"]?(?=$|\s)|os\.walk\(\s*['\"]/['\"])"
)


def validate_plan(plan: Plan | None, tools: list[ToolSpec]) -> str | None:
    """执行前校验计划；不合规返回原因（给规划器一次重写机会），合规返回 None。"""
    if plan is None:
        return "输出不是合法 JSON 计划：请严格按 mode/script/tools 这三种结构之一输出，不要解释文字。"
    if plan.mode == "answer":
        return None if plan.answer.strip() else "answer 模式必须给 answer 内容。"
    if plan.mode == "script":
        code = plan.code
        if plan.language == "python":
            try:
                compile(code, "<plan>", "exec")
            except SyntaxError as exc:
                return f"脚本语法错误（第 {exc.lineno} 行）：{exc.msg}；请输出能直接运行的完整脚本。"
        lowered = code.lower()
        if _DANGEROUS_RE.search(code):
            return "脚本包含危险操作 `rm -rf /`（清空根目录），禁止执行；请改成只读或可逆步骤。"
        for token in _DANGEROUS:
            if token in lowered:
                return f"脚本包含危险操作 `{token}`，禁止执行；请改成只读或可逆步骤。"
        for token in _UNBOUNDED:
            if token in code:
                return (
                    f"脚本含无界扫描 `{token}`，实测会超时；"
                    "请限定路径与深度（如 du -x --max-depth=1 <路径>、os.scandir 单层）。"
                )
        if _UNBOUNDED_RE.search(code):
            return (
                "脚本含无界扫描（du -a / 或 find / 一类），实测会超时；"
                "请限定路径与深度（如 du -x --max-depth=1 <路径>、os.scandir 单层）。"
            )
        if not code.strip():
            return "脚本为空。"
        return None

    # tools 模式
    known = {spec.name: spec for spec in tools}
    known.update({"script.run_python": None, "script.run_shell": None})
    for index, step in enumerate(plan.steps, 1):
        tool = step.get("tool", "")
        spec = known.get(tool)
        if tool not in known or (spec is None and tool not in ("script.run_python", "script.run_shell")):
            return f"第 {index} 步工具 `{tool}` 不在可用清单里；只能用清单中的工具名。"
        if spec is None:
            continue
        required = (spec.input_schema or {}).get("required") or []
        missing = [key for key in required if key not in (step.get("arguments") or {})]
        if missing:
            return f"第 {index} 步 `{tool}` 缺少必填参数：{'、'.join(missing)}。"
    return None


class Planner:
    """入口单次规划：一个任务只调用一次模型，之后执行阶段零推理。"""

    def __init__(
        self,
        provider: ModelProvider,
        skills: SkillManager | None = None,
        usage: UsageMeter | None = None,
        timeout: float = 0.0,
    ) -> None:
        self.provider = provider
        self.skills = skills
        self.usage = usage or UsageMeter()
        # 规划调用也必须有自己的硬上限：主循环有 model_step_timeout，规划没有的时候
        # 端点一挂就是整个 run 抛 ReadTimeout 变 failed，连一条消息都没落（实测 42s 崩）。
        self.timeout = float(timeout or 0)

    @staticmethod
    def _catalog(tools: list[ToolSpec]) -> str:
        return "\n".join(
            f"- {spec.name}（{spec.risk.value}）：{spec.description}"
            for spec in tools
            if not spec.name.startswith("script.")
        )

    async def plan(
        self, task: str, tools: list[ToolSpec], memory_context: str = ""
    ) -> Plan | None:
        catalog = self._catalog(tools)
        system = PLANNER_PROMPT.replace("{catalog}", catalog or "（无可用工具）")
        if self.skills is not None:
            knowledge = self.skills.catalog()
            if knowledge:
                system += "\n\n知识型技能（先读说明，再按说明产出计划）：\n" + knowledge
            matched = self.skills.knowledge_context(task)
            if matched:
                system += "\n\n命中的技能说明：\n" + matched
        if memory_context:
            system += f"\n\n参考记忆：\n{memory_context}"

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": task},
        ]
        plan: Plan | None = None
        # 最多两轮：第一轮出计划，校验不过就把原因原样回灌，让它只改那一处。
        # 校验放在执行之前，是因为执行的试错成本远高于再问模型一次。
        for attempt in range(2):
            try:
                if self.timeout:
                    reply = await asyncio.wait_for(
                        self.provider.complete(messages, []), self.timeout
                    )
                else:
                    reply = await self.provider.complete(messages, [])
            except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
                # 规划失败不拖垮整次运行：返回 None 由调用方回落单循环
                if isinstance(exc, asyncio.TimeoutError):
                    self.last_error = f"规划超时（{self.timeout:.0f}s）"
                else:
                    self.last_error = f"{type(exc).__name__}: {exc}"
                return None
            self.usage.record(reply.get("usage"))
            raw = str(reply.get("content") or "")
            plan = parse_plan(raw)
            problem = validate_plan(plan, tools)
            if problem is None:
                return plan
            if attempt == 0:
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"计划没通过执行前校验：{problem}\n"
                            "只修正这一点，重新输出完整合法 JSON；不要解释、不要换任务。"
                        ),
                    }
                )
        return None

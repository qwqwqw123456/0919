"""自主推进：把「目标 → 下一步 → 跑 → 判定 → 回写」跑成闭环。

判定口径只有一条：不信模型自称。完成的前提是汇报里点名的产物真实落盘，
缺一个就判 no_progress，并把这个缺口写回目标，供下一轮换打法。
"""

from __future__ import annotations

import asyncio
import json
import os

from pathlib import Path
from typing import Any

from .artifacts import verify_claims
from .autonomy import GoalStore
from .usage import UsageMeter


def judge(result: dict[str, Any], runtime: Any) -> dict[str, Any]:
    """把一次 run 的结果折算成目标判定 + 证据。"""
    ok = str(result.get("status") or "") == "completed"
    summary = str(result.get("answer") or "")[:500]
    claims: dict[str, Any] = {"checked": 0, "missing": []}
    if ok:
        # 校验根必须覆盖产物的真实落点：曾漏掉 /workspace 与 runs_dir，
        # 导致产物明明在盘上却被判「缺文件」，把完成动作误判成 no_progress。
        roots = [Path.cwd(), Path("/tmp"), Path("/workspace"), Path(runtime.config.workspace)]
        runs_dir = getattr(runtime.config, "runs_dir", None)
        if runs_dir:
            roots.append(Path(runs_dir))
        claims = verify_claims(str(result.get("answer") or ""), roots)
        if claims.get("missing"):
            ok = False
    # 交叉核验：不信自称，也不信「界面没报错」。工具层真出过失败（ok=false）就不算推进。
    # 依据：行业实证里最隐蔽的假成功是「日志/终端里出现过成功字样，但退出码/落盘都没成功」。
    if ok:
        bad = _tool_failures(result.get("session_id"), runtime)
        if bad:
            ok = False
            claims["tool_failures"] = bad
            summary = f"工具层失败 {bad} 次，不能算推进｜" + str(result.get("answer") or "")[:400]
    verdict = "advanced" if ok else "no_progress"
    if claims.get("missing"):
        missing = ", ".join(claims["missing"][:4])
        summary = f"产物核验不通过（缺 {len(claims['missing'])} 个：{missing}）｜" + summary
    return {"ok": ok, "verdict": verdict, "summary": summary, "claims": claims}


def _tool_failures(session_id: Any, runtime: Any) -> int:
    """数该会话里失败的工具调用；取不到审计就返回 0，不阻断主流程。"""
    if not session_id:
        return 0
    import json

    runs_dir = getattr(runtime.config, "runs_dir", None)
    if not runs_dir:
        return 0
    path = Path(runs_dir) / str(session_id) / "audit.jsonl"
    if not path.exists():
        return 0
    bad = 0
    try:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:  # noqa: BLE001 - 坏行跳过，不因一行脏数据放弃核验
                continue
            if e.get("event") == "tool_call" and (e.get("ok") is False or e.get("error")):
                bad += 1
    except Exception:  # noqa: BLE001
        return 0
    return bad


def _read_audit(path: Path) -> list[dict[str, Any]]:
    ev: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev.append(json.loads(line))
                except Exception:  # noqa: BLE001 - 坏行跳过，不影响判活
                    continue
    except Exception:  # noqa: BLE001
        return []
    return ev


def _resume_hint(task_text: str, runs_dir: Path, scan: int = 400) -> dict[str, Any]:
    """找同一任务上一次没跑完的会话，返回断点摘要。

    自主推进最容易犯的错是「重开」：失败一次就新建会话从零再来，长任务永远做不完。
    这里把上次停在哪、卡在什么错上取出来，交给下一轮带进去续。
    """
    try:
        dirs = [(p.stat().st_mtime, p) for p in Path(runs_dir).iterdir() if p.is_dir()]
    except Exception:  # noqa: BLE001
        return {}
    dirs.sort(key=lambda x: x[0], reverse=True)
    for _, d in dirs[:scan]:
        ev = _read_audit(d / "audit.jsonl")
        # 只有 start 一条说明压根没开跑，没有可续的信息，灌进去只是噪音
        if len(ev) <= 1 or ev[0].get("task") != task_text:
            continue
        if any(e.get("event") in ("finish", "error", "abort") for e in ev):
            continue
        last = ev[-1]
        tools = [e.get("tool") or e.get("name") for e in ev if e.get("event") == "tool_call"]
        return {
            "session": d.name,
            "steps": len(ev),
            "last_event": last.get("event"),
            "last_tool": last.get("tool") or last.get("name") or "",
            "last_error": str(last.get("error") or "")[:200],
            "tools": [t for t in tools if t][-3:],
        }
    return {}


def _hint_text(hint: dict[str, Any], orig: str) -> str:
    if not hint:
        return orig
    if hint["last_event"] == "permission":
        where = f"等待 {hint['last_tool'] or '未知工具'} 的授权"
        tail = "；这是卡在授权而非执行出错，本轮优先选不需要新增授权的做法。"
    else:
        where = hint["last_tool"] or hint["last_event"] or "未知步骤"
        tail = f"；报错：{hint['last_error']}。" if hint["last_error"] else "。"
    return (
        f"[续跑提示] 同一任务上次在会话 {hint['session']} 跑到第 {hint['steps']} 步，"
        f"停在 {where}{tail}已完成的部分不要重做，从断点继续。\n\n{orig}"
    )


async def step_once(runtime: Any, hook: Any = None) -> dict[str, Any]:
    """推进目标一步；没有可推进目标时返回 skip，不产生模型调用。"""
    store = GoalStore(runtime.config.db_path, dedupe_seconds=getattr(runtime.config, "autopilot_dedupe_seconds", 0))
    plan = store.plan()
    if plan is None:
        return {"skip": "no_goal"}

    goal, task = plan["goal"], plan["task"]
    cfg = runtime.config
    meter = UsageMeter(
        max_calls=getattr(cfg, "autonomy_max_calls", 0) or 0,
        max_tokens=getattr(cfg, "autonomy_max_tokens", 0) or 0,
    )
    if hook is not None:
        hook({"type": "autopilot_start", "goal": goal["id"], "step": task.get("step_id")})

    # 同一任务反复重开等于永远从零开始：带上上次断点再跑
    hint: dict[str, Any] = {}
    runs_dir = getattr(cfg, "runs_dir", None)
    if runs_dir and getattr(cfg, "autopilot_resume_hint", True):
        hint = _resume_hint(task["task"], runs_dir)
    run_task = _hint_text(hint, task["task"])

    # 单步硬超时：无人值守最怕"一步挂到天荒地老"，到点就判没进展并放手
    step_timeout = float(getattr(cfg, "autopilot_step_timeout", 900.0) or 900.0)
    try:
        result = await asyncio.wait_for(
            runtime.start_run(run_task, foreground=False, usage=meter),
            timeout=step_timeout,
        )
    except asyncio.TimeoutError:
        reason = f"单步超时 {int(step_timeout)}s，已放弃本轮"
        stopped = store.record(
            goal["id"],
            "no_progress",
            summary=reason,
            session_id="",
            step_id=task.get("step_id"),
        )
        return {
            "goal": goal["id"],
            "goal_status": stopped["status"],
            "progress": stopped["progress"],
            "verdict": "no_progress",
            "session_id": "",
            "error": reason,
        }
    except Exception as exc:  # noqa: BLE001 - 跑挂了也要留账，不能白烧
        reason = f"本轮异常中止：{type(exc).__name__}: {str(exc)[:200]}"
        stopped = store.record(
            goal["id"],
            "no_progress",
            summary=reason,
            session_id="",
            step_id=task.get("step_id"),
        )
        return {
            "goal": goal["id"],
            "goal_status": stopped["status"],
            "progress": stopped["progress"],
            "verdict": "no_progress",
            "session_id": "",
            "error": reason,
        }

    verdict = judge(result, runtime)
    updated = store.record(
        goal["id"],
        verdict["verdict"],
        summary=verdict["summary"],
        session_id=str(result.get("session_id") or ""),
        step_id=task.get("step_id"),
    )
    snap = meter.snapshot()
    out = {
        "goal": goal["id"],
        "goal_status": updated["status"],
        "progress": updated["progress"],
        "verdict": verdict["verdict"],
        "session_id": result.get("session_id"),
        "tokens": snap.get("total_tokens", 0),
        "claims_missing": verdict["claims"].get("missing", []),
        "resumed_from": hint.get("session", ""),
    }
    if hook is not None:
        hook({"type": "autopilot_end", **{k: out[k] for k in ("goal", "verdict", "progress")}})
    return out

"""自主推进：把「目标 → 下一步 → 跑 → 判定 → 回写」跑成闭环。

判定口径只有一条：不信模型自称。完成的前提是汇报里点名的产物真实落盘，
缺一个就判 no_progress，并把这个缺口写回目标，供下一轮换打法。
"""

from __future__ import annotations

import asyncio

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


async def step_once(runtime: Any, hook: Any = None) -> dict[str, Any]:
    """推进目标一步；没有可推进目标时返回 skip，不产生模型调用。"""
    store = GoalStore(runtime.config.db_path)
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

    # 单步硬超时：无人值守最怕"一步挂到天荒地老"，到点就判没进展并放手
    step_timeout = float(getattr(cfg, "autopilot_step_timeout", 900.0) or 900.0)
    try:
        result = await asyncio.wait_for(
            runtime.start_run(task["task"], foreground=False, usage=meter),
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
    }
    if hook is not None:
        hook({"type": "autopilot_end", **{k: out[k] for k in ("goal", "verdict", "progress")}})
    return out

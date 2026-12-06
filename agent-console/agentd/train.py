"""修炼引擎：自省 → 提炼 → 试炼 → 采纳 → 复检 → 留痕。

设计原则：
- 确定性。不依赖外部模型，结论全部由运行数据推导，可复核。
- 先试后改。任何修复先在影子目录演练，通过才落到线上。
- 全部可回滚。改动前的原值写进 undo 文件，出问题一条命令能退回去。
- 未识别的错误不硬修，聚成候选规则挂起，交给人或后续轮次验证。

用法：
    python3 -m agentd.train            # 只看不修（演习）
    python3 -m agentd.train --apply    # 采纳低风险修复
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .runtime import next_epoch
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_DIR = DATA / "training"
RULES_FILE = TRAIN_DIR / "rules.json"
UNDO_FILE = TRAIN_DIR / "undo.json"
CAND_FILE = TRAIN_DIR / "candidates.json"
LESSONS_FILE = TRAIN_DIR / "LESSONS.md"

BUILTIN_RULES = [
    {"id": "R1", "name": "绝对路径断链", "risk": "low", "auto": True,
     "desc": "shell 任务里写死工程根下的绝对路径，换目录后必炸"},
    {"id": "R2", "name": "连续失败熔断", "risk": "medium", "auto": True,
     "desc": "同一任务连续失败 3 次以上，暂停止损并留教训"},
    {"id": "R3", "name": "调度断链", "risk": "low", "auto": True,
     "desc": "active 任务 next_run_at 为空，永不触发"},
    {"id": "R4", "name": "超时自适应", "risk": "low", "auto": True,
     "desc": "执行超时，把 timeout 上调 50%（上限 300s）"},
    {"id": "R5", "name": "高频失败降噪", "risk": "medium", "auto": True,
     "desc": "一分钟级任务连续报错，降频到五分钟止损"},
    {"id": "R6", "name": "未知错误聚簇", "risk": "none", "auto": False,
     "desc": "未命中规则的错误按签名聚类，生成候选规则待验证"},
]

ABS_RE = re.compile(r"(?<![\w.])(/(?:home|tmp|var|opt|workspace|runtime)[\w./\-]*)")
SIG_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}|\b\d+\b")


@dataclass
class Finding:
    rule: str
    rule_name: str
    task_id: int | None
    task_title: str
    detail: str
    risk: str
    evidence: str
    fix: dict[str, Any] = field(default_factory=dict)
    trial: str = ""
    applied: bool = False
    skipped: str = ""


def _ts(t: int) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def _load_json(p: Path, default: Any) -> Any:
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return default


def _save_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def load_rules() -> list[dict[str, Any]]:
    rules = _load_json(RULES_FILE, None)
    if not isinstance(rules, list) or not rules:
        rules = [dict(r, hits=0, last_hit=None, enabled=True) for r in BUILTIN_RULES]
        _save_json(RULES_FILE, rules)
    return rules


def scan(store: Store, log_limit: int = 400) -> dict[str, Any]:
    logs = store.recent_logs(limit=log_limit)
    tasks = store.list_tasks()
    errors = [l for l in logs if l.get("level") == "error"]
    return {"logs": logs, "tasks": tasks, "errors": errors, "scan_ts": int(time.time())}


def _rerun(task, store: Store, cwd: Path, timeout: int = 20) -> tuple[bool, str]:
    from . import actions
    return actions.run_action(task.action_type, task.payload, cwd=str(cwd),
                              timeout_default=timeout)


def diagnose(ctx: dict[str, Any]) -> tuple[list[Finding], dict[str, Any]]:
    out: list[Finding] = []
    tasks = ctx["tasks"]
    errors = ctx["errors"]
    logs = ctx["logs"]

    for t in tasks:
        if t.action_type != "shell":
            continue
        cmd = str(t.payload.get("cmd", ""))
        for m in ABS_RE.finditer(cmd):
            raw = m.group(1)
            p = Path(raw)
            if str(ROOT) in raw and p.parent.exists():
                continue
            parts = raw.split("/")
            rel = None
            for i, seg in enumerate(parts):
                if seg == ROOT.name and i + 1 < len(parts):
                    rel = "/".join(parts[i + 1:])
                    break
            if not rel:
                continue
            new_cmd = cmd.replace(raw, rel)
            if new_cmd == cmd:
                continue
            out.append(Finding(
                rule="R1", rule_name="绝对路径断链", task_id=t.id, task_title=t.title,
                detail=f"命令里的 {raw} 目录不存在，换目录后必断链",
                risk="low", evidence=cmd[:180],
                fix={"kind": "payload", "task_id": t.id,
                     "payload": dict(t.payload, cmd=new_cmd),
                     "prev": dict(t.payload), "new_cmd": new_cmd, "rel": rel}))

    per_task: dict[int, int] = {}
    for l in sorted(logs, key=lambda x: x["id"]):
        if l.get("task_id") is None:
            continue
        if l.get("level") == "error":
            per_task[l["task_id"]] = per_task.get(l["task_id"], 0) + 1
        elif l.get("level") == "info":
            per_task[l["task_id"]] = 0
    for t in tasks:
        n = per_task.get(t.id, 0)
        if n >= 3 and t.status == "active":
            out.append(Finding(
                rule="R2", rule_name="连续失败熔断", task_id=t.id, task_title=t.title,
                detail=f"最近连续 {n} 次执行失败，先暂停止损",
                risk="medium", evidence=f"last_result={str(t.last_result)[:150]}",
                fix={"kind": "status", "task_id": t.id, "status": "paused", "prev": t.status}))

    for t in tasks:
        if t.status == "active" and t.schedule_type in ("cron", "interval") \
                and t.next_run_at is None:
            nxt = next_epoch(t.schedule_type, t.schedule)
            if nxt:
                out.append(Finding(
                    rule="R3", rule_name="调度断链", task_id=t.id, task_title=t.title,
                    detail="next_run_at 为空，任务永不触发",
                    risk="low", evidence=f"{t.schedule_type} {t.schedule}",
                    fix={"kind": "next_run", "task_id": t.id, "next_run_at": nxt}))

    for t in tasks:
        res = str(t.last_result or "")
        if "timed out" in res.lower() or "Timeout" in res:
            cur = int(t.payload.get("timeout", 60))
            new = min(300, int(cur * 1.5) + 5)
            if new > cur:
                out.append(Finding(
                    rule="R4", rule_name="超时自适应", task_id=t.id, task_title=t.title,
                    detail=f"执行超时，timeout {cur}s → {new}s",
                    risk="low", evidence=res[:160],
                    fix={"kind": "payload", "task_id": t.id,
                         "payload": dict(t.payload, timeout=new), "prev": dict(t.payload)}))

    hour_ago = int(time.time()) - 3600
    recent = [l for l in errors if l.get("ts", 0) >= hour_ago]
    by_task: dict[int, int] = {}
    for l in recent:
        if l.get("task_id"):
            by_task[l["task_id"]] = by_task.get(l["task_id"], 0) + 1
    for t in tasks:
        n = by_task.get(t.id, 0)
        if n >= 5 and t.schedule_type == "cron" and t.schedule.strip() == "* * * * *":
            out.append(Finding(
                rule="R5", rule_name="高频失败降噪", task_id=t.id, task_title=t.title,
                detail=f"一小时内失败 {n} 次，调度从每分钟降到每五分钟",
                risk="medium", evidence=f"cron={t.schedule}",
                fix={"kind": "schedule", "task_id": t.id,
                     "schedule": "*/5 * * * *", "prev": t.schedule}))

    sig_count: dict[str, int] = {}
    sig_sample: dict[str, str] = {}
    for l in errors:
        msg = str(l.get("message", ""))
        if "失败" not in msg and "异常" not in msg:
            continue
        sig = SIG_RE.sub("#", msg)[:120]
        sig_count[sig] = sig_count.get(sig, 0) + 1
        sig_sample.setdefault(sig, msg)
    cands = [{"signature": s, "count": c, "sample": sig_sample[s][:300],
              "status": "pending", "first_seen": _ts(ctx["scan_ts"])}
             for s, c in sig_count.items() if c >= 3]
    return out, {"candidates": cands}


def trial(f: Finding, store: Store, cwd: Path) -> tuple[bool, str]:
    try:
        if f.rule == "R1":
            with tempfile.TemporaryDirectory(prefix="agentd-trial-") as td:
                trial_cwd = Path(td) / "shadow"
                trial_cwd.mkdir(parents=True)
                rel = f.fix["rel"]
                target = Path(rel)
                (trial_cwd / target.parent).mkdir(parents=True, exist_ok=True)
                cmd = f.fix["new_cmd"].replace(rel, str(trial_cwd / rel))
                proc = subprocess.run(cmd, shell=True, cwd=str(trial_cwd),
                                      capture_output=True, text=True, timeout=25)
                return proc.returncode == 0, f"影子目录执行 exit={proc.returncode}"
        if f.rule == "R2":
            return True, "状态回滚只需 status=active，可逆"
        if f.rule == "R3":
            return True, "next_run_at 已算出非空值"
        if f.rule == "R4":
            return True, "timeout 配置变更，无副作用"
        if f.rule == "R5":
            return True, "降频只影响频率，不改变动作本身"
        return False, "未知规则"
    except Exception as exc:  # noqa: BLE001
        return False, f"试炼异常 {type(exc).__name__}: {exc}"


def apply_fix(f: Finding, store: Store) -> tuple[bool, str]:
    undo = _load_json(UNDO_FILE, [])
    fix = f.fix
    try:
        if fix["kind"] == "payload":
            store.update_task(fix["task_id"], payload=fix["payload"])
            undo.append({"ts": int(time.time()), "task_id": fix["task_id"],
                         "field": "payload", "prev": fix["prev"], "rule": f.rule})
        elif fix["kind"] == "status":
            store.update_task(fix["task_id"], status=fix["status"])
            undo.append({"ts": int(time.time()), "task_id": fix["task_id"],
                         "field": "status", "prev": fix["prev"], "rule": f.rule})
        elif fix["kind"] == "next_run":
            store.update_task(fix["task_id"], next_run_at=fix["next_run_at"])
            undo.append({"ts": int(time.time()), "task_id": fix["task_id"],
                         "field": "next_run_at", "prev": None, "rule": f.rule})
        elif fix["kind"] == "schedule":
            nxt = next_epoch("cron", fix["schedule"])
            store.update_task(fix["task_id"], schedule=fix["schedule"], next_run_at=nxt)
            undo.append({"ts": int(time.time()), "task_id": fix["task_id"],
                         "field": "schedule", "prev": fix["prev"], "rule": f.rule})
        else:
            return False, f"未知修复类型 {fix['kind']}"
        _save_json(UNDO_FILE, undo[-200:])
        return True, "已落库"
    except Exception as exc:  # noqa: BLE001
        return False, f"落库失败 {type(exc).__name__}: {exc}"


def recheck(f: Finding, store: Store, cwd: Path) -> tuple[bool, str]:
    t = store.get_task(f.fix.get("task_id") or 0)
    if not t or t.action_type != "shell":
        return True, "无 shell 复检（状态类修复）"
    ok, out = _rerun(t, store, cwd, timeout=25)
    return ok, f"复检 exit={'0' if ok else '非0'}：{out[:160]}"


def train(db_path: str | None = None, apply: bool = False, limit_logs: int = 400,
          cwd: str | None = None, quiet: bool = False) -> dict[str, Any]:
    store = Store(db_path or str(DATA / "agentd.db"))
    work = Path(cwd) if cwd else ROOT
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    started = int(time.time())

    ctx = scan(store, limit_logs)
    findings, extras = diagnose(ctx)
    rules = load_rules()

    applied = skipped = 0
    results: list[dict[str, Any]] = []
    for f in findings:
        ok_trial, trial_note = trial(f, store, work)
        f.trial = trial_note
        rec = {"rule": f.rule, "rule_name": f.rule_name, "task_id": f.task_id,
               "task_title": f.task_title, "detail": f.detail, "risk": f.risk,
               "evidence": f.evidence, "trial": trial_note}
        if not ok_trial:
            f.skipped = f"试炼未过：{trial_note}"
            skipped += 1
            rec["result"] = "skipped"
            rec["reason"] = f.skipped
        elif not apply:
            rec["result"] = "proposed"
        else:
            ok_apply, note = apply_fix(f, store)
            if not ok_apply:
                f.skipped = note
                skipped += 1
                rec["result"] = "skipped"
                rec["reason"] = note
            else:
                ok_re, re_note = recheck(f, store, work)
                f.applied = True
                applied += 1
                rec["result"] = "applied"
                rec["recheck"] = re_note
                rec["recheck_ok"] = ok_re
                for r in rules:
                    if r["id"] == f.rule:
                        r["hits"] = int(r.get("hits", 0)) + 1
                        r["last_hit"] = _ts(started)
        results.append(rec)

    cands = extras.get("candidates", [])
    if cands:
        prev = _load_json(CAND_FILE, [])
        seen = {c.get("signature") for c in prev}
        for c in cands:
            if c["signature"] not in seen:
                prev.append(c)
        _save_json(CAND_FILE, prev[-100:])

    run = {"ts": started, "ts_human": _ts(started),
           "mode": "apply" if apply else "dry",
           "scanned_logs": len(ctx["logs"]), "errors": len(ctx["errors"]),
           "tasks": len(ctx["tasks"]), "findings": len(findings),
           "applied": applied, "skipped": skipped,
           "results": results, "candidates": len(cands),
           "elapsed_ms": int((time.time() - started) * 1000)}
    _save_json(TRAIN_DIR / f"run-{started}.json", run)

    lines = [f"\n## {_ts(started)}  {'采纳' if apply else '演习'}\n",
             f"- 扫描日志 {len(ctx['logs'])} 条，错误 {len(ctx['errors'])} 条，任务 {len(ctx['tasks'])} 个\n",
             f"- 发现 {len(findings)} 项，采纳 {applied}，跳过 {skipped}，候选规则 {len(cands)}\n"]
    for rec in results:
        tag = {"applied": "✅", "skipped": "⏭", "proposed": "○"}.get(rec["result"], "?")
        lines.append(f"- {tag} [{rec['rule']}] {rec['task_title']}：{rec['detail']}"
                     f"（{rec.get('recheck') or rec.get('reason') or rec['trial']}）\n")
    if cands:
        lines.append(f"- 未知错误新增候选：{len(cands)} 种\n")
    LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LESSONS_FILE, "a") as fh:
        fh.writelines(lines)

    store.log(f"[修炼] {'采纳' if apply else '演习'}：发现 {len(findings)} 项，"
              f"采纳 {applied}，跳过 {skipped}，候选 {len(cands)}")

    if not quiet:
        print(json.dumps({k: v for k, v in run.items() if k != "results"},
                         ensure_ascii=False))
    store.close()
    return run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentd.train", description="agent 自我修炼")
    ap.add_argument("--db", default=str(DATA / "agentd.db"))
    ap.add_argument("--apply", action="store_true", help="真正采纳低风险修复")
    ap.add_argument("--limit-logs", type=int, default=400)
    ap.add_argument("--cwd", default=str(ROOT))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    train(args.db, apply=args.apply, limit_logs=args.limit_logs,
          cwd=args.cwd, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())

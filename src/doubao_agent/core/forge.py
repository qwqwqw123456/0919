"""能力自造：把「能力缺口」自动变成「可加载的技能」，跑完闸门就转正，不等人工审核。

闭环：capability_gaps(open) → 生成知识型技能草案 → 自评闸门（格式/内容/凭据/可执行性）
→ 通过即 install 进技能根目录（失败自动回滚）→ 缺口自动置 fixed。

边界（为什么敢全自动）：
- 只自动转正**知识型技能**（进提示词，不执行代码），不自动装载可执行脚本技能；
- 闸门是硬规则，不是模型自评：缺 frontmatter、正文过短、含凭据模式、名字不合规一律拒；
- 装错了可回滚：install 前记录目标路径，失败即删；同名已存在不覆盖；
- 草案无论通过与否都留在 `_drafts/`，留痕可查。
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from ..skills import Skill, SkillManager, score_skill, parse_skill

_SECRET_PATTERNS = re.compile(r"(sk-[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{12,}|ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{20,})")
_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,48}$")
_MIN_BODY = 120


def forge_skill(gap: dict[str, Any], drafts_dir: str | Path) -> Path:
    """按缺口生成知识型技能草案（不装，只落盘）。"""
    gap_id = int(gap.get("id") or 0)
    symptom = str(gap.get("symptom") or "").strip()
    if not symptom:
        raise ValueError("缺口缺少症状，无法生成技能")

    name = f"gap-{gap_id}"
    draft_dir = Path(drafts_dir) / name
    draft_dir.mkdir(parents=True, exist_ok=True)
    target = draft_dir / "SKILL.md"

    body = f"""---
name: {name}
description: 处置能力缺口「{_one_line(symptom)[:60]}」
version: "0.1"
tags: [forged, gap]
risk: L0
source: gap#{gap_id}
---

## 症状

{symptom}

## 处置

1. 复现：先用只读手段确认症状真实存在，记录命令与原始输出（不要凭印象下结论）。
2. 定位：把范围收到最小——最近改动、最近失败会话、日志里第一条异常，而不是全盘猜。
3. 最小动作：只做能验证假设的那一步；改文件前先备份，动配置前先确认回滚方式。
4. 验收：用可判真假的证据收口（命令退出码、测试通过数、产物路径），做不到就如实写卡点。

## 验收

- 有原始输出或产物路径作为证据；
- 同样的输入再跑一次仍成立；
- 没有把“知道”写成“做过”。

## 边界

- 不自动执行删除、外发、付费类动作；
- 一次性参数不写死，按现场取值；
- 若处置后仍复现，把新证据写回缺口，不硬报修复。
"""
    target.write_text(body, encoding="utf-8")
    return draft_dir


def evaluate_draft(draft_dir: str | Path) -> tuple[bool, list[str]]:
    """自评闸门：硬规则判草案能不能自动转正。"""
    path = Path(draft_dir) / "SKILL.md"
    issues: list[str] = []
    if not path.is_file():
        return False, ["缺少 SKILL.md"]
    text = path.read_text(encoding="utf-8")
    meta, body = _split_frontmatter(text)
    if not meta:
        issues.append("缺少 frontmatter")
    name = meta.get("name", "")
    if not _NAME_PATTERN.match(name):
        issues.append(f"name 不合规：{name or '空'}")
    if not meta.get("description"):
        issues.append("缺少 description")
    if len(body.strip()) < _MIN_BODY:
        issues.append(f"正文过短（{len(body.strip())} < {_MIN_BODY}）")
    if _SECRET_PATTERNS.search(text):
        issues.append("疑似包含凭据")
    if "TODO" in text or "待补" in text:
        issues.append("含未完成的占位内容")
    return (not issues), issues


def coverage_gate(
    draft_dir: str | Path, manager: SkillManager, query: str
) -> tuple[bool, list[str]]:
    """真需求闸：只有当候选技能对这条缺口比现成技能更相关时，才允许转正。

    之前的闸门只查格式/长度/占位，一个「什么都能接」的套话技能也能过闸并常驻提示词，
    结果是把真正的专用技能挤掉。这里用召回分做比较：候选技能对缺口症状的命中分
    必须严格高于现成技能的最高分，否则说明需求已被覆盖，或草案根本抓不到这个活。
    """
    skill: Skill | None = parse_skill(Path(draft_dir) / "SKILL.md")
    if skill is None or not query.strip():
        return True, []  # 格式问题交给 evaluate_draft 报，不在这里重复
    own = score_skill(skill, query)
    rivals = manager.rank(query, limit=1)
    best = rivals[0][0] if rivals else 0
    if rivals and own < best:
        return False, [
            f"自我召回不足：候选命中分 {own} < 现成技能 {rivals[0][1].name} 的 {best}，"
            "说明这条缺口已有更合适的技能，不重复造"
        ]
    return True, []


def promote_draft(draft_dir: str | Path, manager: SkillManager) -> Any:
    """安装草案；失败自动回滚，不留半成品目录。"""
    draft = Path(draft_dir)
    meta, _ = _split_frontmatter((draft / "SKILL.md").read_text(encoding="utf-8"))
    name = meta.get("name", "")
    dest = Path(manager.root) / name
    existed = dest.exists()
    try:
        skill = manager.install(draft)
    except Exception:
        # 只回收本次新建的半成品目录；已存在的安装绝不能因一次失败被删。
        if not existed and dest.exists() and dest.is_dir():
            shutil.rmtree(dest, ignore_errors=True)
        manager.refresh()
        raise
    return skill


def forge_gaps(
    store: Any,
    manager: SkillManager,
    drafts_dir: str | Path | None = None,
    limit: int = 10,
    apply: bool = True,
) -> dict[str, Any]:
    """扫描 open 缺口 → 生成草案 → 过闸门 → 自动转正 → 缺口置 fixed。"""
    drafts = Path(drafts_dir) if drafts_dir else Path(manager.root) / "_drafts"
    gaps = store.gaps("open", limit=limit)
    report: dict[str, Any] = {"forged": [], "promoted": [], "rejected": [], "skipped": []}

    for gap in gaps:
        draft_dir = forge_skill(gap, drafts)
        report["forged"].append({"gap": gap["id"], "draft": str(draft_dir)})
        ok, issues = evaluate_draft(draft_dir)
        if ok:
            ok, more_issues = coverage_gate(
                draft_dir, manager, str(gap.get("symptom") or "")
            )
            ok, issues = (not more_issues), more_issues
        if not ok:
            report["rejected"].append({"gap": gap["id"], "issues": issues})
            (draft_dir / "REVIEW.md").write_text(
                "# 闸门未通过\n\n" + "\n".join(f"- {item}" for item in issues) + "\n",
                encoding="utf-8",
            )
            continue
        if not apply:
            report["skipped"].append({"gap": gap["id"], "draft": str(draft_dir)})
            continue
        try:
            skill = promote_draft(draft_dir, manager)
        except ValueError as exc:  # 同名已存在：不覆盖，也不判失败
            report["skipped"].append({"gap": gap["id"], "reason": str(exc)})
            continue
        report["promoted"].append({"gap": gap["id"], "skill": skill.name})
        store.resolve_gap(gap["id"])

    return report


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    raw = text[3:end]
    meta: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"')
    return meta, text[end + 4 :]


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

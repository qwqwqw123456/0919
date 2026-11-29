from __future__ import annotations

import pytest

from doubao_agent.core.autonomy import GoalStore
from doubao_agent.core.forge import evaluate_draft, forge_gaps, forge_skill, promote_draft
from doubao_agent.skills import SkillManager


@pytest.fixture()
def root(tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    return root


@pytest.fixture()
def manager(root):
    return SkillManager(root)


@pytest.fixture()
def store(tmp_path):
    store = GoalStore(tmp_path / "agent.db")
    yield store
    store.close()


def test_forge_creates_valid_draft(root):
    draft = forge_skill({"id": 7, "symptom": "工具失败后无换路，重复踩同一个坑"}, root / "_drafts")
    assert (draft / "SKILL.md").is_file()
    ok, issues = evaluate_draft(draft)
    assert ok, issues
    text = (draft / "SKILL.md").read_text(encoding="utf-8")
    assert "name: gap-7" in text
    assert "验收" in text


def test_gate_rejects_short_body(root):
    draft = forge_skill({"id": 8, "symptom": "短"}, root / "_drafts")
    path = draft / "SKILL.md"
    path.write_text("---\nname: gap-8\ndescription: 短\n---\n\n太短\n", encoding="utf-8")
    ok, issues = evaluate_draft(draft)
    assert not ok
    assert any("正文过短" in item for item in issues)


def test_gate_rejects_secret_and_bad_name(root):
    draft = forge_skill({"id": 9, "symptom": "有凭据"}, root / "_drafts")
    path = draft / "SKILL.md"
    text = path.read_text(encoding="utf-8").replace("gap-9", "Bad Name") + "\nsk-abcdefghijklmnopqrstuvwxyz\n"
    path.write_text(text, encoding="utf-8")
    ok, issues = evaluate_draft(draft)
    assert not ok
    assert any("name 不合规" in item for item in issues)
    assert any("凭据" in item for item in issues)


def test_promote_installs_skill(root, manager):
    draft = forge_skill({"id": 10, "symptom": "缺口症状：失败后不沉淀经验"}, root / "_drafts")
    skill = promote_draft(draft, manager)
    assert skill.name == "gap-10"
    assert manager.get("gap-10") is not None


def test_promote_rolls_back_on_conflict(root, manager):
    first = forge_skill({"id": 11, "symptom": "第一次"}, root / "_drafts")
    promote_draft(first, manager)
    second = root / "_drafts" / "gap-11"
    second.mkdir(parents=True, exist_ok=True)
    (second / "SKILL.md").write_text((first / "SKILL.md").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError):
        promote_draft(second, manager)
    assert (root / "gap-11").is_dir(), "已有安装不能被回滚误删"


def test_forge_gaps_end_to_end(store, manager):
    gap = store.add_gap(None, "连续 2 轮无进展：任务只会重试，不会换路")
    report = forge_gaps(store, manager, limit=5, apply=True)
    assert len(report["promoted"]) == 1
    assert report["promoted"][0]["skill"] == f"gap-{gap['id']}"
    assert manager.get(f"gap-{gap['id']}") is not None
    assert store.gaps() == [], "转正后缺口应自动置 fixed"


def test_forge_gaps_dry_run_keeps_gap_open(store, manager):
    store.add_gap(None, "缺口症状：需要自动化但没有自动转正")
    report = forge_gaps(store, manager, limit=5, apply=False)
    assert report["promoted"] == []
    assert report["skipped"]
    assert len(store.gaps()) == 1


def test_forge_gaps_skips_same_name(store, manager):
    gap = store.add_gap(None, "同名技能已存在的情况")
    existing = manager.root / f"gap-{gap['id']}"
    existing.mkdir(parents=True, exist_ok=True)
    (existing / "SKILL.md").write_text(
        "---\nname: gap-%d\ndescription: 手工版本\n---\n\n" % gap["id"] + "正文" * 80,
        encoding="utf-8",
    )
    manager.refresh()
    report = forge_gaps(store, manager, limit=5, apply=True)
    assert report["promoted"] == []
    assert report["skipped"]
    assert len(store.gaps()) == 1, "没装成不能把缺口置 fixed"

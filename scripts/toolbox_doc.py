"""从 toolbox.yaml 生成 docs/TOOLBOX.md：按类汇总可用状态，口径以现场 PATH 为准。"""
from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
data = yaml.safe_load((ROOT / "toolbox.yaml").read_text("utf-8")) or {}
items = [t for t in (data.get("tools") or []) if isinstance(t, dict)]

CATS = defaultdict(list)
for t in items:
    CATS[str(t.get("category") or "未分类")].append(t)


def ready(t: dict) -> bool:
    return t.get("status") == "ok" and bool(shutil.which(str(t.get("entry") or "")))


total = len(items)
ok = sum(1 for t in items if ready(t))

out = [
    "# 安全工具箱清单",
    "",
    f"> 由 `scripts/toolbox_doc.py` 从 `toolbox.yaml` 生成。登记 {total} 项，入口在 PATH 的 {ok} 项。",
    "> 状态口径：`ok` = 可执行；`source_only` = 只有源码，要自己编译；`unavailable` = 本机不可用（已在 Linux 云主机上去掉了 Windows GUI/EDR 那批）。",
    "",
    "**调用方式**：`toolbox.list(category=…)` 查能力 → `toolbox.probe(name=…)` 确认能起 → `toolbox.run(name=…, args=[…])` 执行。",
    "L2 类（nuclei/ffuf/sqlmap/nmap/nxc/hydra/wafw00f/httpx2/gallery-dl/yt-dlp）走 `toolbox.scan`，且目标必须先在授权白名单里。",
    "",
]
for cat in sorted(CATS, key=lambda c: (-len(CATS[c]), c)):
    rows = CATS[cat]
    avail = sum(1 for t in rows if ready(t))
    out.append(f"## {cat}（{len(rows)} 项，可用 {avail}）")
    out.append("")
    out.append("| 名称 | 用途 | 入口 | 风险 | 状态 |")
    out.append("| --- | --- | --- | --- | --- |")
    for t in sorted(rows, key=lambda x: (not ready(x), x["name"])):
        state = "可用" if ready(t) else str(t.get("status"))
        entry = f"`{t.get('entry')}`" if t.get("entry") else "—"
        out.append(f"| {t['name']} | {t.get('desc') or ''} | {entry} | {t.get('risk') or '-'} | {state} |")
    out.append("")

out += [
    "## 配套数据",
    "",
    "- 字典：`/home/user/wordlists/`（`dirs-common.txt` 203 条、`usernames.txt` 73 条、`passwords-top.txt` 70 条），由 `scripts/make_wordlists.sh` 生成。",
    "- nuclei 模板：`/home/user/nuclei-templates/`，12,667 个模板（稀疏克隆官方库，含 cves/http/vulnerabilities/exposures/misconfiguration/technologies）。",
    "- 证据目录：`workspace/.agent/browser-evidence/`（浏览器兜底动作的截图）。",
]

(ROOT / "docs" / "TOOLBOX.md").write_text("\n".join(out) + "\n", "utf-8")
print(f"docs/TOOLBOX.md: {total} 项 / 可用 {ok}")

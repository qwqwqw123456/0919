# 自主目标层（autonomy）

对标「下一代全自主 Agent」的第一块地基：**从“被调度执行一次任务”升级为“长期目标 → 自己推进 → 自己验收 → 缺口沉淀”**。

## 为什么需要这一层

现有体系的任务链路是完整的：`intake` 出任务卡 → `scheduler`/`webhook`/`watch` 触发 → `pipeline` 拆解执行核验 → `verify` 判真假 → `evolution` 管技能生命周期。
缺的不是“把一次任务做好”，而是**任务之间的连续性**：

- 没有地方存“我这一周要达成什么”，每次运行都是孤立的；
- 没有“今天该干哪一件”的决策，只有人手写 cron；
- 做完一件事没有回写“目标推进了多少”，也不会在连续失败后停下；
- 失败暴露的能力缺口散在会话里，升级选题靠人回忆。

下一代全自主 Agent 的门槛不在单任务质量，而在**目标是否长期存在、推进是否自主、停滞是否可控、缺口是否变成下一轮升级**。`autonomy` 就是这四件事的落点。

## 分工

| 层 | 回答的问题 | 落点 |
| --- | --- | --- |
| intake | 用户这句话要做什么 | `core/intake.py` |
| scheduler / watcher | 什么时候跑 | `core/scheduler.py`、`core/watcher.py` |
| pipeline | 一次任务内部怎么拆、怎么验 | `core/pipeline.py`、`core/verify.py` |
| **autonomy** | **接下来该推进哪个目标、算不算推进、卡住了怎么办** | `core/autonomy.py` |
| evolution | 技能该留该退、配方沉淀 | `core/evolution.py` |

## 数据落点

同一 `agent.db`，四张表，不动既有结构：

| 表 | 一行是什么 |
| --- | --- |
| `goals` | 一个长期目标：标题 / 说明 / 优先级 1–5 / 状态 / 进度 / 停滞计数 / 最近推进时间 |
| `goal_steps` | 目标下的可验收步骤：目标、验收标准、状态（pending/running/verified/failed）、证据 |
| `autonomy_runs` | 每次推进：目标、步骤、会话、判定（advanced/no_progress/failed/done）、摘要 |
| `capability_gaps` | 失败暴露的能力缺口：症状、状态（open/fixed） |

## 决策口径

- **选谁**：`active` 里优先级高、且最久没推进的排前面；没有待做步骤的目标不出任务卡。
- **下一步**：按 `seq` 取第一个 pending/running/failed 步骤；目标还没有步骤时，用目标说明生成一张推进卡。
- **算不算推进**：会话 `completed` 记 `advanced`（进度 +10、停滞清零、步骤置 verified）；否则 `no_progress/failed`（停滞 +1、步骤置 failed）。
- **卡住怎么办**：连续 2 轮无进展 → 目标置 `blocked` 并自动开一条能力缺口；blocked 不再自动硬跑，等人恢复。
- **收口**：所有步骤都 verified 或显式 `done` → 目标置 `done`、进度 100%。

## 能力自造闭环（全自动，无人工审核）

`evolve forge`：把 open 缺口自动变成可加载技能，跑完硬闸门就转正。

```
capability_gaps(open)
  → forge_skill：生成知识型 SKILL.md（症状 / 处置 / 验收 / 边界）
  → evaluate_draft：硬规则闸门（frontmatter、name 合规、正文 ≥120 字、无凭据模式、无占位）
  → promote_draft：装进 skills_dir 并热加载；同名已存在不覆盖；失败自动回收半成品
  → store.resolve_gap：缺口置 fixed
```

闸门四条都是可判真假的规则，不是模型自评：

1. frontmatter 必有 `name` / `description`，`name` 只许小写字母数字与连字符；
2. 正文 ≥120 字，不许 TODO / 待补；
3. 出现 `sk-` / `AKIA` / `ghp_` / `Bearer <长串>` 直接拒；
4. 安装失败只回收“本次新建”的目录，已有安装永不被误删。

实测（隔离库与临时技能目录，无人工介入）：

```
目标 #1 连续两轮无进展 → blocked，自动开缺口 #1
evolve forge → 生成 1｜转正 1｜拒绝 0｜跳过 0
autonomy gaps → 没有待修的能力缺口
skills/ → gap-1 已装载
```

## 命令

```bash
doubao-agent autonomy add "对标下一代全自主 Agent" --detail "..." --priority 5
doubao-agent autonomy step 1 "落地目标层并接入 CLI" --acceptance "pytest 全绿 + tick 有输出"
doubao-agent autonomy list [--status active|blocked|done|all]
doubao-agent autonomy get 1
doubao-agent autonomy tick            # 默认只出今天的任务卡，不执行
doubao-agent autonomy tick --execute  # 真跑这一张卡（消耗模型预算）
doubao-agent autonomy record 1 --verdict advanced --summary "..."   # 外部执行后回写
doubao-agent autonomy gaps [--status all]
doubao-agent autonomy resolve 3
doubao-agent autonomy status
doubao-agent autonomy pause|resume|drop 1
doubao-agent evolve forge              # 缺口 → 技能草案 → 闸门 → 自动转正（默认真转，无人工审核）
doubao-agent evolve forge --dry-run    # 只生成草案，看闸门结果
```

## 边界（刻意保守）

- **默认预演**：`tick` 不执行，只出任务卡；`--execute` 才真跑。避免后台进程无人看守烧预算。
- **不自己调模型做决策**：选目标和出任务卡是规则，不需要额外推理调用；需要拆解时由被跑的那次会话里 pipeline 完成。
- **自动造知识技能，不自动造可执行代码**：缺口 → 知识技能草案 → 闸门 → 转正已全自动（`evolve forge`），没有人工审批；可执行的脚本技能不自动装载，只留草案（跑错会伤环境）。
- **blocked 不硬跑**：连续两轮无进展就停，防止“跑得多、进得少”的假勤奋。
- **只升不降的进度是假的**：`advanced` 固定 +10，只有全部步骤 verified 才到 100，不做百分比美化。

## 下一步（按差距排）

1. `tick` 接调度：每天定时 `plan()`，把任务卡推给用户或自动 `--execute`（需预算上限）。
2. 目标来源自动化：从画像 / 长期记忆里的“长期目标”自动建目标，不用手写。
3. 自主选题升级：缺口聚类后直接挂成目标的步骤（forge 已打通“缺口→造技能”，还差“缺口→造代码改动”）。
4. 多目标调度：按截止时间与依赖排序，而不是只按优先级。

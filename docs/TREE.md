# 技能树回写（Tree Ledger）

> 数字口径：本文件写于 11 月下旬，已滞后。文件数 / 行数 / 测试数 / 工具数一律以 `docs/STATE.md`（`scripts/state.py` 自动生成）为准。

把每次 Agent 运行的证据写回「网络安全技能树 · 29 类依赖图谱」的 A/P/B/C，并在跨类共现时自动生成依赖边。目标是让图谱跟着真实跑过的任务长，而不是靠人手工标注。

## 等级口径（只升不降）

| 等级 | 含义 | 判定 |
|---|---|---|
| A 已验 | 本机可复现 | 有执行类工具成功（`script.run_shell` / `script.run_python` / `host.sandbox_execute_bash` / `host.sandbox_execute_code` / `host.browser_gui_execute_action` / `toolbox.run`）且会话收敛 |
| P 部分验 | 有分析无执行 | 分类命中但只做了推理/检索 |
| B 待验 | 未自验 | 会话 failed/incomplete，或执行类工具全失败 |
| C 边界 | 被拦/无结论 | 权限拒绝且没有任何执行 |

- 证据只能抬高等级：A 记录记 `ok`，B/C 记录记 `fail` 并置 `regressed`，但不会把已验类别打回去。
- 分类不中的会话不写账，避免噪声污染图谱。

## 分类

- 词法来自 `data/sec-tree-v55.json`（29 类 / 93 子类 / 2667 词条）+ `data/sec-tree-alias.json`（每类 6–15 个中英别名）。
- 权重：显式 `#N` +6、类名分词 +3、短名/子类 +2、词条 +1、别名 +3；阈值 `MIN_SCORE=3.0`，取 top3。
- 自动边要求两边都强命中（`EDGE_MIN_SCORE=5.0`），且不在 39 条手绘边里。

## 落点

- 证据台账：`<workspace>/tree/evidence.jsonl`（一行一次会话：ts/session/task/level/status/cats/tools_ok/tools_fail/denied/spans/note）。
- 状态每次由证据重算，不手改：`core/skilltree.py` 的 `state()`。
- 运行钩子：`Runtime.start_run()` 的 `finally` 调 `ingest_tree(session_id)`，异常只打 warning，不影响任务。
- 幂等：同一会话重复回写直接跳过。

## 接口

- CLI：`doubao-agent tree status | ingest --session ID [--scan --limit N] | edges | export --out FILE`
- HTTP：`GET /api/tree`、`POST /api/tree/ingest`、`POST /api/tree/scan`、`GET /api/tree/export`
- 控制台「图谱」视图：原图谱页整页嵌入（`static/tree.html?embed=1`），数据优先取本地 `/api/tree/export`，失败才回退远端 pointer；自动边在页面上画成青色虚线。

## 新鲜度（P 候选队列）

- `doubao-agent tree fresh --days 30 --limit 50 [--file 离线.json]`
- `POST /api/tree/fresh`，工作台「抓 CVE → P」按钮同源。
- 源：CISA KEV 公开 JSON（无需 key）。只入 P 队列，`fresh.jsonl` 按 CVE 去重；转 A 必须本机沙箱复现，不做自动升 A。
- 噪声门槛：分类分 ≥5 才入队；纯数字词条（年份）不进词法，英文别名按词边界匹配，避免 `proper` 命中 `rop`、`cve-2026-...` 命中 `2026`。
- 实测：45 天窗口、limit 20 → 入队 5 条（MiCollab 命令注入 / MONAI 路径穿越 / Barracuda 命令注入 / Apple 认证缺陷 / Collabora 命令注入）；同日 `XML Injection` 类弱匹配被门槛挡掉。

## 边的门槛与可解释

- 共现边：同一对类别 ≥2 次、且跨 ≥2 个会话才画线（单次任务不连线，避免刷图）。每条边带 `kind="cooccur"`、`reason`（命中词）、`explain`（证据会话），页面 `path` 上有 `<title>` 提示。
- 工具边：模板 → 类别需 ≥3 次且跨 ≥2 会话，`kind="tool"`，只在 A 级任务里计；`tree tools` 可查，页面暂不画端点。

## 快照与对比

- 每次 `export`/回写会自动落 `tree/snapshots/<时间>.json`（内容不变则不写，保留最近 60 份）。
- `doubao-agent tree diff` 输出：证据增量、新边/消失边、新工具边、等级变化；`GET /api/tree/diff` 同源，工作台图谱条显示「对比上份快照」。
- 回归告警：`tree status` 打「⚠ 回归」行，`/api/tree` 的 `regressed` 计数在工作台显示橙标。

## 新鲜度转 A 的入口

- `doubao-agent tree triage [--id CVE-x]` 生成 `tree/triage-YYYYMMDD.md`：资产确认 → 版本核对 → 配置核对 → 隔离验证 → 回写，全部只读步骤，不含利用载荷；候选状态改 `triaged`。
- `POST /api/tree/triage` 返回 markdown 全文。

## 每日抓取

- 服务内定时：`serve` 启动后每 20 小时判断一次，到期抓 KEV（`tree/fresh-last.json` 记账），失败只打日志。
- 系统兜底：`scripts/tree-fresh-daily.sh`，crontab 每 04:17 跑一次，日志 `tree/fresh-cron.log`。系统盘重启会丢 crontab，重装命令：
  `(crontab -l; echo "17 4 * * * /home/user/Doubao/chats/1413030229010434/doubao-agent/scripts/tree-fresh-daily.sh") | crontab -`

## 词条检索（Agent 索引）

- `doubao-agent tree lookup 提权 --limit 10` 与 `GET /api/tree/lookup?q=&limit=`：在 2667 条索引里按名称/正文子串查找，名称命中优先，返回类/子类/状态/正文摘要。
- 工作台图谱条右侧输入框同源，输入即查（260ms 防抖，最多 8 条），结果面板显示类与子类、正文前 120 字。


## 推演流光 / 工具台账 / 失败轨迹 / 策略（2026-11-29）

- **推演路径**：`GET /api/tree/pulse?q=`、`tree pulse <任务原文>`。用同一套分类词法把任务折成 T0→T4 的节点序列，私网 IP（10./192.168./172.16-31.）额外加权 #1 网络底层与 #3 内网域控；段与段之间标注 `curated`（手绘实边）或 `jump`（推导）。页面只负责点亮与跑虚线，结论固定写“推理链·未执行”，不当成执行记录。
- **工具台账**：证据里每条 `steps` 记录 `tool/tpl/elapsed_ms/ok/error/denied`；`state.cats[n].tools_detail` 给成功率、均值、P95、超时上限（运行时默认 120s），`host` 给本机 CPU/内存/Agent RSS 快照。`GET /api/tree/tools?no=`、`/api/tree/tools`。
- **失败轨迹**：`GET /api/tree/fails`、`tree fails`。真失败才计入（运行失败/B/C 级或工具报错），单纯被 L3 权限拦下另记 `denied`，不涂红。`fail_last.first_fail` 指向第一次报错的步骤，页面标“← 卡在这”。
- **自然语言策略**：`GET/POST /api/tree/strategy`、`tree strategy [--text|--clear]`；落 `tree/strategy.json`。解析成 deny/prefer 标记（破坏性 payload / 暴力破解 / 无文件 / 反弹 shell 会展开成具体工具名），deny 直接灌进 `PermissionPolicy.deny`：命中工具名或参数即拒，不进审批；图谱工具台账同步标“策略禁”。没映射到具体工具的原文保留为标记，页面如实显示。

- **窄屏单列**：页面宽度 <760px 时，29 类按 T0→T4 纵向单列排布，连线改为左侧竖轨，不再横向五列挤压；节点 meta 常驻 `T0/T1…` 标。
- **自动边试算**：`GET /api/tree/auto?min_count=&min_sessions=`、`tree autolinks --min-count --min-sessions`。只读试算，不改图谱；默认门槛仍是 2 次/2 会话。实测降到 1 次/1 会话也只有 #4→#5 一条（证据里同一任务几乎只命中一类），所以自动边为 0 不是门槛卡住。
- **策略预览**：`POST /api/tree/strategy {text, preview:true}` 只解析不落盘；页面输入 400ms 防抖预览，保存前弹确认列出将拦工具，取消则服务端策略不变。
- **工具 0% 口径**：`blocked_calls` 记录被权限拦下的次数；全被拦时显示“拦N”而不是 0%，并注明“不计失败”。
- **回归口径**：`regressed` 只认「有非权限类的真实工具失败步骤」的 B/C 证据；纯权限拒绝、没跑工具的空证据不再误标能力下降。
- **`sudo` 参数不升级风险**：工具描述里出现 `sudo: Use sudo privileges` 只是“支持提权”，`infer_risk` 会当 L3，`PermissionPolicy` 在调用前再看实参，只有真的传 `sudo=True` 才按 L3，否则按 L1 放行。历史被拦记录保留，不回写。
## 发布通道（已接通）

- 指针仓库：`qwqwqw123456/sec-tree-go` 的 `pointer.json`（页面里 `PTR` 三源：jsDelivr ×2 + gh-proxy 直读 raw，按 `t` 取最新）。
- 发布四步：
  1. `tree export --out tree-export.json`；
  2. 上传 JSON 得到 `meta` 地址（CDN 直链）；
  3. `python3 scripts/publish_cdn.py --meta <meta地址> --out tree-shell.html` 生成独立壳（`shellV=s15x`，首屏先问指针，避免吃旧缓存；下载按钮指回原始 CDN 直链）；
  4. 上传壳得到 `url`，改 `pointer.json` 的 `url/shellV/meta/v/t`，push 到 `main`。
- 旧入口 `aka.doubaocdn.com/s/J1fvwP4Q3v` 会因 `shellV` 变化自动 `location.replace` 到新壳，不用换链接；实测两个入口都落到同一新壳、29 节点、A 25。
- 缓存：jsDelivr `@main` 可能滞后数小时，三源按 `t` 比新旧，gh-proxy 直读 raw 通常 1–2 分钟内生效。

## 工具维度

- 证据里的成功/失败工具分别聚合进 `state.cats[no].tools` 与 `tools_fail`（tool → 次数），只做软关联，不生成依赖边；工具挂节点前必须先按 `docs/TOOL-ATTRIBUTION.md` 的命令模板归属规范归一。

## 词条库与 Agent 索引

- 两份原始 JSON 已落到仓库：`data/sec-words.json`（2667 条词条，136 KB）、`data/sec-agent-index.json`（类/子类/词条三级 + status + 六段正文，1.4 MB，可直接做 RAG）。
- 本地直出：`GET /api/tree/download?which=words|agent`，图谱页两个下载按钮已指向本地，不再依赖远端 CDN。
- 索引与 `data/sec-tree-v55.json` 的差别：v55 只给分类与边，agent 索引带每个词条的正文，可用于后续检索/生成，不参与分类打分。

## 导出格式

与图谱页同构：`{meta, D, EV, edges, auto_edges}`，`EV` 每类带 `lv` 与 `note`，可直接替换页面 meta 做本地预览；**不回写 CDN**（外发动作需确认）。

## 实测

- `3b0893ee067a`（UPX 加壳 + 逆向脱壳）：A，命中 #4(9.0)、#5(9.0)，自动长出 `#4 → #5`，手绘边里没有这条。
- `cd2d7d7e6024`（失败反馈）：B，只命中 #5，给 #5 记一次 fail，等级保持 A。
- `021a9f17694d` / `bae46920ccef`：A，命中 #4。

## 已知边界

- 别名表是人工补的，冷门说法仍可能漏召回；漏召回只影响记账，不影响任务。
- 自动边目前只做「同任务共现」，不把「工具→类别」当边（噪声太大）。
- 图谱 `EV` 的 note 直接取会话结论摘要前 220 字，不做二次改写。

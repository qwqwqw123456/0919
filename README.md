# doubao-agent

跑在豆包 App 云电脑上的 AI Agent 运行时。CPU 环境不自建模型，推理走 OpenAI 兼容接口，工具走本地通道 + 宿主 MCP。

## 快速开始

```bash
# 1. 依赖
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. 密钥（不要写进仓库文件；.env.local 已被 .gitignore 排除）
# 运行时启动自动读取 .env.local 注入环境变量，无需手动 source。
cat > .env.local <<'EOF'
OPENAI_API_KEY='你的密钥'
EOF

# 3. 配置
cp agent.example.yaml agent.yaml   # 按需修改 model 段
.venv/bin/doubao-agent run "往知识库写一条：项目已启动，然后检索‘项目’"
```

## 换机 / 整机重建恢复

云电脑沙箱重建后本地状态会清空，源码与配置模板在 git 仓库，按下面恢复：

```bash
git clone <仓库地址> && cd doubao-agent
./scripts/bootstrap.sh          # 建 .venv、装依赖、备配置、装入内置技能、自检（幂等，不含密钥）
# 脚本检测到缺 .env.local 时会提示；手动写入密钥后即可运行
```

- **随仓库恢复**：源码、Python 依赖（`pyproject.toml`）、配置模板（`agent.example.yaml`）、内置技能；脚本把 `skills/` 下内置技能装入 `skills_dir`（同名已存在则跳过，不覆盖自建）。
- **不随包迁移**：`.env.local`（密钥，已 gitignore，换机后手动填，不入库不外发）；`.agent/`（会话 / 记忆 / 知识库 / 调度登记）、`runs/`（审计产物）、以及你在 `skills_dir` 自建的技能均为本机易失状态，新环境从空态起步，需要时另行导出恢复。
- 浏览器 / 电脑操作驱动属于平台层可选包，不在本仓库依赖内；需要真实 GUI 操作时按平台说明补装。

## 配置要点（`agent.yaml`）

| 段 | 说明 |
| --- | --- |
| `model` | `provider: openai` + `base_url`（带版本段）+ `model` + `api_key_env`；`mock` 仅用于离线联通测试 |
| `permission_mode` | `auto` / `guarded` / `manual`；配合预授权规则（`auto_approve` 或独立 `policy-rules.yaml`）可无人值守 |
| `rules_file` | 独立预授权规则文件（路径前缀 / 命令白名单 / 金额上限 / 工具参数规则）；改规则不碰 `agent.yaml`，默认 `<workspace>/policy-rules.yaml`，`AGENT_RULES_FILE` 可覆盖 |
| `max_calls` / `max_tokens` | 单次运行的模型调用数与 token 预算，0 表示不限；每次 run 独立计时（进程级只做累计汇总，不吃预算）；接真实模型建议设上限 |
| `serve_host` | 控制台监听地址，默认 `127.0.0.1`（仅本机）；`serve --host` 可覆盖，绑非回环必须同时配 `auth_token`，否则拒绝启动 |
| `repair_rounds` | 规划步骤工具失败时，让模型修正参数的轮数 |
| `tool_retries` | 幂等工具遇到瞬时错误（超时/连接/不可达）的重试次数 |
| `tool_rate_limits` | 按通道的每分钟调用上限，如 `{browser: 30, default: 120}` |
| `mcp_servers` / `mcp_auto_discover` | 标准 MCP 接入；留空时启动自动探测 `127.0.0.1:8091/mcp` |
| `bridge` | 通用 REST 宿主桥（当前云电脑未提供，保持 `enabled: false`） |
| `auth_token` | 控制台 `/api` 鉴权；空表示不鉴权（仅本机） |
| `policy` | 网络通信 / 模型等待的超时、重试、退避、轮询；`preset: turbo/balanced/careful`，运行中可改即生效 |

## 常用命令

```bash
doubao-agent run "任务描述" [--session <ID>] [--no-record] [--image <路径>]
doubao-agent resume <会话ID>
doubao-agent sessions
doubao-agent tools | sources | skills [reload|install <目录>|uninstall <名称>]
doubao-agent mcp list | mcp add <名称> --url <地址> | mcp remove <名称>
doubao-agent evolve status | audit [--apply] | pin <技能> | distill <配方号> | report
doubao-agent state show
doubao-agent longterm stats
doubao-agent knowledge domains
doubao-agent memory decay --days 30     # 按半衰期衰减非偏好记忆
doubao-agent metrics [--session <ID>] [--detail]  # span 汇总 / 明细、慢调用、失败数
doubao-agent audit verify [会话ID] | audit sessions | audit export <会话ID>
doubao-agent usage [--quota 10000000] [--detail]  # 累计 token 用量与额度余额
doubao-agent parallel "任务" --review    # 并行执行 + 审阅者合并仲裁
doubao-agent policy show | set model.retries=3 | preset turbo | suggest | stats
doubao-agent serve [--host 127.0.0.1]  # 控制台 + SSE，默认 8765 且仅绑本机
```

## 自进化

技能用量自动记账（use / view / 最后使用），按 14 / 30 天阈值流转 active → 闲置 → 归档，
只改状态位不删文件；成功配方可蒸馏成技能草案放进 `skills/_drafts`，人工确认后再安装。
详见 [docs/EVOLUTION.md](docs/EVOLUTION.md)；架构方案见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)，缺口路线图见 [docs/GAPS.md](docs/GAPS.md)。

## 策略层（自我提速）

超时 / 重试 / 退避 / 轮询 / 连接池统一收进 `policy` 段（`core/netpolicy.py`）。
`doubao-agent policy set model.retries=3` 运行中即生效，`preset turbo` 一键追延迟。
实测：端点卡死从 90s 判死压到 8s，异步任务发现完成 2.0s → 1.2s，抖动端点成功率 8/12 → 12/12。
详见 [docs/POLICY.md](docs/POLICY.md)，基准脚本 `scripts/bench_policy.py`。

## 控制台工作台

`doubao-agent serve` 打开 `http://127.0.0.1:8765` 即是一个多视图工作台，左侧导航对应后端真实接口：

- **概览**：工具数 / 通道在线 / 会话数 / 平均耗时，最近任务、通道健康、最慢调用。
- **任务**：会话列表 + 执行详情四切页（审计时间线、消息、产物、span 耗时），可一键恢复或取消（`/api/sessions/{id}/resume|cancel`）。
- **工具**：33 个能力按 L0–L3 风险筛选、关键词搜索，点开看 input schema。
- **知识库**：列表 / 新增（带 7 类 domain）/ 删除 / 语义检索（`/api/knowledge`、`/api/knowledge/search`）。
- **定时**：cron 任务的增删、启停开关、立即触发（`/api/schedules`）。
- **指标**：span 总量、失败数、最慢 5 条、按工具与按类型分布（`/api/metrics`）。
- **技能**：本地技能清单与风险级别（`/api/skills`）。
- **图谱**：直接把原「29 类依赖图谱」整页嵌进工作台，数据源换成本地 `/api/tree/export`（EV/自动边实时反映 Agent 回写）；顶部可回写最近任务、抓 CVE 进 P 队列、导出 JSON（`/api/tree`、`/api/tree/ingest`、`/api/tree/scan`、`/api/tree/fresh`、`/api/tree/diff`、`/api/tree/triage`、`/api/tree/export`、`/api/tree/download`）。§ 图谱条可直查 2667 条词条正文（`/api/tree/lookup`）；自动边要 ≥2 次跨 ≥2 会话才画；每次导出自动落快照，`tree diff` 看新增边与等级变化。§ 词条库 2667 条与 Agent 索引已随仓库落在 `data/`，页面下载按钮本地直出。§ 发布走 `qwqwqw123456/sec-tree-go` 的 `pointer.json`：`scripts/publish_cdn.py` 生成壳，改指针即上线。
- **策略**：22 项 network/model 参数在线查看来源并热改，`turbo / balanced / careful` 一键切换，实测 p50/p90 与建议可套用（`/api/policy`、`/api/policy/set`、`/api/policy/preset`）。

## 可靠性与可观测

- 工具执行写入 `tool_runs`：同会话内幂等工具（L0/L1）按「工具 + 参数指纹」命中成功记录时直接回放，不再重复执行；L2/L3 永不重放。
- 瞬时错误（超时/连接/不可达）按 `tool_retries` 指数退避重试；权限拒绝与参数错误不重试。
- 模型调用与工具调用写入 `spans`，`metrics` / `GET /api/metrics` 可看总耗时、慢调用与失败数。
- 审计链支持 `audit export`：先校验再导出，链损坏拒绝导出。

## 记忆结构

- **工作记忆**：`working_state` 单条状态，含焦点线、工作流节点、写入锁等 16 项，会话开头先读。
- **长期记忆**：`lessons`（日期/事件/判断/结果/教训）、`observations`、`deviations` 三张表。
- **知识域**：知识文档可归属 `01 认知与思维` … `07 国家政策` 七个域，检索可域内过滤，`domain=auto` 按查询自动路由。
- **记忆闭环**：被注入且任务成功则加分、失败则降权；`decay` 按未使用时长半衰期衰减，偏好不衰减。

## 通道

`script`（Python/Shell）· `knowledge`（分块检索）· `skill`（渐进加载）· `mcp`（stdio/sse/http）· `api`（OpenAPI 声明）· `native` / `browser` / `desktop`（依赖宿主能力）。

脚本通道边界：工作区内的 `cwd`、非登录 shell、超时或取消整组回收子进程。

## 测试

```bash
.venv/bin/python -m pytest tests -q
```

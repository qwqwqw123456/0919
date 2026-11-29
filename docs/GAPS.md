# 缺口路线图 GAPS

> 口径：以下结论来自 `src/doubao_agent/` 源码实读与本机实跑（基线 57 个 Python 文件 / 10906 行 / 45 测试文件 / 258 passed，分支 `feat/evolution-layer`）。
> 本表只登记「现状证据 → 缺口 → 归属 → 优先级 → 验收方向」，不重复 `ARCHITECTURE.md` 的设计原则。归属分两类：**运行时**（本仓库可改）、**平台侧**（云电脑宿主提供，运行时只做隔离适配）。

## 1. 已覆盖（不再重复规划）

| 能力 | 现状证据 |
| --- | --- |
| 三层记忆 + 检索 | `working_state` / `lessons·observations·deviations` / `documents·chunks`；知识库同步+异步检索，向量失败退回关键词混合 |
| 上下文压缩 | `core/agent.py` `_trim_messages`：保留 system + 最近消息，对齐 user 边界；被裁早期 user 要点并入 system 注记 |
| 调度 / 并行 / 续跑 / 重放 | `schedules` cron；`parallel` 子任务；检查点 + `resume`；配方 `replay` 零模型重放 |
| 权限与审计（续） | 审计记录带 `seq`（与哈希一起入链，篡改可判）；`code/command/content` 内嵌 Bearer/sk-/AKIA/gh*_/JWT 与 `key=value` 值模式打码；MCP stdio 子进程默认最小环境，`inherit_env` 显式才继承全量；Skill 通道与脚本通道同口径（进程组回收 + 会话取消） |
| 权限与审计 | 风险 L0–L3；`auto / guarded / manual`；审计追加式哈希链 JSONL，凭据按字段名脱敏（`code/command/content` 内嵌值不打码；值模式脱敏仅长期记忆出口）；哈希链已用完整 sha256（64 hex）并加 `flock` 跨进程锁串行化追加，校验兼容历史 16 hex 旧链 |
| 预算与修正 | `max_calls` / `max_tokens` / `repair_rounds`；每次 run 独立 `UsageMeter`（`Runtime._run_meter`），进程级只做累计汇总不设预算，超限以 `incomplete` 收尾 |
| 注入防护 | 工具/网页/文件输出用不可信头脚包裹，其中指令不得执行（`_UNTRUSTED_HEADER/FOOTER`） |
| 守护自愈 | `daemon` 子进程退出按退避重启，SIGTERM 优雅收尾 |
| 自进化 | `skill_usage` 用量台账、active→stale→archived 生命周期、pin 保护、配方蒸馏草案 |
| 自主目标层 | `core/autonomy.py` 四表（goals / goal_steps / autonomy_runs / capability_gaps）：目标台账、按“优先级高 + 最久没推进”选目标、待做步骤生成任务卡、会话 completed 记 advanced、连续 2 轮无进展置 blocked 并自动开能力缺口；`autonomy tick` 默认只出卡，`--execute` 才真跑（`tests/test_autonomy.py` 10 条） |
| 能力自造（无人工） | `core/forge.py`：open 缺口 → 知识型技能草案 → 硬闸门（frontmatter / name / 正文长度 / 凭据模式 / 占位）→ 通过即 install 热加载 → 缺口自动置 fixed；同名不覆盖、失败只回收本次半成品；`evolve forge` 默认真转，`--dry-run` 预演；隔离库实测 1 缺口→1 技能（`tests/test_forge.py` 8 条） |
| 授权范围（Scope） | `core/scope.py`：scopes 表 + 三档 `loopback`（本机私网）/ `recon`（公网侦察全放行，默认档）/`authorized`（显式目标清单，含利用类动作），含 CIDR 与 `*.x.com` 通配；目标抽取认 URL/IP/host:port/CIDR，路径与文件名不当目标；主动工具与含 nmap/sqlmap 等标记的调用必须落在生效 scope 内，越界只拒本次调用（needs_approval=False），任务继续；利用类（sqlmap/爆破/凭证窃取）只在 authorized 档放行；启动自动签 recon（ttl 可 0=不限期）；CLI `scope issue/list/show/revoke`；`tests/test_scope.py` 30 条，含 Agent 级「越界后仍完成」一例 |
| 付费闸（唯一 L3） | `permissions.is_paid_tool`：工具名分段 / tag / 中文描述 / 金额参数任一命中即付费，`paid_tools` 可补名单；命中就挂起等人点头，L0–L2 非付费全部直接放行；`auto` 档同样拦付费（`tests/test_paid_gate.py` 10 条） |
| 对话式挂起恢复（无 UI 环境） | `core/suspend.py`：L3 撞上 → `pending_tasks` 落库（参数指纹+原任务）→ `SuspendHalt` → session=`suspended`、进程退出不占算力；下一句话是口令（同意/拒绝/放行 N）即决策，allow 发一次性授权后重跑，带「以后不用问」则钉进 `trust_pins`；超时 `sweep` 置 expired；`pending list/show/allow/deny/unpin`；Agent 级端到端见 `tests/test_suspend.py` 10 条 |
| 审批弹窗（高危兜底） | `core/approval.py`：待批落库 + 一次性 token + 等待/超时置 expired；CLI `approve list/show/allow/deny`；控制台 `GET /api/approvals`（token 不下发）+ `POST /api/approvals/{id}` + 前端底部弹窗 3s 轮询（`tests/test_approval.py` 7 条） |
| 触发与并发 | 控制台 `POST /api/run`、`/api/webhook`（令牌/HMAC 签名）、`/api/parallel`、`/api/schedules`；全局 `Semaphore(3)` 并发闸 |
| 离线评估集 | `eval/golden/skills.json` 规则样例 + `eval/runner.py` 判定器，纳入 pytest 闸门；模型端到端样例占位 |
| 多模态输入 | `run --image/--attach/--screen/--ocr`：图片直传（≤5MB，OpenAI `image_url`）、视频 ffprobe 元信息 + ffmpeg 抽帧（≤4 帧，宽 ≤1280）+ 内嵌字幕抽取、音频读同名 `.txt/.srt/.vtt` 转写稿、X11 截屏、tesseract（chi_sim+eng）OCR；实测 LongCat-2.5 能直接读图与读帧 |
| 持久层并发 | 12 个 Store 统一走 `core/db.py`（WAL + busy_timeout 30s + synchronous=NORMAL）；异常逃逸的会话在 `Agent.run` finally 收成 `failed`，不留 running 悬挂 |
| 可靠性与可观测 | `tool_runs` 同会话幂等只读/可逆工具按参数指纹回放（L2/L3 永不重放）；`spans` 记录模型/工具耗时与成败，`metrics` 与 `GET /api/metrics`、`/api/sessions/{id}/trace` 聚合；`audit export` 先校验哈希链再导出；记忆 `feedback` 命中成功加分/失败降权、`decay` 半衰期衰减（偏好不衰减）；知识库 `domain=auto` 关键词路由；`parallel --review` 审阅者合并结果并标注冲突；journal preview 截断 2000 字符，回放静默截断、无 `truncated` 标记 |

## 2. 运行时缺口

### P0 — 决定能否长期无人值守且越用越稳

| # | 缺口 | 现状证据 | 验收方向 | 状态 |
| --- | --- | --- | --- | --- |
| G1 | **事件驱动触发** | 已有 cron 定时 + 手动/API 调起；`POST /api/webhook` 支持令牌或 HMAC-SHA256 签名入站触发；`watch_enabled` 开启后轮询目录 mtime 快照，新增/修改/删除广播 `file_change`，同路径同类事件在轮询窗口内防抖合并，配 `watch_task` 模板才触发运行 | 文件变更 / 外部回调均可起任务；入站触发带鉴权或签名，不裸奔 | **已落地**：webhook 验签 + 文件变更监听（含删除事件与防抖）已接入 |
| G2 | **进化评估集** | `eval/golden/skills.json` 离线样例 + `eval/runner.py` 判定器，纳入 pytest 闸门；`include_model` 时按当前配置构造真实 provider 跑端到端样例并断言，mock/无端点环境记跳过，离线闸门不发网络请求 | 沉淀标准任务样例与成败判定；技能/提示词迭代前先跑评估集，退化即拦截 | **已落地**：离线规则样例 + 在线模型样例均可判定 |
| G3 | **摘要式上下文压缩** | `_compact` 保留 system + 最近消息、对齐 user 边界，早期 user 要点与助手结论并入 system 注记；`context_model_summary` 开关开启时，对被裁早期消息调 provider 浓缩成模型摘要，失败回落规则要点；默认关，不额外产生模型调用 | 截断前把早期结论/决策沉淀进工作记忆或长期记忆，再按窗口裁剪 | **已落地**：规则要点 + 可选模型摘要（默认关） |

### P1 — 安全与成本

| # | 缺口 | 现状证据 | 验收方向 |
| --- | --- | --- | --- |
| G4 | **凭据加密保管** | 审计参数字段递归脱敏；长期记忆落库前对 Bearer / api_key= / JWT / ak·sk 前缀模式打码；`.env.local` 600 权限且 gitignore 排除；`core/secrets.py` 提供三层兜底：系统 keyring（`keyring` 包）、平台 vault（`AGENT_VAULT_FILE` / `AGENT_VAULT_CMD`）、passphrase 加密库（scrypt+AESGCM，`AGENT_VAULT_PASSPHRASE`），优先级 env > vault-file > keyring > vault-cmd > vault-enc，均不可用时不阻断启动、`cli secrets status` 如实报不可用 | 凭据不入日志/记忆/产物；敏感落盘可加密，或明确由平台密钥保管注入 | **已落地（能力层）**：出口脱敏 + 三层兜底；本机未装 `keyring`、无平台 vault 服务，实跑口径为 passphrase 加密库；仍未迁移用户现有 `.env.local`（改造需本人给口令，未擅自搬密钥） |
| G5 | **工具结果缓存与细粒度限流** | 幂等只读（L0）工具结果已按参数进程内缓存（`tool_cache_enabled`/`tool_cache_ttl`，replay 绕过缓存）；registry 按通道信号量并发上限 `tool_channel_concurrency`（0 不限），超限排队；另挂 `RateLimiter` 按通道 60 秒滑窗速率上限 `tool_rate_limits`，超限返回 `rate limited`；幂等工具遇瞬时错误按 `tool_retries` 指数退避重试；另有全局 `Semaphore(3)` | 幂等工具重复调用命中缓存；按通道设并发/速率上限，超限排队或拒绝而非压垮进程；瞬时失败可退避重试 | **已落地**：结果缓存 + 按通道并发闸 + 速率限流 + 工具瞬时重试已做 |
| G6 | **provider 异常兜底** | 主 Agent 与 `spawn_agent` 主执行路径均透传 `provider_retries` / `provider_retry_delay` / `provider_fallback=mock` / `model_fallback` / 摘要开关；`_status_of` 已读 `httpx.HTTPStatusError.response.status_code`，400/401/403/404 不重试；降级原因写进最终 `answer`、结果字段 `degraded`、审计 `degraded` 事件与 `degraded` 事件流。默认不降级 | 模型端点失败按策略重试/降级到备用 provider 或 mock，并在结果中显式标注降级 | **已落地**：配置透传 + 状态码判定 + 降级可见（v0.3.0，用例 `tests/test_stage0_hardening.py`） |

### P2 — 感知与协作

| # | 缺口 | 现状证据 | 验收方向 |
| --- | --- | --- | --- |
| G7 | **多模态输入面窄** | 图片/视频/音频/屏幕已入口（见上表）；**音频 ASR 仍需宿主**，本机无识别引擎；摄像头采集仍未做 | 接入语音转写、屏幕/图像理解后，内容能进入规划上下文 |
| G8 | **系统感知专用工具** | 只读 `system.status`（标准库采集 CPU 核数/内存/磁盘/本进程 PID/线程/RSS，L0 幂等，不依赖 shell 与宿主桥）；`system.net_check` 异步 TCP 连通探测（host/port/timeout，建连即关，不可达返回原因） | 注册表提供只读系统指标工具，供规划判断资源与可行性 | **已落地**：主机资源指标 + 网络连通/进程级探测已做 |
| G9 | **跨 Agent 协议** | A2A 0.3.0 **双向已落地**：服务端 card + `/a2a`（`message/send`/`message/stream`/`tasks/get`/`tasks/cancel`），task 即本机会话；客户端 `core/a2a_client.py` + 工具 `a2a.discover/send/cancel` + CLI `a2a`，默认只允许回环、外部地址须显式加白名单；待办：跨进程共享记忆契约、push notification | 记忆与结果契约跨 Agent 一致；远端推送可回调 |
| G10 | **桌面 GUI 视觉后端** | 浏览器 9 + 桌面 8 兜底工具目录在；执行依赖宿主桥，沙箱内真实截图/键鼠后端未适配 | 经宿主通道完成一次非 Web 客户端的截图、定位、点击；协议不符时有明确降级提示 |

## 2.5 本轮补的四处（A/B/C/D，已落地）

| # | 原先缺口 | 落地证据 | 验收 |
| --- | --- | --- | --- |
| A | 无「一句话 → 任务卡」入口，只能手写 cron | `core/intake.py`：`parse_task` 把中文原话拆成 对象/条件/频率/到期/动作/确认级/原话，识别不到写 `warnings` 不编造；CLI `intake [--save]`，`--save` 直接 `scheduler.add` 并把任务卡写进描述 | `tests/test_intake.py` 8 条；实跑「盯着声音玩具北京场开票，有票就提醒我」「每天下午4点提醒我发最终版资料」「帮订明天晚上7点4人的餐厅」均按预期出卡 |
| B | 结果只留在会话里，Agent 不能主动推给人 | `core/outbound.py`：`Notifier` 出口统一 脱敏 → 去重（`dedupe_hours`）→ 滚动 24h 日上限（`daily_limit`）→ 发送 → 记账；`outbox` 表留 status/error；transport 支持 console / 飞书 webhook / SMTP，配置走 `agent.yaml: outbound` 或环境变量 | `tests/test_outbound.py` 6 条；实跑重复内容判 `duplicate`、第 4 条判 `limited`、失败留痕 |
| D | **成本不透明：token 与缓存命中完全不可见** | `core/usage.py` 增 `cached_tokens` 采集（兼容 OpenAI `prompt_tokens_details.cached_tokens`、顶层 `cached_tokens`、Anthropic `cache_read_input_tokens`），`snapshot()` 出 `cache_hit_rate`；`core/agent.py` 的 `model.complete` span 落 `prompt/completion/cached/cache_hit_rate`；CLI `run` 行尾与 `usage` 汇总显示命中率 | `tests/test_usage_cache.py` 7 条；全量 457 passed（基线 450）。**实跑实测（含一次自我纠错）**：LongCat-2.5-Preview 支持前缀缓存，但有约一步的写入延迟——同请求连发时前 1–2 次可能为 0，第三次起命中；只做冷判断会误判成「整段匹配」。带暖场的 `probe-cache` 实测：基准 4818 命中 4736、尾部改一句仍命中 4736 → 前缀增量缓存可用；真实 20 步任务命中 **89.9%**。故多步循环能吃到红利，关键是稳住 system + 工具清单这段前缀，别在头部插入时间戳/随机串/按任务变的召回内容 |
| C | 画像散在记忆里，无键值、无来源/置信/冲突历史、不能停用 | `core/profile.py`：`profile_entries` + `profile_history` 两表，`set/get/list/forget/history/context_text`；改值保留旧值进历史，敏感键（password/token/secret/key/密码/密钥/凭证）直接拒写；`context_text` 一行注入 system prompt 且受字符预算约束 | `tests/test_profile.py` 6 条；实跑 set→改口→history 留「老板 → 豆神」→ forget 后不再注入 |

## 2.7 本轮硬化（P0/P1 六处，已落地并实跑）

| # | 原先问题 | 改法 | 证据 |
| --- | --- | --- | --- |
| ① 预算 | `max_tokens=0` 等于没有闸；只有 `guard.warn_tokens` 告警；失控时是「重试 × 超时 × 步数」三重叠加，唯一收尾是 `incomplete` | 新增 `core/budget.py`：`DailyBudget` 按自然日记 token/调用；`background_budget()` 取「单轮上限 ∩ 当日余额」。**只卡无人值守**（cron / 自主推进），手动跑不设死闸只记账；80% 先喊一声，到线存检查点停下，答案里直接给 `resume <session_id>` 续跑指令；当日额度用完 → 后台跳过并留 `schedule_skipped`，次日自动恢复 | `tests/test_ops_hardening.py`（预算累计/取小/干涸阻断）+ 全量 511 passed；`agent.yaml` 已写 `background_max_calls=40 / background_token_budget=600000 / daily_token_budget=3000000 / budget_warn_ratio=0.8` |
| ② 漏跑 | `due()` 只取 `next_run<=now`，`mark_ran` 从 `now` 重算下一次；daemon 停摆期间错过的触发**不留痕** | `ScheduleStore.catch_up()`：逐条把错过的时间点写进新表 `schedule_skips`，`next_run` 推到未来，返回每个计划一行；服务启动先补账，每个计划**只补跑一次**（合并，不连打 N 遍），事件总线发 `schedule_missed` | 同上测试：停机 40 分钟 → 记 N 条 skip、补跑后不再重复补；`skips()` 可按时间倒查 |
| ③ 缓存前缀 | 压缩注记拼进 `headers[-1]`（第二条 system），每次压缩都改它，实际只保住 `messages[0]` | 注记一律**新增** system 消息，既有 header 一个不动；同轮重复注记按内容去重 | 测试断言两次压缩 `out[:2]` 完全一致、首两条 system 字节不变 |
| ④ 自造技能 | 闸门只查 frontmatter/长度/占位/凭据，过闸即 install 热加载，套话技能会常驻提示词把专用技能挤掉 | 新增 `coverage_gate()`：候选对缺口症状的召回分必须**不低于**现成最强技能，否则判「已有更合适的技能，不重复造」并拒；`SkillManager` 增 `rank()` 暴露分数 | 测试：泛化草案被拒、对口草案放行 |
| ⑤ 禁止词 | `name + repr(args)` 整块小写子串匹配，说明文本里提到「删除」也命中（历史误伤 115 次） | 英文词按独立词边界匹配（`rm` 不再命中 `format`）；中文/短语只判命令/动作类字段的值（`command/name/target/url…`，含 `args/argv` 列表），不判说明文字 | 测试四条：`format-patch` 放行、`rm -rf` 拒；说明文本里的「删除」放行、命令值里的「删除」拒；原 policy 14 条全绿 |
| ⑥ 删除裸奔 | `guarded` 下 `rm -rf` / 覆盖写 / 批量删全放行，靠模型自觉 | 新增 `core/destructive.py` 前置兜底：根路径与多目标通配直接拒；单点删除/覆盖先把目标复制进 `<workspace>/.trash/<时间戳>/` 并写 `manifest.json` 再放行；备份失败就不许删。`command`（本地脚本）与 `cmd`（宿主 bash）两种入参都覆盖，`cwd` 按实际执行目录解析 | 测试 `test_destructive_preflight_blocks_root_and_backs_up_single_file`；实跑（Runtime 层）：`rm probe5.txt` → 文件消失但 `.trash/.../probe5.txt` 留档，`rm -rf /` → 明确拒绝并给替代写法 |
| ⑦ 后台挤前台 | cron 用全局 `Semaphore(3)`，手动任务排队或反之，前台等结果时被 cron 抢通道 | 后台并发单独一份额度（`background_concurrency` 默认 2）；`Runtime` 记 `foreground` 计数，cron 在前台忙时**不跑也不 mark_ran**（下一轮自然重试），手动任务永不排在 cron 后面 | `tests/test_platform.py::test_scheduler_yields_when_foreground_busy`（前台忙 → 0 次启动、0 次 mark_ran）；原并发用例仍绿 |
| ⑧ daemon 起不来 | `daemon start` 传相对 config 路径 + 子进程 `cwd=workspace`，且子进程 `PYTHONPATH` 里没有包根 → 子进程 `ModuleNotFoundError`，日志都来不及写，表现为「启动超时」 | config 一律转绝对路径；新增 `_package_env()` 把包根并进子进程 `PYTHONPATH` | 实跑：`daemon start` → `已启动 port=8765 pid=2815`，`/api/health` 返回 `status=ok`、33 工具、212 技能 |

## 2.6 已判定不做（不是缺口）

| 项 | 判定 | 理由 |
| --- | --- | --- |
| 沙盒镜像预演（Docker） | **不做**（2026-11-29 判定） | ① 闸门只剩付费，付费的风险是“扣钱”，预演既拦不住扣钱、也替代不了那句人点头；② 宿主云电脑本身就是一次性镜像（重启回滚初始镜像、仅 `/home/user` 持久），隔离层平台已给，再套 Docker 是重复建设还占磁盘；③ 预演 + 真跑是两次执行，对外部 API 不保证等价，重放可能变成两次扣费。只有将来出现“跑外部不可信代码”或“要可复现构建”的需求，才重新评估 |

## 3. 平台侧底座（运行时不承担，需向宿主确认归属）

| # | 事项 | 说明 |
| --- | --- | --- |
| P1 | 中文输入法 / 字体 | 渲染中文、输入中文的隐形基础，运行时不安装系统组件 |
| P2 | 宿主 ↔ 云电脑文件互传与剪贴板互通 | 产物回传、素材上传的通道在平台层 |
| P3 | 断连后会话保留 | 云电脑断连/切后台/被回收后的会话与进程保留策略由平台决定 |
| P4 | 快照 / 回滚 | 整机状态快照与恢复能力，非运行时职责 |
| P5 | 资源配额与端口现实 | CPU / 内存 / GPU 配额、端口占用、出口代理规则 |

## 4. 建议优先级

运行时可落地项已收口：G1 webhook 验签 + 文件变更监听（含删除事件与防抖）、G2 离线规则样例 + 在线模型质量回归、G3 规则式早期要点 + 可选模型摘要（默认关）、G4 记忆出口脱敏、G5 只读工具结果缓存 + 按通道并发闸、G6 provider 重试/降级/状态码判定/降级可见、G8 主机资源指标 + 网络/进程级探测，均已落地并纳入 pytest 闸门（基线 v1.70 / 0.3.0，258 passed）。剩余归属平台/宿主侧：G4 平台侧加密 vault（运行时无主密钥来源，不做假加密）、G7 音频/摄像头/屏录、G10 桌面 GUI 视觉后端、G9 的共享记忆契约与 push notification（A2A 双向已落地），以及 P1–P5 平台底座；这些按宿主能力开放情况再排期。

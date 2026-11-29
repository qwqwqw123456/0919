# 授权闸：人类智慧前置，机器算力跑满

一句话：**人不做 100 次点击，人只写一次规则、调一次阈值；其余交给毫秒级策略匹配，人只看那 1% 的高价值异常。**

这条线不是"要不要人工审核"，而是**把人的判断移到事前**。事前写 1 份规则、设 1 个信任阈值、配 1 个沙盒镜像；运行时按顺序过四道闸，绝大多数调用在第一、二道就自动走了，只有真正高危的才弹窗。

## 1. 四道闸，按顺序短路

| # | 闸 | 谁在这层做决定 | 命中后 |
|---|---|---|---|
| 1 | 硬禁止 | 配置里的 `deny` 规则 | 直接拒绝，不进弹窗，不消耗等待时间 |
| 2 | 规则预授权 | 配置里的 `auto_approve` / 工具自身等级 | L0 只读直接跑；L1 可逆按 autonomy 档位跑 |
| 3 | 信任分 | 历史成功率（机器判断） | L2 不可逆操作：样本 ≥8、分 ≥0.85、无连败 → 自动放行，审计理由写 `trust: …` |
| 4 | 对话兜底 | 人（回一句话） | L3 系统级 / 低信任 L2 → 落 `pending_tasks` 并挂起（进程退出不占算力），下一句话「同意/拒绝」即决策；超时按拒绝 |

关键在第 3 道：**L2 不是一律问人，而是"这个工具在这个参数范围内，过去干得怎么样"。** 同一台机器上 `write_file path=/home/user/notes/` 连续 20 次成功，下次写同一目录就不再打扰你；一旦失败一次（`streak_fail > 0`），立即退回弹窗。

第 4 道是最后一道：手机上不靠点按钮，靠回一句话——挂起落库、进程退出，下一句「同意」接着跑（详见第 3 节）。

## 2. 信任分怎么算

代码 `src/doubao_agent/core/trust.py`。

- 记账键 = **工具名 + 参数范围**（`scope_of`）：路径归到二级目录（`path:/home/user/notes`）、命令归到命令名（`cmd:git`）、URL 归到 host、其余归到纯工具名。防止"写 A 目录熟练"被误当成"任意路径都可放行"。
- 分数 = 贝叶斯平滑成功率 `(successes + 1) / (samples + 2)`。0 样本 = 0.5，不靠运气放行。
- 放行三条件同时满足：`samples >= trust_min_samples`（默认 8）、`score >= trust_threshold`（默认 0.85）、`streak_fail == 0`。
- 只放行 **L2**；**L3 永远人工**，不看分数。

配置（`agent.yaml` 或环境变量）：

```yaml
approval_timeout: 300     # 等人点确认的秒数，超时按拒绝
trust_enabled: true
trust_threshold: 0.85
trust_min_samples: 8
```

`AGENT_APPROVAL_TIMEOUT` / `AGENT_TRUST` / `AGENT_TRUST_THRESHOLD` 可覆盖。想更保守：阈值提到 0.95、样本提到 20；想更激进：样本 3、阈值 0.7——但 L3 不受影响。

## 3. 手机云电脑：对话框就是控制台（挂起 / 恢复）

**前提事实**：豆包手机 App 的云电脑里，`127.0.0.1:8765` 的控制台页面打不开，也没有按钮可点。唯一通道是对话框。所以默认 `approval_mode: suspend`：

1. 撞到需要人点头的动作 → `pending_tasks` 落库（工具、完整参数、参数指纹、原任务、剩余秒）→ 抛 `SuspendHalt`
2. Agent 捕获后直接返回审批提示，**session 记为 `suspended`，进程退出，不占算力**
3. 你下一条消息如果是一句口令 → 前置路由接住：
   - 「同意」/「放行 3」/「approve」→ 决策为 approved，发一张**一次性授权**（工具 + 参数指纹，用后即焚），然后用原任务重跑；该高危调用放行，其余照常
   - 「拒绝」/「驳回」→ 终止，原任务不再执行
   - 「同意，以后这个范围不用问我」→ 额外把该参数范围钉进 `trust_pins`，之后同类 L2 不再打扰（L3 仍要点头）
4. 超时熔断：过期未决的挂起在每次入口 `sweep()` 时置 `expired`（等同拒绝），不会留死锁
5. 没有 web 也能查：`doubao-agent pending list/show/allow/deny/unpin`

实跑（隔离库）：

```
$ doubao-agent pending list
#1  pending  L3  host.sandbox_execute_bash  L3 高危操作  剩 1798s  原任务: 清理临时目录
$ doubao-agent pending allow 1 --by chat --note 同意
#1 已approved（host.sandbox_execute_bash · L3 高危操作）
```

Agent 级端到端（`tests/test_suspend.py`）：第一轮 `status=suspended` 且 session 为 `suspended`、挂起已落库；批准后重跑 `status=completed`，假工具真的被调用。

`approval_mode: wait` 保留给有控制台可开的场景（PC），行为不变：落库 + 同步等待 `approval_timeout` 秒。

## 4. 有控制台时：弹窗三入口（同一份数据）

代码 `src/doubao_agent/core/approval.py` + `server/app.py` + `server/static/index.html`。

- 请求字段：`tool / args_summary / risk / reason / token / expires_at / status`；`args_summary` 只放关键参数，不整段回显。
- 非交互场景（定时任务、无头运行）不再"直接拒绝"，而是落一条待批、把 `#ID` 打到日志，然后**异步等待**：有人点就按结果走，没人点就超时置 `expired` 并当拒绝。
- 一次性 `token`：防止同一条请求被重复决策（幂等），`decide` 校验后状态就锁死。
- 四个入口（PC 控制台只是其中之一，不是主入口）：
  1. 控制台弹窗：`GET /api/approvals?status=pending`（**token 不下发前端**）+ `POST /api/approvals/{id}` `{"decision":"allow"}`，前端每 3 秒轮询，左下角出卡片，带剩余秒数。
  2. CLI：`doubao-agent approve list` / `show <ID>` / `allow <ID>` / `deny <ID>`。
  3. 日志：stderr 直接打印放行/驳回命令，复制即用。
  4. 推送 + 对话口令：审批一创建，若 `outbound` 配了飞书 webhook / SMTP，就把
     `【待确认 #N】工具 / 原因 / 参数 / 回「放行 N」` 直接推到手机；你在豆包对话里回
     「放行 3」或「拒绝 3」，等价于执行 `approve allow 3`。

### 3.1 手机场景（豆包 APP + 云电脑）

云电脑上的 `/api/approvals` 只监听 `127.0.0.1`，手机浏览器打不开——**页面弹窗在手机上等于不存在**。
所以手机端的"点一下"落在两处：

1. **推送**：`outbound.channel=feishu`（或 smtp）时，`_push_approval()` 把待批推到手机飞书/邮箱，一行带 ID。
2. **口令**：对话里回「放行 N / 拒绝 N」，我执行 `approve allow N --by 对话`；每日汇报必须带
   `pending_digest()` 那一行（`#ID 工具（剩 Ns）`），没列出来的等于没送达。

console 通道不会重复推送（stderr 已经打过命令），避免同一件事说三遍。

实测（本机起 `serve --port 8898`，`AGENT_DB_PATH` 指向隔离库）：

```
GET  /api/approvals?status=pending  → {"items":[{... "tool":"host.sandbox_execute_bash","risk":"L2"...}]}
POST /api/approvals/1 {"decision":"allow","by":"curl-test"} → status: approved, decided_by: curl-test
GET  /api/approvals?status=pending  → {"items":[]}
POST /api/approvals/999             → 400 {"detail":"审批请求不存在"}
```

## 5. 人的时间花在哪（这才是"无感"的成本结构）

| 人做的事 | 频率 | 形态 |
|---|---|---|
| 写/改规则与阈值 | 周级 | 改一次 yaml，之后自动匹配 |
| 回一句口令 / 点推送 | 只在 L3 / 低信任 L2 | 「放行 3」，5 秒内 |
| 看异常告警 | 日级 | 审计里 `deny` / `expired` / `streak_fail` 三类 |

反过来，机器承担的是：每次调用的风险分级、信任记账、超时轮询、审计落链。**没有一次点击被省在"猜"上，全部省在"已经证明可靠"上。**

## 6. 测试与现状

- `tests/test_trust.py` 8 条：平滑分边界、样本不足不放行、连败即锁、L3 不受信任分影响、无 TrustStore 时行为不变。
- `tests/test_approval.py` 7 条：落库、幂等决策、token 校验、等待成功/超时、过期清扫、参数摘要。
- 全量回归 **426 passed**（79s）。
- 前端两个 `<script>` 块 `node --check` 通过。

还差的两块（诚实登记，不装完成）：

1. **policy.yaml 还不是独立文件**：预授权规则仍写在 `agent.yaml` 的 `auto_approve`，没有分级规则 DSL（按路径前缀、命令白名单、金额上限分别授权）。
2. **沙盒自动验证没接线**：L2 现在靠信任分放行，没有"先在沙盒镜像里跑一遍、验证副作用再放行"的路径。
3. **进人工比例未统计**：还没有 `approve stats` 出"待批/自动放行"比例，无法证明"人只看 1–10%"。这是下一步最该补的指标。
4. **恢复是重跑、不是逐字节续跑**：批准后按原任务重跑，靠"一次性授权 + 工具幂等（L2/L3 不重放）"保证高危动作只走一次。逐消息恢复上下文还没做。

## 7. 常用命令

```bash
doubao-agent approve list                 # 看所有待批
doubao-agent approve show 3               # 看单条详情（含参数摘要与剩余秒）
doubao-agent approve allow 3 --by me      # 放行
doubao-agent approve deny 3 --note 路径不对  # 驳回
AGENT_TRUST=false doubao-agent serve      # 临时关掉信任分，全走弹窗
doubao-agent pending list               # 手机场景：看挂起队列
doubao-agent pending allow 3            # 放行（发一次性授权，重跑时生效）
doubao-agent pending deny 3             # 驳回
AGENT_APPROVAL_MODE=wait doubao-agent run "..."  # 有控制台时改回同步等待
```

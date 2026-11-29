# 授权闸：人类智慧前置，机器算力跑满

一句话：**人不做 100 次点击，人只写一次规则、调一次阈值；其余交给毫秒级策略匹配，人只看那 1% 的高价值异常。**

这条线不是"要不要人工审核"，而是**把人的判断移到事前**。事前写 1 份规则、设 1 个信任阈值、配 1 个沙盒镜像；运行时按顺序过四道闸，绝大多数调用在第一、二道就自动走了，只有真正高危的才弹窗。

## 1. 四道闸，按顺序短路

| # | 闸 | 谁在这层做决定 | 命中后 |
|---|---|---|---|
| 1 | 硬禁止 | 配置里的 `deny` 规则 | 直接拒绝，不进弹窗，不消耗等待时间 |
| 2 | 规则预授权 | 配置里的 `auto_approve` / 工具自身等级 | L0 只读直接跑；L1 可逆按 autonomy 档位跑 |
| 3 | 信任分 | 历史成功率（机器判断） | L2 不可逆操作：样本 ≥8、分 ≥0.85、无连败 → 自动放行，审计理由写 `trust: …` |
| 4 | 弹窗兜底 | 人（一次点击） | L3 系统级 / 低信任 L2 → 生成待批请求 + 一次性 token，等人点；超时按拒绝 |

关键在第 3 道：**L2 不是一律问人，而是"这个工具在这个参数范围内，过去干得怎么样"。** 同一台机器上 `write_file path=/home/user/notes/` 连续 20 次成功，下次写同一目录就不再打扰你；一旦失败一次（`streak_fail > 0`），立即退回弹窗。

第 4 道才是"顶尖 Agent 那种弹窗"：请求落库、控制台底部弹卡片、CLI 也能点，两处读写同一张表。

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

## 3. 弹窗怎么落地（同一份数据，三个入口）

代码 `src/doubao_agent/core/approval.py` + `server/app.py` + `server/static/index.html`。

- 请求字段：`tool / args_summary / risk / reason / token / expires_at / status`；`args_summary` 只放关键参数，不整段回显。
- 非交互场景（定时任务、无头运行）不再"直接拒绝"，而是落一条待批、把 `#ID` 打到日志，然后**异步等待**：有人点就按结果走，没人点就超时置 `expired` 并当拒绝。
- 一次性 `token`：防止同一条请求被重复决策（幂等），`decide` 校验后状态就锁死。
- 三个入口：
  1. 控制台弹窗：`GET /api/approvals?status=pending`（**token 不下发前端**）+ `POST /api/approvals/{id}` `{"decision":"allow"}`，前端每 3 秒轮询，左下角出卡片，带剩余秒数。
  2. CLI：`doubao-agent approve list` / `show <ID>` / `allow <ID>` / `deny <ID>`。
  3. 日志：stderr 直接打印放行/驳回命令，复制即用。

实测（本机起 `serve --port 8898`，`AGENT_DB_PATH` 指向隔离库）：

```
GET  /api/approvals?status=pending  → {"items":[{... "tool":"host.sandbox_execute_bash","risk":"L2"...}]}
POST /api/approvals/1 {"decision":"allow","by":"curl-test"} → status: approved, decided_by: curl-test
GET  /api/approvals?status=pending  → {"items":[]}
POST /api/approvals/999             → 400 {"detail":"审批请求不存在"}
```

## 4. 人的时间花在哪（这才是"无感"的成本结构）

| 人做的事 | 频率 | 形态 |
|---|---|---|
| 写/改规则与阈值 | 周级 | 改一次 yaml，之后自动匹配 |
| 点弹窗 | 只在 L3 / 低信任 L2 | 一次点击，5 秒内 |
| 看异常告警 | 日级 | 审计里 `deny` / `expired` / `streak_fail` 三类 |

反过来，机器承担的是：每次调用的风险分级、信任记账、超时轮询、审计落链。**没有一次点击被省在"猜"上，全部省在"已经证明可靠"上。**

## 5. 测试与现状

- `tests/test_trust.py` 8 条：平滑分边界、样本不足不放行、连败即锁、L3 不受信任分影响、无 TrustStore 时行为不变。
- `tests/test_approval.py` 7 条：落库、幂等决策、token 校验、等待成功/超时、过期清扫、参数摘要。
- 全量回归 **426 passed**（79s）。
- 前端两个 `<script>` 块 `node --check` 通过。

还差的两块（诚实登记，不装完成）：

1. **policy.yaml 还不是独立文件**：预授权规则仍写在 `agent.yaml` 的 `auto_approve`，没有分级规则 DSL（按路径前缀、命令白名单、金额上限分别授权）。
2. **沙盒自动验证没接线**：L2 现在靠信任分放行，没有"先在沙盒镜像里跑一遍、验证副作用再放行"的路径。
3. **进人工比例未统计**：还没有 `approve stats` 出"待批/自动放行"比例，无法证明"人只看 1–10%"。这是下一步最该补的指标。

## 6. 常用命令

```bash
doubao-agent approve list                 # 看所有待批
doubao-agent approve show 3               # 看单条详情（含参数摘要与剩余秒）
doubao-agent approve allow 3 --by me      # 放行
doubao-agent approve deny 3 --note 路径不对  # 驳回
AGENT_TRUST=false doubao-agent serve      # 临时关掉信任分，全走弹窗
```

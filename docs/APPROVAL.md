# 授权闸：L1/L2 直接放行，只有付费要人点头

2026-11-29 用户拍板的口径，覆盖此前的四道闸设计：

- **L0 只读 / L1 可逆 / L2 不可逆：直接放行，不问。**
- **L3 只代表一件事：要花钱。** 付费动作一律挂起等一句话确认，不论金额、不看信任分。
- 保留 `deny` 硬禁止规则：明确写死的模式，连放行都不进。

一句话：**除了钱，别的都交给机器跑；钱的事永远问一句。**

## 1. 判定顺序

| # | 闸 | 判什么 | 结果 |
|---|---|---|---|
| 1 | 硬禁止 | 配置里的 `deny` 模式 | 拒绝，不挂起、不消费等待 |
| 2 | 预授权规则 | `auto_approve` 工具/参数规则 + 独立规则文件 `policy-rules.yaml`（路径前缀 / 命令白名单 / 金额上限 / 工具参数规则） | 放行，审计写 `policy: 理由` 或 `rules file: <路径>` |
| 3 | 恢复授权 | 上一轮挂起被批准后发出的一次性 permit（工具 + 参数指纹） | 放行一次，用后即焚 |
| 4 | **付费闸** | 工具名 / tag / 描述 / 金额参数任一命中 | 挂起，等人回「同意」或「拒绝」 |
| 5 | 其余 | L0–L2 非付费 | 直接放行，审计写 `guarded: L1/L2 直接放行（原 Lx）` |

`manual` 档保留给"我想全手动"的场景，行为不变：读放行、写要问。`auto` 档也拦付费。

### 独立规则文件（`policy-rules.yaml`）

预授权规则从 `agent.yaml` 抽到单独文件：**改规则只动这个文件，不需要改 `agent.yaml`**。

- 落点：`core/policy_rules.py`；默认路径 `<workspace>/policy-rules.yaml`，`agent.yaml` 的 `rules_file` 指定路径（相对路径按配置文件所在目录解析），环境变量 `AGENT_RULES_FILE` 覆盖。
- 文件缺失或 YAML 损坏 → 回退空规则，不拖垮启动。
- 四类口径：
  - `path_prefixes`：路径类参数（`path/file/target/dest/src/directory/dir`）前缀命中；
  - `commands`：命令首词或整行前缀命中（`command/cmd/script/shell`）；
  - `amount_cap`：金额上限；带金额参数且超上限的调用不被规则预授权，落到常规闸；
  - `auto_approve`：与旧 `agent.yaml:auto_approve` 同构的工具名/参数规则。
- 边界：规则文件只做预授权，**放开不了付费闸与 scope 闸**；旧 `agent.yaml:auto_approve` 仍兼容，两套规则合并生效。
- 测试：`tests/test_policy_rules.py` 12 条（三类口径解析、前缀/白名单/上限匹配、超额不预授权、改文件即生效且全程不碰 `agent.yaml`、旧规则合并）。

### 付费判定（`is_paid_tool`）

代码 `src/doubao_agent/core/permissions.py`。命中任一条即算付费：

- 工具名分段：`pay` / `payment` / `prepay` / `checkout` / `purchase` / `subscribe` / `recharge` / `billing` / `charge` / `refund`（按 `. _ - /` 分段匹配，所以 `send_payload` 不会被当成付费）
- 标签：`paid` / `payment` / `billing` / `purchase` / `checkout`
- 描述含中文：支付 / 付款 / 付费 / 下单 / 购买 / 充值 / 订阅 / 续费 / 计费 / 结算 / 扣费 / 退款
- 描述含英文：payment / checkout / purchase / billing / subscribe / recharge / place order / paywall
- 参数 `amount` / `price` / `total` / `cost` / `spend` / `fee` 大于 0，或 `paid=true`
- `agent.yaml` 的 `paid_tools: [工具名...]` 显式补名单

宁可误判成付费（多问一句），也不放过一笔真花钱的调用——这是"任何付费必须用户确认，无小额例外"的落地。

## 2. 信任分现在只做观测

`core/trust.py` 仍在记账（工具 + 参数范围的成功/失败），但**不再参与放行判断**：L2 不需要攒分就过，付费再怎么高分也要问。

保留它的理由：`trust summary` 能看出哪类操作最容易失败，为"改规则/改工具"提供依据；`trust_pins` 的「以后不用问」也只剩记录意义，不再能绕过付费闸。

## 3. 手机云电脑：对话框就是控制台（挂起 / 恢复）

**前提事实**：豆包手机 App 的云电脑里，`127.0.0.1:8765` 的控制台页面打不开，唯一通道是对话框。所以默认 `approval_mode: suspend`：

1. 撞到付费动作 → `pending_tasks` 落库（工具、完整参数、参数指纹、原任务、剩余秒）→ 抛 `SuspendHalt`
2. Agent 捕获后直接返回审批提示，**session 记为 `suspended`，进程退出，不占算力**
3. 你下一条消息如果是一句口令，前置路由接住：
   - 「同意」/「放行 3」/「approve」→ 批准，发一次性授权，然后用原任务重跑；该付费调用放行，其余照常
   - 「拒绝」/「驳回」→ 终止，原任务不再执行
4. 超时熔断：过期未决的挂起在每次入口 `sweep()` 时置 `expired`（等同拒绝），不留死锁
5. 没有 web 也能查：`doubao-agent pending list/show/allow/deny/unpin`

实跑（隔离库）：

```
$ doubao-agent pending list
#1  pending  L3  billing.pay_order  L3 付费动作  剩 1798s  原任务: 下单买会员
$ doubao-agent pending allow 1 --by chat --note 同意
#1 已approved（billing.pay_order · L3 付费动作）
```

Agent 级端到端（`tests/test_suspend.py`）：第一轮 `status=suspended` 且 session 为 `suspended`；批准后重跑 `status=completed`，被拦的付费工具真的被调用。

`approval_mode: wait` 保留给有控制台可开的 PC，行为不变：落库 + 同步等 `approval_timeout` 秒。

## 4. 测试与现状

- `tests/test_paid_gate.py` 10 条：名字/标签/中文/金额四种命中、`payload` 不误判、显式名单、`auto` 档也拦付费、L1/L2/L3 非付费全放行、`manual` 档不变。
- `tests/test_suspend.py` 10 条：口令解析（含"不同意"不被"同意"吃掉）、落库、超时 sweep、一次性 permit、Agent 级挂起→批准→重跑。
- `tests/test_trust.py` / `test_governance.py` / `test_policy.py` 已按新口径改写断言。
- 全量回归见提交说明（每次提交都跑）。

已知边界（不装完成）：

1. **付费识别是关键词 + 参数金额**，不是支付网关对账。工具描述写得太含糊、又不在 `paid_tools` 里，就可能判成非付费——这是唯一的漏口，靠配置补。
2. **恢复是"原任务重跑 + 一次性授权"**，不是逐消息续跑上下文。
3. **系统级操作（sudo / 删库 / 批量覆盖）按你的口径已降为 L2 直接放行**；要收回就加一条 `deny` 规则，或把它列进 `paid_tools` 立刻拦住。
4. **不建 Docker 沙盒预演**：付费闸靠“人点头 + 一次性授权”，预演替不了这一步；宿主云电脑本身是一次性镜像，隔离已由平台给（详见 `docs/GAPS.md` 2.6）。

## 5. 常用命令

```bash
doubao-agent pending list                 # 看挂起队列（手机端主要入口）
doubao-agent pending show 3               # 单条详情：参数、原任务、剩余秒
doubao-agent pending allow 3 --by chat    # 放行，发一次性授权
doubao-agent pending deny 3               # 驳回
doubao-agent trust summary                # 观测：哪类操作失败最多
AGENT_APPROVAL_MODE=wait doubao-agent run "..."  # 有控制台时改回同步等待
```

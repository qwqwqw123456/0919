# 网安 Agent 的「全自动 vs 安全边界」架构评审

> 口径：本文件所有结论来自 `src/doubao_agent/` 源码实读（分支 `feat/evolution-layer`，HEAD `7661568`）与本机台账记录，不引用推测。
> 结论一句话：**闸门放错了维度**——现在按"每个动作可不可逆"判，结果只有全开或全关两档，没有中间层；网安域的风险应由"目标域"决定，不由"动作"决定。

## 1. 诊断：三个结构性问题

### 1.1 设计上明确拒绝了 allowlist（白名单）

- `src/doubao_agent/types.py:10`：`"""Reversibility level. Permissions are gated by this, not by allowlists."""`
- `src/doubao_agent/utils.py:32`：`"""Infer reversibility from the tool name: no allowlist, only a risk hint."""`

后果：系统里没有"这个动作作用在谁身上"的表达能力。同一把 nmap，打 127.0.0.1 靶场和打外部生产目标，在权限层是同一个东西。这不叫"限制太死"，叫"没法区分"。

### 1.2 guarded 档下，除付费外全部直放

`core/permissions.py:181-184`：

```
if self.mode is PermissionMode.GUARDED:
    if paid:
        return await self._ask(...)      # 唯一 L3
    return Decision(True, False, f"guarded: L1/L2 直接放行（原 {risk.value}，唯一 L3 是付费）")
```

而 `agent.yaml:4` 就是 `permission_mode: guarded`。于是：

| 动作 | 标的风险 | 实际行为 |
| --- | --- | --- |
| `toolbox.scan`（nuclei / sqlmap / ffuf / nxc / nmap） | `Risk.IRREVERSIBLE`（`sources/toolbox.py:100-107`） | 直接放行 |
| `host.sandbox_execute_bash`（裸 bash，含 curl / 发包） | L2 | 直接放行 |
| `script.run_shell`（裸 shell） | L2 | 直接放行 |
| 删库、批量覆盖、改宿主配置 | L2 | 直接放行 |
| 任何付费动作 | L3 | 挂起等人 |

也就是说：**真正会被拦的只有花钱，动作本身拦不住任何东西**。`toolbox.scan` 的同一份 description 里写着"目标必须已在任务里明确授权"——这句是提示词，不是约束。

### 1.3 想收紧只剩一条路：manual（等于杀死全自动）

中间档位是空的。要拦 nmap，只能：

1. `deny` 正则硬拦 —— 台账已有代价：近 7 天 1,252 笔审批里 115 笔策略拦截，**全部**来自 `host.sandbox_file_operations` 旧 L3 规则误伤（`台账 2026-11-29 | FD-01` 那条 `approve stats` 记录），最终把该工具从规则里摘掉。
2. `manual` 档 —— 除只读全要人点头，无人值守直接失效。

这就是"限制太死就不全自动、放开就不安全"的来源：不是参数没调好，是模型缺一层。

### 1.4 无人值守把问题放大

`agent.yaml:44-46` 自主推进 `autonomy_max_calls/tokens = 0`（不设闸，只记录），每日 06:00 真跑，工具面 25 个（本地 + `browser_*`）。这意味着**每天有一轮无人看守的执行，其权限口径是"只要不花钱就随你打"**。

### 1.5 已有能力没有推广

`core/a2a_client.py:63-67` 已经实现了一套出站白名单（默认只允许回环，外部要显式加），报错文案完整。说明"目标域校验"在这套代码里是能做出来的，只是只做在 A2A 一个通道上。

### 1.6 GAPS 2.6 的判定漏了一类风险

`docs/GAPS.md` 2.6 判定不做 Docker 预演，三条理由（预演拦不住扣钱 / 云电脑本身一次性镜像 / 预演+真跑可能重复扣费）都成立。但它只覆盖"钱"和"本机状态"两类风险，**没覆盖"把包打到外部目标"**——这类后果镜像回滚救不了，别人的日志里已经留下你的 IP。

## 2. 目标架构：一次任务一张 Scope

核心换位：**审批的对象从"动作"改成"任务的目标域"**。人只在开工时签一次，执行期内全自动。

```
签发层（人做一次）       执行层（全自动）              边界层（越界即止）
Scope{目标/工具族/        scope 有效 → 全部直接跑        抽目标 → 不在 scope
出口档/速率/预算/时限}    唯一例外：付费仍挂起          → 该步 deny + 替代路径
                                                      → 任务继续跑其余步骤
```

三条必须成立的设计点：

1. **阻断粒度是一步，不是一整单。** 越界只 deny 当前这一步并给替代路径（沿用 `agent.py:1186` `_deny_advice` 的既有机制），任务继续走别的步骤。审批之所以杀掉全自动，就是因为它阻断的是"整条任务"。
2. **出口校验放在 DNS 之后。** 域名 → 解析 → IP → 比对 CIDR。只比对 URL 字符串等于没做，`evil.com` 302 到内网、DNS rebinding 都能绕过。
3. **不可逆写不做审批，做回收。** `/home/user` 之外本就是一次性镜像（重启回滚），真正要护的是持久区：`rm/mv` 先进 `.trash/<时间戳>/`，保留 7 天。这比审批便宜，也不阻断自动。

## 3. 三档 Scope 口径（2026-11-29 修订：侦察不再受限）

| 档位 | 目标集合 | 放行口径 | 默认用于 |
| --- | --- | --- | --- |
| `loopback` | 127.0.0.1 / 私网段 / 本机靶场 | 全放行 | 本地复现、无人值守 tick |
| `recon` | 公网任意 | **侦察类全放行**：nmap/masscan/nuclei/ffuf/枚举/指纹/被动情报，不限速 | 默认档，启动自动签发 |
| `authorized` | 显式清单：域名 / IP / CIDR / `*.corp.example.com` | 全放行，含利用类（sqlmap/爆破/凭证窃取/反弹） | 授权范围内的实战评估 |
| 付费 | — | 任何档位下仍需人点头 | 覆盖所有档 |

关键修订：上一版把 `open` 档设成"只被动侦察"，等于把主动侦察也锁了——这不对。侦察是安全工作的基本动作，
**唯一需要人签字的边界只剩下"利用类动作作用在谁身上"**。所以默认档从 loopback 改成 recon，且默认不限期可调。

## 3.5 预算口径（2026-11-29 定稿：软闸 + 可续，不设死上限）

「预算上限哪有不超的」——所以不靠上限拦，靠**超了能接着跑**：

| 项 | 口径 |
| --- | --- |
| 谁受限 | 只限**无人值守**：cron 调度、自主推进 tick。手动 `run` 不设死闸，只记账 |
| 单轮 | `background_token_budget`（默认 60 万 token）、`background_max_calls`（默认 40 次）；与当日余额取小 |
| 当日 | `daily_token_budget`（默认 300 万）；用完 → 后台这一轮记 `schedule_skipped` 跳过，次日自动恢复，不硬烧 |
| 告警 | 到单轮 80%（`budget_warn_ratio`）打一条 `[budget]`，不打断 |
| 到线 | 不是失败：检查点已落盘，答案里直接给「回一句继续 / `resume <session_id>`」；续跑可带新预算 |
| 记账 | `budget_days`（按日记 token/调用），`schedule_skips`（记错过的触发），两表都可直接查 |

一句话：**花超了不是事故，是停在你面前等你一句话；手动永远能跑。**

## 4. 落地切片（按现有代码接，不动测试口径）

### 切片 1：Scope 实体与判定（半天）

- 新增 `core/scope.py`：`Scope` dataclass（targets / tool_prefixes / egress / rate / budget / ttl / evidence_dir）+ `scopes` 表 + `issue / active / check_target / check_tool / revoke / expire`。
- `permissions.authorize` 在 deny 判定之后、rule 判定之前插一层：`scope.check(...)`，越界返回 `Decision(False, False, "越界：目标不在本次 scope")`。
- CLI：`scope issue / list / revoke / show`。
- 单测 ≥12 条，必须含一条"越界只 deny 该步、会话继续"。

### 切片 2：目标抽取器（一天）

- 按工具族抽目标：`toolbox.run/scan` 的 `args` 里扫 URL / host / IP / CIDR；`script.run_shell` 扫命令 token；`browser.open` 扫 url；`a2a` 复用既有白名单。
- 审计落 `scope_violation` 事件（含抽取到的目标 + scope_id），台账可见。

### 切片 3：出口与回收（一天）

- `netpolicy` 增 `egress` 段：代理式校验（最小实现为"抽到的 host 解析后比对 CIDR"，失败即拒并留痕）。
- `.trash` 回收：`/home/user` 内 rm/mv 前置搬运，7 天清理。
- 自主 tick 签发 `loopback` scope；要 `authorized` 必须落一条人签记录。

## 5. 验收标准（可跑，不靠嘴说）

1. 无 scope 时 `toolbox.scan` 被 deny，且会话不中断（后续步骤照常执行，最终 answer 带缺口语义）。
2. `recon` scope 下 `nmap 8.8.8.8` 通过；`loopback` 档下同一命令被 deny。
3. `recon` 档下 `sqlmap --dump 8.8.8.8` 被 deny；换 `authorized` 且目标在清单内则通过。
3. `authorized` scope 下超出速率返回 rate limited，而不是照发包。
4. 域名解析到 scope 外 IP 的请求，在出口层被拒并留痕。
5. 全量 pytest 474 条 + 新增 ≥12 条全绿；`764` 之前的既有口径不变。

## 6. 明确不做

- **不恢复多级审批**：那是把全自动杀掉的老路（台账 115 次误伤的来源）。
- **不做 Docker 预演**：GAPS 2.6 三条理由仍成立，且预演解决不了出站问题。
- **不把 `toolbox.scan` 降成 L0**：它是目前唯一天然带"目标"参数的地方，降级等于放弃唯一校验点。
- **不靠 deny 正则做主要防线**：已经证明两头不讨好（该拦的漏、不该拦的误伤）。

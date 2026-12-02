# 瘦身留壳（方案 A）执行手册

> 2026-12-02 起执行。目标：把"通用可替"的代码换成熟件，把人力和注意力全押在"独有资产"上；**不动已经调好的核心链路**。

## 0. 先更正我自己的口径

上一版我给的 47.2% / 26.0% / 16.6% / 10.3% 是**按文件随手归的**，把 `pipeline.py`、`planner.py`、`verify.py`、`router.py` 这 1,139 行算进了"通用骨架"。按"能否被成熟库直接替代"重算（`docs/thin-shell-metrics.json` 存了机器可读结果，共 21,351 行）：

| 桶 | 行数 | 占比 | 判据 |
| --- | --- | --- | --- |
| 通用可替 | 9,760 | **45.7%** | 成熟库/OS 已白送：CLI 交互、HTTP 层、provider 适配、会话存储、遥测、子进程托管 |
| 独有资产 | 8,988 | **42.1%** | 换任何框架都带不走：中文任务拆解+核验、scope 授权、netpolicy、技能树、知识库、记忆/长期、进化、校准、信任 |
| 平台黏合 | 1,504 | **7.0%** | 浏览器/桌面/语音/宿主桥，换平台即报废 |
| 其他 | 1,099 | **5.1%** | 类型、配置样板 |

**错在哪**：我把平台黏合高估了一倍多（16.6% → 7.0%），把你的独有资产低估了 16 个点（26.0% → 42.1%）。等于一边劝你"别换框架"，一边又把你真正值钱的东西算便宜了——这是同一个方向的偏差。

**更正后的结论**：A 更该做，而且比原来更划算。因为你值钱的部分比我说的多 60%，可替的部分只比说的少 3 个点。

## 1. 已落地：S1 子进程守卫（本次）

问题不是"代码多"，是**三处工具出口口径不一致，其中两处会把凭据泄给模型**：

- `sources/script.py` 不传 `env` → 子进程继承全量 `os.environ`；
- `sources/skill.py` 复制 `os.environ` 只加两个变量；
- `sources/toolbox.py` 反而传了最小环境。

后果：模型只要调一次 `run_shell: env`，`OPENAI_API_KEY`、`AGENT_AUTH_TOKEN` 就进上下文 → 落会话库 → 落审计日志。

改动：
- 新增 `core/proc.py`（约 90 行，收口三件事）：`child_env()` 按名称模式剔除凭据类变量（`TOKEN|SECRET|PASSWORD|API_KEY|PRIVATE_KEY|AUTH|COOKIE|BEARER`），保留必用变量，`allow` 可对个别工具白名单放行；`cpu_guard()` 统一 CPU 时间上限；`kill_group()` 统一进程组回收。
- `script.py` / `skill.py` 接上守卫，删掉各自重复的 `_set_cpu_limit` 与 `_kill_tree` 实现。
- `script.py` 输出加 `scrub_text()` 兜底：万一 `printenv` 真打出来，进上下文前替换成 `<redacted:VAR>`。

验证：
- `tests/test_proc.py` 12 条（含端到端 `run_shell: env` 断言拿不到密钥、白名单不得出现名单外变量、敏感路径拦截）。
- 全量回归 **606 passed**。

### S1 上线后被真实复现打回一次（已修完）

新密钥接通后，让模型执行 `run_shell: env`，直接暴露了三个我原方案没兜住的问题：

1. **黑名单永远漏**。旧版按名字剔除凭据，结果模型拿到 232 行、37 KB 的完整宿主机环境——里面有 proxy 账号、`HIJACK_PROXY_KEYCHAIN_KEY`、`_FAAS_CREATE_SANDBOX_PARAMS`、`DOUBAO_OFFICE_USER_OPEN_ID` 这类平台级值，全都不在旧正则里。
   → 改成 **自由 shell 走白名单**（只放行运行必需 + `AGENT_SHELL_PASS_ENV` 显式放行项），技能通道仍走"继承 + 剔除"（169 个官方 CLI 依赖平台登录态，不能一刀切）。实测 `env` 从 232 行降到 46 行，零泄露变量。
2. **模型把密钥落盘并告诉用户去哪查**。它自己写了 `runs/env_full.txt`（37,639 字节明文）和 `runs/env_presentable.txt`，答案里写"原值可查"。已全部 `shred` 销毁（指纹：`af68c00b…`、`61fa516c…`），并从 4 个位置清干净。
   → 加 `secret_path_violation()`：`.env*`、`id_rsa`、`.ssh/`、`*.pem`、`credentials`、`agent.db`、`/proc/*/environ` 一律拒绝。实测 `cat .env.local` 现在直接返回拒绝理由。
3. **原地打转没有护栏**。`max_steps: 0` 表示不限步数，同一条命令重跑 20 步都停不下来（原因是被截断的输出诱导它分段重打）。
   → `max_steps: 24`；加 `repeat_state()`：同工具同参数连续第 3 次直接短路并提示收口；截断输出改成明确说"不会给剩余部分，要全量就用脚本自己算"。

复测（真任务，非探活）：`列出当前目录下最大的三个文件` → **completed，1 步，14 秒，2 次模型调用、1 次工具调用**，答案带表格，轨迹零泄露。

## 2. 下一阶段（S2）：provider 层交给成熟件

`providers/openai_compat.py`(211) + `core/model_channels.py`(137) = 348 行，在替 LiteLLM 干活：多厂商 URL 拼装、重试、备援切换、流式解析。

做法：`LiteLLM` 只做 transport，**上层 `model_channels` 保留**（它管的是你的主备策略与预算，不是通用活）。
准入条件（不达标就不合）：
1. 全量测试绿；
2. 5 个真实任务的通过率不低于现状；
3. 单任务平均成本不升；
4. 失败信息不退化（现在能报出 `主备模型均不可用: status=401 …`，换完必须还能报）。

## 3. 明确不做

| 不做 | 理由 |
| --- | --- |
| 用 LangGraph 重写 `pipeline/planner/verify` | 那是 1,139 行**中文任务专用**的拆解/核验规则，属于资产。榜单实测同模型换壳只值 3–5 分，换掉等于把这部分经验归零。 |
| 重写 `server/app.py`(868) | 已经是 FastAPI 薄壳，再薄也省不出量。 |
| 删 CLI(2,551) | 是你的操作入口，删它省的是行数，赔的是可用性。 |
| 拆掉平台黏合 7% | 浏览器/桌面/语音是你"跨应用办事"的根，换壳方案 B 才需要牺牲它。 |

## 4. 阻断项已解除（2026-12-02 18:2x）

旧 AppId 返回 `401 invalid_api_key`，已换新 key 并写回 `.env.local`（原文件留备份于 `~/.hermes/`，未入库）。
换 key 时发现 `restart_agent.sh` 是"健康就退出"的幂等设计，进程还捏着旧 key 不重载——已加 `--force` 开关，换密钥/改配置必须用它。

现状：健康 `ok`，模型可选（`LongCat-2.5-Preview` 主 / `LongCat-2.5` 备），真实任务可跑通。

## 5. 复现命令

```bash
# 占比（机器可读结果落在 docs/thin-shell-metrics.json）
.venv/bin/python -c "import json;print(json.load(open('docs/thin-shell-metrics.json')))"
# 回归
.venv/bin/python -m pytest -q
# 守卫单测
.venv/bin/python -m pytest tests/test_proc.py -q
```

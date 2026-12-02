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
- 新增 `tests/test_proc.py` 6 条（含端到端 `run_shell: env` 断言拿不到密钥）。
- 全量回归 **600 passed**（基线 594 + 新增 6）。
- 线上实跑受阻断，见第 4 节。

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

## 4. 阻断项：模型通道当前是死的

线上 `/api/run` 实测返回：`主备模型均不可用：status=401 invalid_api_key，无效的AppId: ak_2dP0B74…`。
直连 `https://api.longcat.chat/openai/v1` 用 `.env.local` 里同一把 key，同样 401。
对照：今天 15:26 / 15:35 的会话是 `completed`，说明这把 key 在这两小时里失效或额度终止。

影响：**任何走模型的会话现在都跑不起来**，包括第 2 节准入条件里的"5 任务对照"。工具链路本身不受影响（S1 的验证走的是直调工具的端到端断言，不依赖模型）。

处置：需要你在 LongCat 控制台换一把有效 AppId，写回 `.env.local` 的 `OPENAI_API_KEY`，我重启后立刻跑 S2 的对照。

## 5. 复现命令

```bash
# 占比（机器可读结果落在 docs/thin-shell-metrics.json）
.venv/bin/python -c "import json;print(json.load(open('docs/thin-shell-metrics.json')))"
# 回归
.venv/bin/python -m pytest -q
# 守卫单测
.venv/bin/python -m pytest tests/test_proc.py -q
```

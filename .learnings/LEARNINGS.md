# 教训账本

按 Pattern-Key 去重。同因再犯只累加 Count，不新增条目。

| Pattern-Key | Count | 首次 | 最近 | 教训 | 硬性做法 |
| --- | --- | --- | --- | --- | --- |
| probe-field-guess | 1 | 2026-12-02 | 2026-12-02 | 写 SSE 探针时凭记忆把事件字段写成 `session_id`，实际是 `session`，订阅 300 秒零事件、整段等待全废 | 写任何探针/客户端前，先从 `server/app.py` 读端点真实字段与事件形状，禁止凭记忆拼字段；探针首轮必须打印收到的原始事件做形状校验 |
| test-suite-no-timeout | 1 | 2026-12-02 | 2026-12-02 | 全量 pytest 无硬超时，一次 futex 挂死烧掉 19 分钟才发现 | 全量回归一律 `timeout 300 pytest -q` 且输出落日志；超时先按 `-v` 定位单文件复跑，不盲目重试 |
| reuse-stale-probe | 1 | 2026-12-02 | 2026-12-02 | 直接复用上一轮的 `/tmp/probe2.py`，文件已被清理，白跑一轮 | `/tmp` 产物不当作跨轮资产，用前 `ls` 确认；需要复用的脚本落到仓库 `scripts/` 下 |
| verify-loop-too-heavy | 1 | 2026-12-02 | 2026-12-02 | 每次改完都跑全量 pytest（96s），一轮改动跑 3 次全量，验证时间远超编码时间 | 改完先 `scripts/quicktest.sh <相关测试文件>`（实测 1.9s），全量只在提交前跑一次 |
| litellm-pooled-client | 1 | 2026-12-02 | 2026-12-02 | LiteLLM 在本机代理环境下断流：6 次调用 4 次 MidStreamFallbackError/APIConnectionError，真实任务 240 秒零输出；自带连接池被宿主代理掐死，自写通道每请求新建连接才稳 | 自带连接池的模型 SDK 不直接换；要换必须先验证「单请求新建连接」是否可配置，且实测 20 次以上无断流 |

## Pattern-Key: marker-only-answer
- 症状：会话 result 只有 `<<UNTRUSTED:xxxx>>`（26 字符），表面 completed，实际零信息。
- 根因：模型偶发把不可信边界标记当结论回吐，旧代码只判「空字符串」，标记不算空。
- 修法：`_marker_only()` 判定，剥离标记后为空则按空回复重答；连续 3 次才认失败。

## Pattern-Key: scrub-numeric-id
- 症状：工具输出里的 `/home/user/Doubao/chats/1413030229010434/` 被打成 `<redacted:SESSION_ID>`，路径无法直接复制。
- 根因：`scrub_text` 只按「变量名含敏感词 + 值长度 ≥12」脱敏，13 位账号 ID 被误当密钥。
- 修法：纯数字值不参与脱敏；明文密钥仍按原规则替换。

## Pattern-Key: patch-hit-protocol-not-impl
- 症状：给 `HttpHostBridge` 加 `probe()`，grep 显示方法已存在，但运行时 `AttributeError: no attribute 'probe'`。
- 根因：同一文件里 Protocol 声明 `async def list_capabilities(...): ...` 在前，脚本替换命中的是声明而不是实现类。
- 修法：改公共类的方法，替换锚点要带上实现特有的语句（`self._client.post(` 这类）；改完必须实例化实跑一次，不能只看 grep 命中。

## Pattern-Key: danger-substring-false-positive
- 症状：`rm -rf /tmp/zzz` 被判成 `rm -rf /`（清空根目录），合法的删子目录请求全被拒。
- 根因：危险词表用子串匹配，`rm -rf /` 是 `rm -rf /tmp/...` 的前缀。
- 修法：危险判定改成边界正则（`/` 后必须是结束/分隔符/引号），只读判定才用「首词白名单」。两者职责分开：白名单管"这个工具能不能做"，危险正则管"这一步是不是清盘"。

## Pattern-Key: model-keepalive-hang
- 症状：会话长时间 `running`、`step=0`、无 `tool_call`，`spans` 里只有一条已经成功的 model 记录。
- 根因：流式端点只发 keepalive 不发内容时，`first_token_timeout` 看的是"下一行"，keepalive 也算一行，看门狗永远不会触发；请求本身也没有整体上限。
- 修法：单次模型调用加 `model_step_timeout`（默认 90s）硬上限，`asyncio.wait_for` 包住主备两条腿；启动时 `reap_stale_running()` 收尾上个进程遗留的 running 会话，别让僵尸占并发。

## Pattern-Key: spec-ambiguity-fake-completion
- 症状：任务「在 /x/inactive.py 实现 mark_inactive」返回 `completed`，answer 正文是 `[stdout] exists: False`，目标文件 0 字节；换一次运行写出文件，但 `days_since_login` 算成了「距 30 天阈值的天数」而不是「距上次登录」。
- 根因：规格没冻结（字段类型、边界闭开、输出契约都没写死）时，模型会把低成本的临近动作（`os.path.exists`）当成任务本身，然后拿检查结果当结论交卷；此时没有任何判定器能判"对不对"，系统就把空转记为完成。
- 修法：(1) 完成前按任务里点明的产出路径校验文件存在且非空，缺就先退回重做一次，仍缺判 `incomplete`；(2) 写意图词表要覆盖「实现/重构/补/输出到」这类说法，否则护栏根本不触发；(3) 更根本的是任务入口先冻规格，规格可判定才有判定器可谈。

## Pattern-Key: latency-metric-mixing
- 症状：Agent 读 `system.policy` 后把 `model.first_byte` 从 20s 压到 8s，理由是"p50 30.4s 太保守"；实测提速为 0（32.5s → 30.5s），且下一次调用就可能被首包阈值误杀。
- 根因：`record("model", 总时长)` 记的是整次生成耗时（含逐字输出），`suggest()` 却拿它推首包阈值。另外 n=2 时 `int(n*0.9)-1` 取到最小值，p90 比 p50 还小，数据本身自相矛盾。
- 修法：首包与总时长分开记（`first=`），stats 出 `first_p50/first_p90`；百分位索引 `round(q*(n-1))` 再夹到 [0,n-1]；没有首包样本就不允许建议 first_byte。空响应（无内容无工具调用）记 ok=False，否则 p50 被 1 秒的空包拉低。

## Pattern-Key: tuning-without-remeasurement
- 症状：Agent 改完策略立刻宣布"已提速"，没有任何前后对比。
- 根因：`tune` 只返回 diff，没强制复测；提示词里也没有"改完必须同任务复测"的硬要求。
- 修法：tune 返回明确写"新值从下一次调用起生效，提速要用同一任务复测"；报告里显示 `last_tune`（时间+理由+diff）；判断提速只看同族任务前后耗时和 fails，不看配置值本身。

## probe-with-h-as-death-sentence
**症状**：58 个已装工具里 21 个被判"探活失败"，实际全都能跑。
**根因**：用 `-h` 当统一探活参数，并把退出码非 0 当成损坏。argparse 系 `-h` 返回 2，nmap 返回 1，radare2 把 `-h` 当文件名；JVM/大字典类工具 8s 内不退出。
**规矩**：探活只回答"能不能起"。判死只有两种情况：启动失败（FileNotFound）、静默非零退出。超时归 slow 并放行，提示调大 timeout。

## plan-answer-is-tool-dump
**症状**：要求"转 PDF"，agent 回了一份 80 项工具箱清单，状态 completed。
**根因**：`_execute_plan` 的 tools 分支把最后一个工具的输出直接当 answer，且规划路径没接 `_selfcheck`（只有主循环接）。
**规矩**：规划完成也必须过同一道验收；任何路径的 completed 都要过 selfcheck。

## stale-artifact-passes-verification
**症状**：清空产物后重跑，验收仍通过——上一轮残留的 PDF 顶替了本次产出。
**根因**：产物校验只查 exists + size，不查 mtime。
**规矩**：产物必须"比本次运行新"（mtime >= 启动时刻 - 1s）。旧文件不算本次产出。

## input-path-counted-as-deliverable
**症状**：`把 A.md 转成 PDF 落到 B.pdf`，A.md 被判成"没落盘的旧产物"，任务误判 incomplete。
**根因**：`deliverable_paths` 只看"有写意图 + 有路径"，不看路径是输入还是输出。
**规矩**：优先取输出引导词（保存/写到/落到/生成/导出/转成…）后面的路径；自查与产物校验必须用同一口径（`deliverable_paths`），不能一边用 `paths_in`。

## plan-text-counted-as-answer
**症状**：模型只回 `[计划] 调用 toolbox.probe`（12 token、0 次工具调用），被判 completed。
**根因**：`_execute_plan` 往历史写伪 assistant 消息（`[计划] 调用 X`）+ 带 tool_call_id 的 tool 消息，但没有对应 tool_calls，形成非法序列；模型模仿该格式复述一句。
**规矩**：不往历史写伪工具消息；主循环识别"只有计划文本无 tool_calls"并逼它真调用（限一次）。

## planner-without-timeout
**症状**：请求 42s 后整个 run failed，`ReadTimeout`，session 里零消息。
**根因**：只有主循环有 `model_step_timeout`，planner 的 `provider.complete` 裸调，httpx 自己超时后异常冒泡。
**规矩**：所有模型调用（主循环/规划/修复/核验）都必须有自己的 `asyncio.wait_for` 上限；规划失败返回 None 回落，不崩 run。

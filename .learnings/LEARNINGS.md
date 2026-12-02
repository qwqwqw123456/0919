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

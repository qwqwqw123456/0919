# agent-console

本地 agent 运行时与控制台。纯标准库，无第三方依赖。

## 放在哪（位置很重要）

推荐放在**你自己的项目目录 / 持久卷**，例如：

```
/home/user/Doubao/agent-console
```

判据：`/home/user` 挂在持久卷 `hpvs_fs`（`findmnt -T /home/user` 可查），重启不重置；
`/`、`/workspace`、`/run`、`/runtime` 是 overlay / tmpfs，重启即清空——**不要放那里**。

## 跑起来

```bash
git clone https://github.com/qwqwqw123456/0919.git
cd 0919/agent-console        # 必须在 agent-console/ 下，包名才可导入
./bootstrap.sh               # 幂等，已在跑则直接返回
```

控制台 http://127.0.0.1:8765 （用 `--port` 可改）。

## 自行修炼

`agentd/train.py` 是不依赖外部模型的自我改进闭环，六步：

```
python3 -m agentd.train            # 演习，只看不修
python3 -m agentd.train --apply    # 采纳低风险修复
```

1. **自省** 读近 400 条日志 + 全部任务，抽出错误样本
2. **提炼** 命中规则库，生成具体修复方案
3. **试炼** 在 `/tmp` 影子目录演练，通过才继续
4. **采纳** 落库前把原值写进 `data/training/undo.json`（可回滚）
5. **复检** 修完立刻跑一次，看是不是真好了
6. **留痕** 每轮写 `data/training/run-<ts>.json` + `LESSONS.md` 台账

内置规则：

| 编号 | 规则 | 风险 | 动作 |
|---|---|---|---|
| R1 | 绝对路径断链 | low | 改成相对路径，影子目录试跑 |
| R2 | 连续失败熔断 | medium | 连续 3 次失败→暂停 |
| R3 | 调度断链 | low | 重算 next_run_at |
| R4 | 超时自适应 | low | timeout +50%（上限 300s）|
| R5 | 高频失败降噪 | medium | 一分钟任务降到五分钟 |
| R6 | 未知错误聚簇 | none | 生成候选规则，不自动启用 |

回归：`python3 tests/test_train.py`（5 项）。

## 目录

- `agentd/registry.py` agent 注册表（SQLite，重启不丢）
- `agentd/runtime.py`  调度循环（cron / interval / once / manual）
- `agentd/train.py`    修炼引擎
- `agentd/training.py` 修炼状态快照（控制台接口）
- `agentd/server.py`   REST API + 静态页（shell 动作 cwd=工程根）
- `agentd/store.py`    任务与日志表
- `agentd/actions.py`  shell / http / note 执行器
- `agentd/cron.py`     5 段 cron 解析
- `web/index.html`     控制台（含修练面板）
- `bootstrap.sh`       幂等拉起（端口卡死会先清理监听者）
- `tests/test_train.py` 修炼回归

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | /api/health | 探活 |
| GET | /api/stats | 汇总指标 |
| GET/POST | /api/agents | 列表 / 新建 |
| PATCH/DELETE | /api/agents/{id} | 改状态 / 删除 |
| GET/POST | /api/tasks | 列表 / 新建 |
| POST | /api/tasks/{id}/run | 立即执行 |
| GET | /api/logs | 最近日志 |
| GET | /api/training | 修炼轮次、命中规则、候选 |

## 已知坑

- 必须在 `agent-console/` 目录下执行 `python3 -m agentd`，否则 `No module named agentd`。
- 端口被卡死进程占着时，`bootstrap.sh` 用 `ss` 只杀监听者，不会误杀外壳。
- SIGTERM 处理里 `shutdown()` 必须在子线程调用，否则死锁、端口不释放。
- **任务里写绝对路径必炸**：换目录即 `Directory nonexistent`。shell 动作 cwd 固定为工程根，任务用相对路径。
- 看门狗：`crontab` 每分钟 + `.bashrc/.profile` 登录自启；换目录后要把路径一起改。

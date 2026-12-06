# agent-console

本地 agent 运行时与控制台。纯标准库，无第三方依赖。

## 放在哪（位置很重要）

推荐放在**你自己的项目目录**，例如：

```
/home/user/Doubao/chats/<会话ID>/agent-console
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

## 目录

- `agentd/registry.py` agent 注册表（SQLite，重启不丢）
- `agentd/runtime.py`  调度循环（cron / interval / once / manual）
- `agentd/server.py`   REST API + 静态页（shell 动作 cwd=工程根）
- `agentd/store.py`    任务与日志表
- `agentd/actions.py`  shell / http / note 执行器
- `agentd/cron.py`     5 段 cron 解析
- `web/index.html`     控制台
- `bootstrap.sh`       幂等拉起（端口卡死会先清理监听者）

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

## 已知坑

- 必须在 `agent-console/` 目录下执行 `python3 -m agentd`，否则 `No module named agentd`。
- 端口被卡死进程占着时，`bootstrap.sh` 用 `ss` 只杀监听者，不会误杀外壳。
- SIGTERM 处理里 `shutdown()` 必须在子线程调用，否则死锁、端口不释放。
- **任务里写绝对路径必炸**：一旦换目录（含搬家、换机器、clone 到新位置），老绝对路径直接 `Directory nonexistent`。
  现在 shell 动作的 cwd 固定为工程根，任务里用相对路径（如 `data/heartbeat.txt`），搬哪都能跑。
- 看门狗：`crontab` 每分钟 + `.bashrc/.profile` 登录自启；换目录后要把这两处路径一起改。

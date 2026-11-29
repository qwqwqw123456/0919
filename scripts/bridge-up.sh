#!/bin/sh
# 拉起宿主桥 + 守护进程；token 只放 /home/user/agent-state/bridge.token（600），不入库。
set -eu
cd "$(dirname "$0")/.."
TOKEN_FILE=/home/user/agent-state/bridge.token
LOG=/home/user/agent-state/bridge.log

[ -f "$TOKEN_FILE" ] || (umask 077; openssl rand -hex 16 > "$TOKEN_FILE")
chmod 600 "$TOKEN_FILE"
AGENT_BRIDGE_TOKEN=$(cat "$TOKEN_FILE")
export AGENT_BRIDGE_TOKEN
# 桥仅绑 127.0.0.1，本机回环不强制令牌；需要鉴权时再 export BRIDGE_TOKEN

if pgrep -f "scripts/host_bridge.py" >/dev/null 2>&1; then
  echo "bridge 已在跑"
else
  BRIDGE_PORT=8770 nohup python3 scripts/host_bridge.py >> "$LOG" 2>&1 &
  echo "bridge 已启动"
fi

if [ -x .venv/bin/doubao-agent ]; then
  .venv/bin/doubao-agent daemon start 2>&1 | tail -1
else
  doubao-agent daemon start 2>&1 | tail -1
fi

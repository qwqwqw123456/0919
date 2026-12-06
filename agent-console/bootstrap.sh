#!/usr/bin/env bash
# agentd 一键拉起：幂等。端口被卡死进程占着时会先清理再接续。
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${AGENTD_PORT:-8765}"
DB="$ROOT/data/agentd.db"
LOG="$ROOT/data/agentd.log"
PIDF="$ROOT/data/agentd.pid"
URL="http://127.0.0.1:$PORT/api/health"

mkdir -p "$ROOT/data"

healthy() { curl -fsS --max-time 2 "$URL" >/dev/null 2>&1; }

# 只认监听者，避免误杀命令行里含关键字的外层 shell
port_pids() {
  ss -tlnp 2>/dev/null | awk -v p=":$PORT " '$4 ~ p {print}' \
    | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u
}

if healthy; then
  echo "agentd 已在运行（端口 $PORT）"
  exit 0
fi

for p in $(port_pids); do
  kill -9 "$p" 2>/dev/null && echo "清理占用端口的进程 $p"
done
sleep 0.5

cd "$ROOT" || exit 1
setsid nohup python3 -m agentd --host 127.0.0.1 --port "$PORT" --db "$DB" \
  >"$LOG" 2>&1 < /dev/null &
echo $! >"$PIDF"

for _ in $(seq 1 25); do
  sleep 0.3
  if healthy; then
    echo "agentd 已启动 pid=$(cat "$PIDF") → http://127.0.0.1:$PORT"
    exit 0
  fi
done

echo "启动失败，最近日志：" >&2
tail -20 "$LOG" >&2
exit 1

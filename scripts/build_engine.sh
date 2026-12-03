#!/bin/bash
# 重建 Go 执行器与浏览器执行器。源码比产物新、或产物不存在时才动手。
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if command -v go >/dev/null 2>&1; then
  if [ ! -x "$ROOT/engine/bin/netprobe" ] || [ "$ROOT/engine/cmd/netprobe/main.go" -nt "$ROOT/engine/bin/netprobe" ]; then
    (cd "$ROOT/engine" && go build -o bin/netprobe ./cmd/netprobe) && echo "engine: rebuilt"
  else
    echo "engine: up to date"
  fi
else
  echo "engine: go 未安装，跳过（net.* 工具将不注册）"
fi

if command -v node >/dev/null 2>&1 && [ -d "$ROOT/browser/node_modules" ]; then
  if [ ! -f "$ROOT/browser/dist/cli.js" ] || [ "$ROOT/browser/src/cli.ts" -nt "$ROOT/browser/dist/cli.js" ]; then
    (cd "$ROOT/browser" && npx tsc -p tsconfig.json) && echo "browser: rebuilt"
  else
    echo "browser: up to date"
  fi
else
  echo "browser: node 或依赖缺失，跳过（web.* 工具将不注册）"
fi

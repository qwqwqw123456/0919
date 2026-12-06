"""入口：python -m agentd --host 127.0.0.1 --port 8765"""
from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

from .server import serve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentd", description="本地 agent 运行时与控制台")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default="data/agentd.db")
    ap.add_argument("--interval", type=int, default=20, help="调度扫描间隔（秒）")
    ap.add_argument("--no-runtime", action="store_true", help="只起 Web，不跑调度线程")
    args = ap.parse_args(argv)

    db = Path(args.db)
    db.parent.mkdir(parents=True, exist_ok=True)

    httpd = serve(args.host, args.port, str(db), interval=args.interval,
                  start_runtime=not args.no_runtime)

    def _shutdown(signum, frame):  # noqa: ARG001
        # shutdown() 必须由另一个线程调用，否则在 serve_forever 所在线程里会死锁。
        print("\n[agentd] 收到退出信号，正在收敛…", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"[agentd] 控制台 http://{args.host}:{args.port}  db={db}", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    finally:
        httpd.server_close()
        print("[agentd] 已退出", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

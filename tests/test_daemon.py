from __future__ import annotations

import os

from doubao_agent.daemon import alive, health, paths, read_pid


def test_read_pid_parses_int_and_handles_missing_or_bad(tmp_path) -> None:
    pid_file, _ = paths(tmp_path)
    pid_file.write_text("12345\n", encoding="utf-8")
    assert read_pid(pid_file) == 12345

    missing = tmp_path / "nope.pid"
    assert read_pid(missing) is None

    pid_file.write_text("not-a-number", encoding="utf-8")
    assert read_pid(pid_file) is None


def test_alive_reports_current_process_and_missing_pid() -> None:
    assert alive(os.getpid()) is True
    assert alive(99999999) is False


def test_paths_creates_agent_dir(tmp_path) -> None:
    pid_file, log_file = paths(tmp_path)
    assert pid_file.name == "daemon.pid"
    assert log_file.name == "daemon.log"
    assert pid_file.parent.is_dir()


def test_health_sends_token_and_waits_long_enough(monkeypatch) -> None:
    from doubao_agent import daemon as daemon_mod

    seen: dict[str, object] = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            return False

        def read(self) -> bytes:
            return b'{"status": "ok"}'

    def fake_urlopen(request, timeout=None):
        seen["auth"] = request.get_header("Authorization")
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setenv("AGENT_AUTH_TOKEN", "tkn")
    monkeypatch.setattr(daemon_mod.urllib.request, "urlopen", fake_urlopen)

    assert daemon_mod.health(8765) == {"status": "ok"}
    # 配了 auth_token 时 /api/* 全要鉴权，不带令牌恒 401
    assert seen["auth"] == "Bearer tkn"
    # /api/health 回全量清单，实测 >1s；超时压到 1s 会把已启动判成超时
    assert float(seen["timeout"]) >= 2.0
    assert health is daemon_mod.health

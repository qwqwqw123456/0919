"""结果验收（oracle）：只有能判的才下结论，判不了不背书也不作废。"""

from __future__ import annotations

from doubao_agent.core.oracle import classify, reason, verify, verified_flag


def test_disk_with_numbers_passes():
    answer = "磁盘总占用约 366.6M，最大目录 /opt/browser 0.30 GiB"
    assert verify("看一下磁盘占用，找出最大的目录", answer) == "pass"


def test_error_output_fails():
    answer = "ERR Command 'du -x --max-depth=1 /home/user' timeout after 20s"
    assert verify("看一下磁盘占用，找出最大的目录", answer) == "fail"


def test_port_and_count_shapes():
    assert verify("查一下 8765 端口谁在监听", "监听端口：8765, 8080") == "pass"
    assert verify("统计会话数量", "共 81 条会话") == "pass"
    assert verify("统计会话数量", "读不到数据，权限不足") == "fail"


def test_open_ended_is_unknown():
    assert classify("写一句诗") == "unknown"
    assert verify("写一句诗", "春风又绿江南岸") == "unknown"


def test_empty_answer_fails():
    assert verify("看一下磁盘占用", "") == "fail"


def test_flags():
    assert verified_flag("pass") == 1
    assert verified_flag("fail") == 0
    assert verified_flag("unknown") == -1


def test_reason_is_short():
    assert len(reason("看一下磁盘占用", "fail")) < 40

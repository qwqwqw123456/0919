from __future__ import annotations


def test_attribute_single_tool_gets_full_token() -> None:
    from doubao_agent.core.cost import attribute

    data = attribute([
        {"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 800, "read_tools": ["script.run_shell"]},
        {"prompt_tokens": 500, "completion_tokens": 100, "cached_tokens": 400},
    ])
    assert data["calls"] == 2
    rows = {row["tool"]: row for row in data["by_tool"]}
    assert rows["script.run_shell"]["tokens"] == 1200
    assert rows["script.run_shell"]["calls"] == 1
    # 没有工具痕迹的那次单独记，不摊到工具头上
    assert rows["（无工具）"]["tokens"] == 600
    assert data["shared_calls"] == 0
    assert data["cache_hit_rate"] == round(1200 / 1500, 4)


def test_attribute_splits_when_one_call_read_many_tools() -> None:
    from doubao_agent.core.cost import attribute

    data = attribute([
        {"prompt_tokens": 600, "completion_tokens": 0, "read_tools": ["a", "b", "c"]},
    ])
    assert data["shared_calls"] == 1
    assert all(row["tokens"] == 200 for row in data["by_tool"])
    assert len(data["by_tool"]) == 3


def test_claimed_paths_and_verification(tmp_path) -> None:
    from doubao_agent.core.artifacts import claimed_paths, verify_claims

    (tmp_path / "report.md").write_text("# ok", "utf-8")
    text = "产物：report.md、channel_summary.csv、/tmp/none.png"

    names = claimed_paths(text)
    assert "report.md" in names and "channel_summary.csv" in names

    result = verify_claims(text, [tmp_path])
    assert "report.md" in result["found"]
    assert "channel_summary.csv" in result["missing"]


def test_verify_claims_ignores_plain_sentence() -> None:
    from doubao_agent.core.artifacts import verify_claims

    result = verify_claims("这一步没有产出文件，只给了结论。", [])
    assert result["checked"] == 0 and result["missing"] == []

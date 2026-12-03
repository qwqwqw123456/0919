from doubao_agent.core.schema import check, flatten

SCHEMA = {
    "type": "object",
    "properties": {
        "host": {"type": "string", "minLength": 1},
        "port": {"type": "integer", "minimum": 1, "maximum": 65535},
        "mode": {"type": "string", "enum": ["fast", "slow"]},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["host"],
    "additionalProperties": False,
}


def test_valid_passes():
    assert check(SCHEMA, {"host": "a", "port": 80, "mode": "fast", "tags": ["x"]}) == []


def test_missing_required():
    assert "缺少必填字段" in check(SCHEMA, {})[0]


def test_type_mismatch_and_bool_is_not_int():
    assert any("应为 integer" in i for i in check(SCHEMA, {"host": "a", "port": "80"}))
    assert any("应为 integer" in i for i in check(SCHEMA, {"host": "a", "port": True}))


def test_enum_and_bounds():
    issues = check(SCHEMA, {"host": "a", "mode": "medium", "port": 70000})
    assert any("只能是" in i for i in issues)
    assert any("不能大于" in i for i in issues)


def test_extra_field_rejected_when_properties_declared():
    issues = check(SCHEMA, {"host": "a", "explain": "多余"})
    assert any("不在允许字段内" in i for i in issues)


def test_array_items_checked():
    assert any("tags[1]" in i for i in check(SCHEMA, {"host": "a", "tags": ["ok", 2]}))


def test_open_schema_is_not_policed():
    # 没声明 properties 的老工具：只校验 type，不拦未知字段
    assert check({"type": "object"}, {"anything": 1}) == []
    assert check(None, {"anything": 1}) == []


def test_flatten_truncates():
    issues = [f"- x{i}" for i in range(12)]
    text = flatten(issues, limit=3)
    assert "另有 9 项未列" in text


# --- URL 不是本地路径（自检误判回归） ---
from doubao_agent.core.agent import deliverable_paths
from doubao_agent.core.verify import paths_in, strip_urls


def test_url_is_not_a_local_path():
    assert paths_in("打开 http://127.0.0.1:8100/index.html 并汇报标题") == []
    assert paths_in("见 https://example.com/a/b.json") == []


def test_real_local_path_still_found():
    assert paths_in("已写入 /tmp/out/report.md") == ["/tmp/out/report.md"]


def test_strip_urls_keeps_rest():
    text = "从 http://h/x.html 取内容，存到 /tmp/a.json"
    assert "http" not in strip_urls(text)
    assert "/tmp/a.json" in strip_urls(text)


def test_deliverable_paths_ignores_url():
    assert deliverable_paths("把结果写到 http://h/p.html") == []
    assert deliverable_paths("把结果写到 /tmp/p.json") == ["/tmp/p.json"]

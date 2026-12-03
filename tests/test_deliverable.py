from doubao_agent.core.agent import deliverable_paths


def test_paths_only_when_write_intended():
    assert deliverable_paths("读 /home/user/x.py 解释一下") == []
    assert deliverable_paths("在 /home/user/agent-state/a/kv.py 写一个函数") == ["/home/user/agent-state/a/kv.py"]
    assert deliverable_paths("把结果输出到 /home/user/out.csv") == ["/home/user/out.csv"]


def test_paths_dedup_and_multiple():
    task = "写 /home/user/a.py 和 /home/user/b.md，都保存一下"
    assert deliverable_paths(task) == ["/home/user/a.py", "/home/user/b.md"]


def test_paths_cover_implement_wording():
    assert deliverable_paths("在 /home/user/b/x.py 实现一个函数") == ["/home/user/b/x.py"]
    assert deliverable_paths("把 /home/user/b/y.py 重构一下") == ["/home/user/b/y.py"]
    assert deliverable_paths("删掉 /tmp/zzz") == []


def test_input_path_is_not_a_deliverable():
    """`把 A.md 转成 PDF 落到 B.pdf`：A 是输入，B 才是产出。"""
    from doubao_agent.core.agent import deliverable_paths

    got = deliverable_paths("把 /tmp/in.md 转成 PDF 落到 /tmp/out.pdf，报告大小")
    assert got == ["/tmp/out.pdf"], got
    got2 = deliverable_paths("读取 /tmp/a.md，生成 /tmp/b.md")
    assert got2 == ["/tmp/b.md"], got2

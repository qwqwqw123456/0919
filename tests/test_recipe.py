

def test_recipe_fingerprint_and_reuse(tmp_path):
    """同款任务能认出来，改目录/数字不影响命中；复用失败即作废。"""
    from doubao_agent.core.recipe import RecipeStore

    store = RecipeStore(tmp_path / "a.db")
    rid = store.save("看一下磁盘占用，找出最大的目录", [{"tool": "script.run_python", "arguments": {"code": "print(1)"}}])

    # 换目录、换数量仍算同款；换个无关话题不算
    assert store.find("看一下 /home/x 磁盘占用，找出最大的 3 个目录")["id"] == rid
    assert store.find("看一下磁盘占用，找出最大的目录")["id"] == rid
    assert store.find("今天天气怎么样") is None

    store.retire(rid)
    assert store.find("看一下磁盘占用，找出最大的目录") is None

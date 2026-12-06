"""修练引擎回归：诊断、试炼、采纳、回滚。无第三方依赖，直接 python3 运行。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentd import train as T
from agentd.store import Store


class TrainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "t.db")
        self.store = Store(self.db)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _ctx(self):
        return T.scan(self.store, 400)

    def test_r1_detects_and_fixes_absolute_path(self):
        bad = f"date >> {ROOT.parent}/chats/xxx/agent-console/data/h.txt"
        tid = self.store.add_task("心跳", schedule_type="interval", schedule="60",
                                  payload={"cmd": bad})
        self.store.log("[任务 %d] 心跳 → 失败: exit=2 Directory nonexistent" % tid,
                       task_id=tid, level="error")
        findings, _ = T.diagnose(self._ctx())
        r1 = [f for f in findings if f.rule == "R1"]
        self.assertEqual(len(r1), 1, "应识别出绝对路径断链")
        f = r1[0]
        self.assertIn("data/h.txt", f.fix["new_cmd"])
        ok, note = T.trial(f, self.store, ROOT)
        self.assertTrue(ok, f"试炼应通过：{note}")
        ok, _ = T.apply_fix(f, self.store)
        self.assertTrue(ok)
        self.assertEqual(self.store.get_task(tid).payload["cmd"], "date >> data/h.txt")

    def test_r3_schedule_break(self):
        tid = self.store.add_task("断链", schedule_type="interval", schedule="60",
                                  payload={"cmd": "true"}, next_run_at=None)
        findings, _ = T.diagnose(self._ctx())
        r3 = [f for f in findings if f.rule == "R3" and f.task_id == tid]
        self.assertEqual(len(r3), 1, "应识别调度断链")
        self.assertTrue(r3[0].fix["next_run_at"] > 0)

    def test_r2_circuit_breaker(self):
        tid = self.store.add_task("坏任务", schedule_type="cron", schedule="* * * * *",
                                  payload={"cmd": "exit 1"})
        for _ in range(3):
            self.store.log("[任务 %d] 坏任务 → 失败: exit=1" % tid, task_id=tid, level="error")
        findings, _ = T.diagnose(self._ctx())
        r2 = [f for f in findings if f.rule == "R2" and f.task_id == tid]
        self.assertEqual(len(r2), 1, "连续 3 次失败应熔断")
        self.assertEqual(r2[0].fix["status"], "paused")

    def test_undo_file_records_prev(self):
        bad = f"echo hi >> {ROOT.parent}/chats/xxx/agent-console/data/u.txt"
        tid = self.store.add_task("u", schedule_type="interval", schedule="60",
                                  payload={"cmd": bad})
        findings, _ = T.diagnose(self._ctx())
        f = [x for x in findings if x.rule == "R1"][0]
        T.apply_fix(f, self.store)
        undo = json.loads((T.TRAIN_DIR / "undo.json").read_text())
        self.assertTrue(any(u["task_id"] == tid and u["field"] == "payload" for u in undo),
                        "回滚记录必须落在 undo.json")

    def test_dry_run_does_not_change(self):
        bad = f"echo hi >> {ROOT.parent}/chats/xxx/agent-console/data/d.txt"
        tid = self.store.add_task("d", schedule_type="interval", schedule="60",
                                  payload={"cmd": bad})
        before = self.store.get_task(tid).payload
        T.train(self.db, apply=False, cwd=str(ROOT), quiet=True)
        self.assertEqual(self.store.get_task(tid).payload, before, "演习模式不得改动")


if __name__ == "__main__":
    unittest.main(verbosity=2)

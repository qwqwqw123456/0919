"""核对教训账本基线：Pattern 至少 3 条、硬规则至少 3 条；漂移则退出码 1。"""
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
learn = (root / "LEARNINGS.md").read_text(encoding="utf-8")
rules = (root / "RULES.md").read_text(encoding="utf-8")
patterns = len(re.findall(r"^\| [a-z][a-z0-9-]+ \|", learn, re.M))
rule_count = len(re.findall(r"^\d+\. ", rules, re.M))
print(f"patterns={patterns} rules={rule_count}")
sys.exit(0 if patterns >= 3 and rule_count >= 3 else 1)

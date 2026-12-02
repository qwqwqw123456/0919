#!/usr/bin/env bash
# 改完即测：先跑与本轮改动相关的文件（秒级），全量留给提交前一次。
# 用法：scripts/quicktest.sh tests/test_fastpath.py tests/test_system_source.py
set -u
FILES=("$@")
if [ ${#FILES[@]} -eq 0 ]; then FILES=(tests); fi
timeout 120 .venv/bin/python -m pytest -q -p no:cacheprovider "${FILES[@]}"

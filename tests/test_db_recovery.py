from __future__ import annotations

import sqlite3

import pytest

from doubao_agent.core import db


def test_healthy_db_passes_check_and_is_reused(tmp_path):
    """健康库首次连接过 quick_check，缓存复用，数据可读回。"""
    path = tmp_path / "h.db"
    c1 = db.connect(path)
    c1.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v TEXT)")
    c1.execute("INSERT INTO t(v) VALUES ('a')")
    c1.commit()
    c1.close()

    c2 = db.connect(path)
    assert c2.execute("SELECT v FROM t").fetchone()[0] == "a"
    c2.close()


def test_corrupt_file_fails_fast_on_open(tmp_path):
    """损坏/畸形文件必须在打开时显式抛 DatabaseCorruptionError，不带病继续读写。"""
    path = tmp_path / "bad.db"
    path.write_bytes(b"X" * 4096)
    with pytest.raises(db.DatabaseCorruptionError):
        db.connect(path)


def test_backup_consistent_snapshot_matches_rows(tmp_path):
    """在线备份走 backup API 一致快照：副本可独立打开，行数与内容和源库一致。"""
    src = tmp_path / "src.db"
    c = db.connect(src)
    c.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v TEXT)")
    c.executemany("INSERT INTO t(v) VALUES (?)", [("x",), ("y",), ("z",)])
    c.commit()

    bkp = tmp_path / "backup" / "copy.db"
    db.backup_database(c, bkp)

    chk = sqlite3.connect(str(bkp))
    assert chk.execute("SELECT count(*) FROM t").fetchone()[0] == 3
    assert [r[0] for r in chk.execute("SELECT v FROM t ORDER BY v")] == ["x", "y", "z"]
    assert chk.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    chk.close()
    c.close()


def test_backup_refuses_same_path(tmp_path):
    """备份目标不能是源库本身（会把活跃库覆盖掉）。"""
    src = tmp_path / "same.db"
    c = db.connect(src)
    c.execute("CREATE TABLE t(id INTEGER PRIMARY KEY)")
    c.commit()
    with pytest.raises(ValueError):
        db.backup_database(c, src)
    c.close()

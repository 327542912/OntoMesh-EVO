"""D3-C 真实研究库只读护栏（不迁移、不写入、不创建 C 表）。"""
from __future__ import annotations

import sqlite3

from tests.d3_b_helpers import REAL_DB, REAL_DB_SHA256, sha256_file


def _snapshot():
    out = {}
    for p in (REAL_DB, REAL_DB.with_name(REAL_DB.name + "-wal"), REAL_DB.with_name(REAL_DB.name + "-shm")):
        out[str(p)] = (p.exists(), p.stat().st_size if p.exists() else None, sha256_file(p) if p.exists() else None)
    return out


def test_real_db_has_no_personal_task_tables_and_unchanged():
    assert REAL_DB.exists()
    before = _snapshot()
    assert sha256_file(REAL_DB) == REAL_DB_SHA256
    conn = sqlite3.connect(f"file:{REAL_DB}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 7
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "personal_tasks" not in tables and "personal_task_events" not in tables
        triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()}
        assert not any("personal_task" in t for t in triggers)
    finally:
        conn.close()
    assert _snapshot() == before
    assert sha256_file(REAL_DB) == REAL_DB_SHA256
"""D3 第二批 schema 分拆迁移测试（v9→v10→v11；临时库；失败回滚）。"""
from __future__ import annotations

import sqlite3

import pytest

import memory.database as database_mod
from memory.database import Database, SCHEMA_VERSION


def _table_names(path):
    conn = sqlite3.connect(path)
    try:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    finally:
        conn.close()


def test_v9_to_v11_temp_db_adds_b_then_c_and_preserves_rows(tmp_path):
    path = tmp_path / "v9.db"
    db = Database(path)
    db.init_schema()
    # 构造 v9 临时库：删除 B/C 表并回退版本，保留既有 knowledge 行
    conn = sqlite3.connect(path)
    try:
        for t in ("assistant_turns", "assistant_sessions", "personal_task_events", "personal_tasks"):
            conn.execute(f"DROP TABLE IF EXISTS {t}")
        conn.execute("INSERT INTO evidence(id,source_type,source_ref,created_at) VALUES('e_old','USER','ref','2026-01-01T00:00:00.000000Z')")
        conn.execute("PRAGMA user_version = 9")
        conn.commit()
    finally:
        conn.close()
    db2 = Database(path)
    db2.init_schema()
    assert db2.schema_version() == SCHEMA_VERSION == 11
    tables = _table_names(path)
    assert {"assistant_sessions", "assistant_turns", "personal_tasks", "personal_task_events"} <= tables
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM evidence WHERE id='e_old'").fetchone()[0] == 1
    finally:
        conn.close()


def test_v10_to_v11_preserves_existing_b_rows(tmp_path):
    path = tmp_path / "v10.db"
    db = Database(path)
    db.init_schema()
    from cognitive.session_store import SessionStore
    store = SessionStore(db)
    session = store.create_session("user:alice", "旧B会话")
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TABLE personal_task_events")
        conn.execute("DROP TABLE personal_tasks")
        conn.execute("PRAGMA user_version = 10")
        conn.commit()
    finally:
        conn.close()
    db2 = Database(path)
    db2.init_schema()
    assert db2.schema_version() == 11
    tables = _table_names(path)
    assert "personal_tasks" in tables and "personal_task_events" in tables
    got = SessionStore(db2).get_session(session.id, "user:alice")
    assert got is not None and got.title == "旧B会话"


def test_v11_migration_failure_rolls_back_without_partial_c_tables(tmp_path, monkeypatch):
    path = tmp_path / "fail_v10.db"
    db = Database(path)
    db.init_schema()
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TABLE personal_task_events")
        conn.execute("DROP TABLE personal_tasks")
        conn.execute("PRAGMA user_version = 10")
        conn.commit()
    finally:
        conn.close()
    bad = list(database_mod.SCHEMA_V11_STATEMENTS)
    bad.insert(1, "CREATE TABLE broken_partial(x INTEGER)")  # 成功执行后故意制造失败
    bad.append("THIS IS NOT SQL")
    monkeypatch.setattr(database_mod, "SCHEMA_V11_STATEMENTS", bad)
    db2 = Database(path)
    with pytest.raises(sqlite3.Error):
        db2.init_schema()
    assert db2.schema_version() == 10
    tables = _table_names(path)
    assert "personal_tasks" not in tables and "personal_task_events" not in tables
    assert "broken_partial" not in tables
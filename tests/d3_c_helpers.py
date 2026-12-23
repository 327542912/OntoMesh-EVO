"""D3-C 测试 helper（仅测试临时库）。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from tests.d3_b_helpers import table_dump


def init_v11_db(tmp_path: Path, name: str = "d3_c.db") -> Path:
    from memory.database import Database
    path = tmp_path / name
    db = Database(path)
    db.init_schema()
    return path


def new_task_store(path: Path, readonly: bool = False):
    from cognitive.personal_task_store import PersonalTaskStore
    from memory.database import Database
    db = Database(path, readonly=readonly)
    return PersonalTaskStore(db), db


def new_event_query(path: Path, key: bytes = b"k" * 32):
    from cognitive.personal_task_event_query import PersonalTaskEventQuery
    return PersonalTaskEventQuery(path, cursor_hmac_key=key)


def make_task(store, owner="user:alice", title="测试任务", **kwargs):
    return store.create_task(owner_id=owner, title=title, actor="user:alice", **kwargs)


def expect_task_error(code, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        actual = getattr(exc, "code", None) or getattr(exc, "error_code", None) or str(exc)
        assert code in str(actual), f"期望 {code}，实际 {type(exc).__name__}: {exc}"
        return exc
    raise AssertionError(f"期望抛出 {code}，但调用成功")


def task_counts(path: Path) -> dict[str, int]:
    conn = sqlite3.connect(path)
    try:
        out = {}
        for table in ("personal_tasks", "personal_task_events", "knowledge_nodes", "evidence", "learning_tasks"):
            try:
                out[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.Error:
                out[table] = 0
        return out
    finally:
        conn.close()


def task_row(path: Path, task_id: str):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        r = conn.execute("SELECT * FROM personal_tasks WHERE id=?", (task_id,)).fetchone()
        return dict(r) if r else None
    finally:
        conn.close()


def event_rows(path: Path, task_id: str):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM personal_task_events WHERE task_id=? ORDER BY id", (task_id,)
        ).fetchall()]
    finally:
        conn.close()


def install_abort(path: Path, table: str, event: str, name: str, condition: str = "1"):
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            f"CREATE TRIGGER IF NOT EXISTS {name} BEFORE {event} ON {table} "
            f"WHEN {condition} BEGIN SELECT RAISE(ABORT, 'INJECTED_{name}'); END;"
        )
        conn.commit()
    finally:
        conn.close()
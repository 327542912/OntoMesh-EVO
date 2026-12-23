"""M8.1 独立产品库隔离：仅产品表、可承载会话/任务、拒绝研究库与覆盖。"""
from __future__ import annotations
from pathlib import Path
import sqlite3
import pytest
from memory.product_database import (
    ProductDatabase, create_product_database, product_db_status,
    PRODUCT_FORMAT, PRODUCT_SCHEMA_VERSION, PRODUCT_TABLES,
)
from cognitive.session_store import SessionStore
from cognitive.personal_task_store import PersonalTaskStore


def test_product_db_is_isolated_and_supports_session_and_task(tmp_path):
    p = tmp_path / "product.db"
    res = create_product_database(p, research_db_path=tmp_path / "research.db")
    assert res["ok"] is True
    assert res["schema_version"] == PRODUCT_SCHEMA_VERSION
    assert set(res["tables"]) == set(PRODUCT_TABLES)
    assert res["forbidden_research_tables"] == []
    assert res["meta"]["format"] == PRODUCT_FORMAT
    db = ProductDatabase(p)
    sessions = SessionStore(db)
    s = sessions.create_session("user:qiu", "产品库测试")
    assert sessions.get_session(s.id, "user:qiu").title == "产品库测试"
    tasks = PersonalTaskStore(db)
    t = tasks.create_task(owner_id="user:qiu", title="独立库任务", actor="user:qiu", request_key="req_product_1")
    assert t.task.title == "独立库任务"
    got = tasks.get_task(t.task.id, "user:qiu")
    assert got is not None and got.title == "独立库任务"
    # 只读核验不改变文件
    before = p.read_bytes()
    assert product_db_status(p)["ok"] is True
    assert p.read_bytes() == before


def test_product_db_refuses_overwrite_and_research_db_path(tmp_path):
    research = tmp_path / "research.db"
    with pytest.raises(ValueError, match="不能与真实研究库相同"):
        create_product_database(research, research_db_path=research)
    p = tmp_path / "product.db"
    create_product_database(p)
    with pytest.raises(FileExistsError):
        create_product_database(p)


def test_product_db_has_no_research_tables(tmp_path):
    p = tmp_path / "product.db"
    create_product_database(p)
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "knowledge_nodes" not in names
        assert "knowledge_events" not in names
        assert "training_jobs" not in names
    finally:
        conn.close()

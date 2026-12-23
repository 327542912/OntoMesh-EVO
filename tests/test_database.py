import pytest

from core.types import NodeStatus, RelationStatus, TrainingSample
from memory.database import SCHEMA_VERSION

EXPECTED_TABLES = {
    "evidence", "knowledge_nodes", "knowledge_node_revisions", "knowledge_relations",
    "knowledge_events", "knowledge_proposals", "validation_records", "training_samples",
    "model_versions", "training_jobs", "evaluation_results", "feedback",
}


def test_schema_creates_all_tables(mem):
    with mem.db.connect() as conn:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    assert EXPECTED_TABLES <= tables
    assert mem.db.schema_version() == SCHEMA_VERSION
    assert mem.db.init_schema() is None  # 幂等


def test_update_node_rejects_unknown_field(mem):
    with pytest.raises(ValueError):
        mem.repo.update_node("kn_x", {"id": "hack"})


def test_training_sample_requires_source_ids(mem):
    with pytest.raises(ValueError):
        TrainingSample(id="ts_1", sample_type="fact_qa",
                       messages=[{"role": "user", "content": "q"}], source_ids=[])
    s = TrainingSample(id="ts_2", sample_type="fact_qa",
                       messages=[{"role": "user", "content": "q"}], source_ids=["kn_a"])
    mem.repo.insert_training_sample(s)
    assert [x.id for x in mem.repo.list_training_samples()] == ["ts_2"]


def test_foreign_keys_enforced(mem):
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        with mem.db.transaction() as conn:
            conn.execute(
                """INSERT INTO knowledge_node_revisions (node_id, version, change_type, snapshot,
                   reason, evidence_ids, actor, created_at) VALUES ('kn_missing', 1, 'REVISE', '{}', '', '[]', 't', 'now')"""
            )
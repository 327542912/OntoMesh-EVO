"""D3-A1：WriteUnit 显式单连接事务 + Repository/Manager 连接传递审计。

本文件只验证 D3-A1（地基）：
- ``Database.write_unit()`` 使用 isolation_level=None + BEGIN IMMEDIATE，异常完整回滚；
- 事务内禁止绕过活跃 WriteUnit 另开连接或嵌套 WriteUnit；
- Repository / NodeManager / RelationManager / StructureManager 的写入全部复用同一 conn；
- 通过 SQLite 触发器在实体、关系、校验、事件、提议终态写入点注入失败，核对事务前后快照。

不包含 D3-A2 的新审批 API、幂等键 schema 或工具授权（尚未实现）。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.types import (
    Evidence, KnowledgeEvent, KnowledgeNode, KnowledgeRelation, TrainingSample,
)
from memory.database import (
    ActiveWriteUnitError, Database, NestedWriteUnitError, WriteUnitError,
)
from memory.repository import utc_now

GOOD = dict(node_type="FACT", title="D3-A1 测试事实", content="用于连接传递审计的事实内容", confidence=0.85)
GOOD2 = dict(node_type="CONCEPT", title="D3-A1 第二节点", content="用于关系测试的第二节点", confidence=0.85)

SNAPSHOT_TABLES = (
    "evidence", "knowledge_nodes", "knowledge_node_revisions", "knowledge_relations",
    "knowledge_events", "knowledge_proposals", "validation_records", "training_samples",
    "datasets", "dataset_items", "sample_verifications",
)


def _snapshot(db: Database) -> dict[str, list[tuple]]:
    with db.cursor() as conn:
        return {
            t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()]
            for t in SNAPSHOT_TABLES
        }


def _count(db: Database, table: str) -> int:
    with db.cursor() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _count_all(db: Database) -> dict[str, int]:
    return {t: _count(db, t) for t in SNAPSHOT_TABLES}


def _raw_node(node_id: str, evidence_id: str, *, title: str = "A", content: str = "a") -> KnowledgeNode:
    now = utc_now()
    return KnowledgeNode(
        id=node_id, node_type="FACT", title=title, content=content, confidence=0.9,
        status="VALIDATED", version=1, lineage_id=node_id, evidence_ids=[evidence_id],
        tags=[], content_hash=f"hash_{node_id}", meta={}, created_at=now, updated_at=now,
    )


def _trigger(db: Database, ddl: str) -> None:
    with db.transaction() as conn:
        conn.execute(ddl)


def _trace_conn(db: Database, monkeypatch) -> list[str]:
    """在 WriteUnit 执行 BEGIN IMMEDIATE 之前挂上 SQLite trace。"""
    trace: list[str] = []
    original = db._connect_raw

    def traced(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(db, "_connect_raw", traced)
    return trace


# ---------------- 1. WriteUnit 基础契约 ----------------
def test_write_unit_uses_one_explicit_begin_immediate_and_commit(mem, monkeypatch):
    trace = _trace_conn(mem.db, monkeypatch)
    other = Database(mem.db.path)
    ev = Evidence(id="ev_wu_1", source_type="DOCUMENT", source_ref="doc://wu",
                  excerpt="x", created_at=utc_now())

    with mem.db.write_unit() as unit:
        assert isinstance(unit.conn, sqlite3.Connection)
        assert unit.conn.isolation_level is None
        assert unit.in_transaction is True
        mem.repo.add_evidence(ev, conn=unit.conn)
        # 同一路径的另一 Database 实例（不同执行上下文）不应看到未提交行。
        assert _count(other, "evidence") == 0

    assert mem.db.active_write_unit() is None
    assert _count(other, "evidence") == 1
    upper = [s.strip().upper() for s in trace]
    assert upper[0] == "BEGIN IMMEDIATE"
    assert sum(s.startswith("BEGIN") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 1
    assert sum(s.startswith("ROLLBACK") for s in upper) == 0
    with pytest.raises(WriteUnitError):
        _ = unit.conn


def test_write_unit_rolls_back_everything_on_exception(mem, monkeypatch):
    trace = _trace_conn(mem.db, monkeypatch)
    ev = Evidence(id="ev_wu_rb", source_type="DOCUMENT", source_ref="doc://rb", created_at=utc_now())
    before = _snapshot(mem.db)
    with pytest.raises(RuntimeError, match="injected"):
        with mem.db.write_unit() as unit:
            mem.repo.add_evidence(ev, conn=unit.conn)
            assert _count_with_conn(unit.conn, "evidence") == 1
            raise RuntimeError("injected")
    assert _snapshot(mem.db) == before
    assert mem.db.active_write_unit() is None
    upper = [s.strip().upper() for s in trace]
    assert sum(s.startswith("BEGIN IMMEDIATE") for s in upper) == 1
    assert sum(s.startswith("ROLLBACK") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 0


def _count_with_conn(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def test_active_write_unit_blocks_nested_unit_and_independent_connections(mem):
    ev = Evidence(id="ev_wu_guard", source_type="DOCUMENT", source_ref="doc://guard", created_at=utc_now())
    with mem.db.write_unit() as unit:
        with pytest.raises(NestedWriteUnitError):
            with mem.db.write_unit():
                pass
        with pytest.raises(ActiveWriteUnitError):
            mem.db.connect()
        with pytest.raises(ActiveWriteUnitError):
            with mem.db.cursor():
                pass
        with pytest.raises(ActiveWriteUnitError):
            with mem.db.transaction():
                pass
        # 旧的无 conn 写方法也不得偷偷开第二连接。
        with pytest.raises(NestedWriteUnitError):
            mem.repo.add_evidence(ev)
        # 显式传 conn 仍可继续使用同一事务。
        mem.repo.add_evidence(ev, conn=unit.conn)
    assert _count(mem.db, "evidence") == 1
    assert mem.db.active_write_unit() is None


def test_readonly_database_rejects_write_unit(tmp_path):
    db = Database(tmp_path / "ro.db")
    db.init_schema()
    ro = Database(db.path, readonly=True)
    with pytest.raises(WriteUnitError):
        with ro.write_unit():
            pass


# ---------------- 2. Repository 写方法全部接受同一 conn ----------------
def test_repository_all_write_methods_reuse_one_connection(mem):
    other = Database(mem.db.path)
    ev = Evidence(id="ev_all", source_type="DOCUMENT", source_ref="doc://all",
                  excerpt="all", license="internal", created_at=utc_now())
    n1 = _raw_node("kn_all_1", ev.id, title="A", content="a")
    n2 = _raw_node("kn_all_2", ev.id, title="B", content="b")
    rel = KnowledgeRelation(
        id="kr_all", source_id=n1.id, target_id=n2.id, relation_type="RELATED_TO",
        confidence=0.9, status="ACTIVE", evidence_ids=[ev.id], meta={},
        created_at=utc_now(), updated_at=utc_now(),
    )
    sample = TrainingSample(
        id="ts_all", sample_type="fact_qa",
        messages=[{"role": "user", "content": "q"}], source_ids=[n1.id],
        created_at=utc_now(),
    )

    with mem.db.write_unit() as unit:
        c = unit.conn
        mem.repo.add_evidence(ev, conn=c)
        mem.repo.insert_node(n1, conn=c)
        mem.repo.insert_node(n2, conn=c)
        mem.repo.update_node(n1.id, {"title": "A2", "updated_at": utc_now()}, conn=c)
        mem.repo.add_revision(n1.id, 1, "REVISE", n1.to_dict(), "r", [ev.id], "tester", conn=c)
        mem.repo.insert_relation(rel, conn=c)
        mem.repo.update_relation(rel.id, {"status": "SUSPENDED", "updated_at": utc_now()}, conn=c)
        mem.repo.apply_node_change(
            n1.id, {"status": "CANDIDATE", "updated_at": utc_now()},
            revision={"version": 1, "change_type": "TRANSITION", "snapshot": n1.to_dict(),
                      "reason": "in-tx", "evidence_ids": [], "actor": "tester"},
            relation_reason="node_status=CANDIDATE", conn=c,
        )
        mem.repo.add_event(KnowledgeEvent(
            id="evt_all", event_type="TEST_EVENT", actor="tester", target_type="node",
            target_id=n1.id, payload={"ok": True}, created_at=utc_now(),
        ), conn=c)
        mem.repo.insert_proposal("prop_all", "CREATE_NODE", GOOD, "tester", "PENDING", conn=c)
        mem.repo.set_proposal_status("prop_all", "APPLIED", conn=c)
        mem.repo.save_validation("node", n1.id, True, {"passed": True}, conn=c)
        mem.repo.insert_training_sample(sample, conn=c)
        mem.repo.update_sample_review(sample.id, "APPROVED", "HUMAN_APPROVED", conn=c)
        mem.repo.insert_dataset("ds_all", "d3-a1", "v0", "manifest", {"n": 1}, "note",
                                [(sample.id, "train", "g1")], conn=c)
        mem.repo.add_verification(sample.id, "EVIDENCE_CHECK", "tester", True,
                                  "claim", "basis", "detail", conn=c)

        # 未提交前，外部连接看不到任何一张表的写入。
        assert _count_all(other) == {t: 0 for t in SNAPSHOT_TABLES}

    after = _count_all(other)
    assert after["evidence"] == 1
    assert after["knowledge_nodes"] == 2
    assert after["knowledge_node_revisions"] == 2       # add_revision + apply_node_change revision
    assert after["knowledge_relations"] == 1
    assert after["knowledge_events"] == 1
    assert after["knowledge_proposals"] == 1
    assert after["validation_records"] == 1
    assert after["training_samples"] == 1
    assert after["datasets"] == 1 and after["dataset_items"] == 1
    assert after["sample_verifications"] == 1
    assert mem.repo.get_relation(rel.id).status == "SUSPENDED"


# ---------------- 3. Manager 公开写入口：单事务回滚 ----------------
def test_node_manager_public_writes_rollback_completely_on_event_failure(mem, ev):
    n = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    other = mem.nodes.create_node(**GOOD2, evidence_ids=[ev.id])
    rel = mem.relations.add_relation(n.id, other.id, "RELATED_TO", [ev.id])
    assert rel.status == "ACTIVE"

    # revise：事件失败 → 节点版本/状态、修订、校验、事件全部回滚
    _trigger(mem.db, """CREATE TRIGGER fail_node_revised BEFORE INSERT ON knowledge_events
                        WHEN NEW.event_type='NODE_REVISED'
                        BEGIN SELECT RAISE(ABORT,'boom revise'); END;""")
    before = _snapshot(mem.db)
    with pytest.raises(sqlite3.IntegrityError):
        mem.nodes.revise(n.id, {"content": "新内容"}, reason="测试注入失败")
    assert _snapshot(mem.db) == before
    assert mem.repo.get_node(n.id).version == 1
    _trigger(mem.db, "DROP TRIGGER fail_node_revised")

    # deprecate：事件失败 → 节点状态、修订、关系挂起、事件全部回滚
    _trigger(mem.db, """CREATE TRIGGER fail_node_deprecated BEFORE INSERT ON knowledge_events
                        WHEN NEW.event_type='NODE_DEPRECATED'
                        BEGIN SELECT RAISE(ABORT,'boom deprecate'); END;""")
    before = _snapshot(mem.db)
    with pytest.raises(sqlite3.IntegrityError):
        mem.nodes.deprecate(n.id, "测试注入失败")
    assert _snapshot(mem.db) == before
    assert mem.repo.get_node(n.id).status == "VALIDATED"
    assert mem.repo.get_relation(rel.id).status == "ACTIVE"
    _trigger(mem.db, "DROP TRIGGER fail_node_deprecated")

    # create_node：事件失败 → 节点/校验/事件全部回滚
    payload = {**GOOD, "title": "待注入失败节点", "content": "独立内容避免重复检测",
               "evidence_ids": [ev.id]}
    _trigger(mem.db, """CREATE TRIGGER fail_node_created BEFORE INSERT ON knowledge_events
                        WHEN NEW.event_type='NODE_CREATED'
                        BEGIN SELECT RAISE(ABORT,'boom created'); END;""")
    before = _snapshot(mem.db)
    with pytest.raises(sqlite3.IntegrityError):
        mem.nodes.create_node(**payload)
    assert _snapshot(mem.db) == before
    _trigger(mem.db, "DROP TRIGGER fail_node_created")


def test_validate_transition_single_transaction_rolls_back_on_event_failure(mem, ev):
    n = mem.nodes.create_node(**GOOD, evidence_ids=[])
    assert n.status == "CANDIDATE"
    _trigger(mem.db, """CREATE TRIGGER fail_node_validated BEFORE INSERT ON knowledge_events
                        WHEN NEW.event_type='NODE_VALIDATED'
                        BEGIN SELECT RAISE(ABORT,'boom validate'); END;""")
    # 补证据使校验能通过；用 revise 单独建立 REVISED 状态，再测 validate 失败回滚。
    mem.nodes.revise(n.id, {}, reason="补证据", evidence_ids=[ev.id], actor="user")
    before = _snapshot(mem.db)
    with pytest.raises(sqlite3.IntegrityError):
        mem.nodes.validate(n.id)
    # validate 内的状态晋级、校验记录与事件同事务回滚，节点仍为 REVISED。
    assert _snapshot(mem.db) == before
    assert mem.repo.get_node(n.id).status == "REVISED"


def test_relation_manager_write_rolls_back_on_event_failure(mem, ev):
    a = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    b = mem.nodes.create_node(**GOOD2, evidence_ids=[ev.id])
    _trigger(mem.db, """CREATE TRIGGER fail_relation_created BEFORE INSERT ON knowledge_events
                        WHEN NEW.event_type='RELATION_CREATED'
                        BEGIN SELECT RAISE(ABORT,'boom relation'); END;""")
    before = _snapshot(mem.db)
    with pytest.raises(sqlite3.IntegrityError):
        mem.relations.add_relation(a.id, b.id, "RELATED_TO", [ev.id])
    assert _snapshot(mem.db) == before


# ---------------- 4. StructureManager：完整链故障注入与快照 ----------------
@pytest.mark.parametrize(
    "kind,stage,trigger_ddl",
    [
        ("CREATE_NODE", "node_insert",
         "CREATE TRIGGER fail_x AFTER INSERT ON knowledge_nodes BEGIN SELECT RAISE(ABORT,'node'); END;"),
        ("CREATE_NODE", "validation_insert",
         "CREATE TRIGGER fail_x AFTER INSERT ON validation_records BEGIN SELECT RAISE(ABORT,'validation'); END;"),
        ("CREATE_NODE", "event_insert",
         "CREATE TRIGGER fail_x AFTER INSERT ON knowledge_events BEGIN SELECT RAISE(ABORT,'event'); END;"),
        ("CREATE_NODE", "proposal_terminal_update",
         "CREATE TRIGGER fail_x AFTER UPDATE ON knowledge_proposals BEGIN SELECT RAISE(ABORT,'proposal'); END;"),
        ("CREATE_RELATION", "relation_insert",
         "CREATE TRIGGER fail_x AFTER INSERT ON knowledge_relations BEGIN SELECT RAISE(ABORT,'relation'); END;"),
        ("CREATE_RELATION", "validation_insert",
         "CREATE TRIGGER fail_x AFTER INSERT ON validation_records BEGIN SELECT RAISE(ABORT,'validation'); END;"),
        ("CREATE_RELATION", "event_insert",
         "CREATE TRIGGER fail_x AFTER INSERT ON knowledge_events BEGIN SELECT RAISE(ABORT,'event'); END;"),
        ("CREATE_RELATION", "proposal_terminal_update",
         "CREATE TRIGGER fail_x AFTER UPDATE ON knowledge_proposals BEGIN SELECT RAISE(ABORT,'proposal'); END;"),
        ("REVISE_NODE", "revision_insert",
         "CREATE TRIGGER fail_x AFTER INSERT ON knowledge_node_revisions BEGIN SELECT RAISE(ABORT,'revision'); END;"),
        ("REVISE_NODE", "event_insert",
         "CREATE TRIGGER fail_x AFTER INSERT ON knowledge_events BEGIN SELECT RAISE(ABORT,'event'); END;"),
        ("REVISE_NODE", "proposal_terminal_update",
         "CREATE TRIGGER fail_x AFTER UPDATE ON knowledge_proposals BEGIN SELECT RAISE(ABORT,'proposal'); END;"),
    ],
)
def test_apply_structure_fault_injection_restores_full_snapshot(mem, ev, kind, stage, trigger_ddl):
    a = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    b = mem.nodes.create_node(**GOOD2, evidence_ids=[ev.id])
    if kind == "CREATE_NODE":
        payload = {**GOOD, "title": "注入失败的新节点", "content": "新节点独立正文",
                   "evidence_ids": [ev.id]}
        pid = mem.structure.propose_structure("CREATE_NODE", payload, "tester")
    elif kind == "REVISE_NODE":
        pid = mem.structure.propose_structure(
            "REVISE_NODE",
            {"node_id": a.id, "changes": {"content": "修订后的正文"}, "reason": "故障注入"},
            "tester",
        )
    else:
        pid = mem.structure.propose_structure(
            "CREATE_RELATION",
            {"source_id": a.id, "target_id": b.id, "relation_type": "RELATED_TO",
             "evidence_ids": [ev.id], "confidence": 0.9},
            "tester",
        )
    _trigger(mem.db, trigger_ddl)
    before = _snapshot(mem.db)
    with pytest.raises(sqlite3.IntegrityError):
        mem.structure.apply_structure(pid)
    assert _snapshot(mem.db) == before, f"{kind}/{stage} 失败后未完整回滚"
    assert mem.repo.get_proposal(pid)["status"] == "PENDING"
    assert mem.repo.get_node(a.id).version == 1
    assert mem.repo.list_relations() == [] if kind == "CREATE_RELATION" else True


def test_rejected_revise_atomic_on_proposal_update_failure(mem, ev):
    a = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    pid = mem.structure.propose_structure(
        "REVISE_NODE", {"node_id": a.id, "changes": {"title": ""}, "reason": "非法空标题"}, "tester")
    _trigger(mem.db, """CREATE TRIGGER fail_reject BEFORE UPDATE ON knowledge_proposals
                        BEGIN SELECT RAISE(ABORT,'reject write failed'); END;""")
    before = _snapshot(mem.db)
    with pytest.raises(sqlite3.IntegrityError):
        mem.structure.apply_structure(pid)
    # 拒绝路径的 validation_records 与 proposal 状态同事务回滚。
    assert _snapshot(mem.db) == before
    assert mem.repo.get_proposal(pid)["status"] == "PENDING"


def test_apply_structure_trace_exactly_one_begin_immediate_and_commit(mem, ev, monkeypatch):
    a = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    b = mem.nodes.create_node(**GOOD2, evidence_ids=[ev.id])
    pid = mem.structure.propose_structure(
        "CREATE_RELATION",
        {"source_id": a.id, "target_id": b.id, "relation_type": "RELATED_TO",
         "evidence_ids": [ev.id], "confidence": 0.9},
        "tester",
    )
    trace = _trace_conn(mem.db, monkeypatch)
    res = mem.structure.apply_structure(pid)
    assert res["status"] == "APPLIED" and res["relation_status"] == "ACTIVE"
    upper = [s.strip().upper() for s in trace]
    assert sum(s.startswith("BEGIN") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 1
    assert sum(s.startswith("ROLLBACK") for s in upper) == 0
    assert not any(s.startswith(("PRAGMA", "VACUUM", "CREATE", "DROP", "ALTER")) for s in upper)
    # 事务内不应有 executesscript（trace 中 BEGIN 前只有一条主事务开始）。
    assert upper[0] == "BEGIN IMMEDIATE"


def test_propose_structure_trace_single_write_unit(mem, monkeypatch):
    trace = _trace_conn(mem.db, monkeypatch)
    pid = mem.structure.propose_structure("CREATE_NODE", GOOD, "tester")
    assert mem.repo.get_proposal(pid)["status"] == "PENDING"
    upper = [s.strip().upper() for s in trace]
    assert sum(s.startswith("BEGIN IMMEDIATE") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 1
    assert sum(s.startswith("ROLLBACK") for s in upper) == 0


def test_apply_structure_second_call_rejects_with_zero_writes(mem, ev):
    from cognitive.structure_manager import ProposalError

    pid = mem.structure.propose_structure(
        "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "tester")
    first = mem.structure.apply_structure(pid)
    assert first["status"] == "APPLIED"
    before = _snapshot(mem.db)
    with pytest.raises(ProposalError):
        mem.structure.apply_structure(pid)
    assert _snapshot(mem.db) == before
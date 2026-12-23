"""M6-A4-INTEGRATION：AuditSink -> AuditQuery 跨模块轻量集成验收。"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from assistant.tools import ToolRegistry
from audit.audit_port import AuditPersistence, AuditQueryRequest, AuditSource
from cognitive.audit_query_adapter import AuditQueryAdapter
from cognitive.audit_sink_adapter import AuditSinkAdapter, AuditWriteError
from memory.database import Database

ROOT = Path(__file__).resolve().parent.parent
REAL_DB = ROOT / "data" / "ontomesh_evo.db"
REAL_SHA256 = "e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad"
REAL_IDS_SHA256 = "3bd2b2bfb1173f5ceafb6bba02e6e681fc12597d5238d3a70e5ac0cfadf7a83d"
REAL_DICT_SHA256 = "2969c399b39bbc643f1f672fc9660bac9c1071369dc22d7e0838ad783c32bea8"

TABLES = (
    "knowledge_events", "learning_task_events", "training_job_events",
    "model_version_events", "teacher_review_events",
)


def _db(tmp_path, name="a4_integration.db") -> Database:
    db = Database(tmp_path / name)
    db.init_schema()
    return db


def _count(db: Database, table: str) -> int:
    with db.cursor() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _make_event(source, source_event_id, *, event_type, actor, timestamp,
                target_type, target_id, details, raw_payload=None):
    from audit.audit_port import AuditEvent
    return AuditEvent(
        source=source, source_event_id=source_event_id, event_type=event_type,
        actor=actor, timestamp=timestamp, target_type=target_type, target_id=target_id,
        details=details, raw_payload=raw_payload or {},
    )


def _tool_event(source_event_id: str, entry: dict, *, event_type: str,
                missing_fields: tuple[str, ...]):
    from audit.audit_port import AuditEvent
    return AuditEvent(
        source=AuditSource.TOOL_AUDIT, source_event_id=source_event_id,
        event_type=event_type, details=entry, raw_payload=entry,
        missing_fields=missing_fields,
    )


# ---------------- 1. persisted write -> read consistency ----------------
def test_integration_write_then_read_consistency_all_five_persisted_sources(tmp_path):
    db = _db(tmp_path)
    q = AuditQueryAdapter(db)
    ts = "2026-12-22T10:00:00+00:00"

    cases = [
        dict(
            source=AuditSource.KNOWLEDGE, source_event_id="evt_int_k1",
            event_type="NODE_CREATED", actor="alice", timestamp=ts,
            target_type="node", target_id="kn_1",
            details={"status": "VALIDATED", "nested": {"n": 1, "中文": "保留"}},
        ),
        dict(
            source=AuditSource.LEARNING_TASK, source_event_id="1",
            event_type="CREATED", actor="planner",
            timestamp="2026-12-22T10:00:01+00:00",
            target_type="learning_task", target_id="lt_int_1",
            details={"detail": "task-detail"},
        ),
        dict(
            source=AuditSource.TRAINING_JOB, source_event_id="2",
            event_type="CREATED", actor="trainer",
            timestamp="2026-12-22T10:00:02+00:00",
            target_type="training_job", target_id="job_int_2",
            details={"detail": "job-detail"},
        ),
        dict(
            source=AuditSource.MODEL_VERSION, source_event_id="3",
            event_type="REGISTERED", actor="evaluator",
            timestamp="2026-12-22T10:00:03+00:00",
            target_type="model_version", target_id="mv_int_3",
            details={"detail": "model-detail"},
        ),
        dict(
            source=AuditSource.TEACHER_REVIEW, source_event_id="4",
            event_type="APPROVED", actor="reviewer",
            timestamp="2026-12-22T10:00:04+00:00",
            target_type="teacher_review_item", target_id="tr_int_4",
            details={"detail": "review-detail"},
        ),
    ]

    for case in cases:
        event = _make_event(**case)
        returned = AuditSinkAdapter(case["source"], db).record(event)
        assert returned == event.event_id

        loaded = q.get_event(returned)
        assert loaded is not None
        assert loaded.event_id == event.event_id
        assert loaded.source_event_id == case["source_event_id"]
        assert loaded.source == case["source"]
        assert loaded.event_type == case["event_type"]
        assert loaded.timestamp == case["timestamp"]
        assert loaded.actor == case["actor"]
        assert loaded.target_type == case["target_type"]
        assert loaded.target_id == case["target_id"]
        assert loaded.details == case["details"]
        assert loaded.persistence == AuditPersistence.PERSISTED

        # raw_payload 与既有表原行逐列一致（knowledge 的 payload 为完整对象）
        if case["source"] == AuditSource.KNOWLEDGE:
            expected_raw = {
                "id": case["source_event_id"], "event_type": case["event_type"],
                "actor": case["actor"], "target_type": case["target_type"],
                "target_id": case["target_id"], "payload": case["details"],
                "created_at": case["timestamp"],
            }
        else:
            id_col = {
                AuditSource.LEARNING_TASK: "task_id",
                AuditSource.TRAINING_JOB: "job_id",
                AuditSource.MODEL_VERSION: "model_version_id",
                AuditSource.TEACHER_REVIEW: "item_id",
            }[case["source"]]
            expected_raw = {
                "id": int(case["source_event_id"]), id_col: case["target_id"],
                "event_type": case["event_type"], "actor": case["actor"],
                "detail": case["details"]["detail"], "created_at": case["timestamp"],
            }
        assert loaded.raw_payload == expected_raw

    result = q.list_events(AuditQueryRequest(include_volatile=False, limit=20))
    assert len(result.events) == 5
    assert result.volatile_included is False
    assert {e.source for e in result.events} == {c["source"] for c in cases}
    assert all(_count(db, t) == 1 for t in TABLES)


# ---------------- 2. VOLATILE tool write -> snapshot query ----------------
def test_integration_volatile_tool_write_then_query_snapshot(tmp_path):
    db = _db(tmp_path)
    registry = ToolRegistry()
    sink = AuditSinkAdapter(AuditSource.TOOL_AUDIT, tool_registry=registry)
    entry = {"tool": "echo", "risk": "LOW", "approved": False, "trace_id": "int-trace-1"}
    event = _tool_event(
        "snapshot:manual:0", entry, event_type="TOOL_INVOKED",
        missing_fields=("source_event_id", "event_type"),
    )
    returned = sink.record(event)
    assert returned == "tool_audit:snapshot:manual:0"

    q = AuditQueryAdapter(db, tool_registry=registry)
    result = q.list_events(AuditQueryRequest(
        sources=(AuditSource.TOOL_AUDIT,), include_volatile=True, limit=10,
    ))
    assert len(result.events) == 1
    got = result.events[0]
    assert got.source == AuditSource.TOOL_AUDIT
    assert got.persistence == AuditPersistence.VOLATILE
    assert got.is_volatile and not got.is_persisted
    assert got.event_id != returned                 # 快照定位符 != 写入返回逻辑 ID
    assert got.event_id.startswith("tool_audit:snapshot:registry-")
    assert got.source_event_id.startswith("snapshot:registry-")
    assert got.actor == "" and got.timestamp == ""
    assert got.target_type == "" and got.target_id == ""
    for field_name in ("source_event_id", "actor", "timestamp", "target_type",
                       "target_id", "event_type"):
        assert field_name in got.missing_fields
    assert got.details == entry
    assert got.raw_payload == entry
    assert got.raw_payload is not entry
    assert result.sources_queried == (AuditSource.TOOL_AUDIT,)
    assert result.volatile_included is True

    # 排除 VOLATILE 时不返回工具事件，且声明本次查询范围不含 volatile。
    excluded = q.list_events(AuditQueryRequest(
        sources=(AuditSource.TOOL_AUDIT,), include_volatile=False, limit=10,
    ))
    assert excluded.events == ()
    assert excluded.sources_queried == ()
    assert excluded.volatile_included is False
    assert registry.audit_log == [entry]


# ---------------- 3. cross-source ordering / cursor / include_volatile ----------------
def test_integration_cross_source_sorting_cursor_and_include_volatile(tmp_path):
    db = _db(tmp_path)
    registry = ToolRegistry()
    tool_sink = AuditSinkAdapter(AuditSource.TOOL_AUDIT, tool_registry=registry)
    tool_sink.record(_tool_event(
        "snapshot:manual:0",
        {"tool": "echo", "risk": "LOW", "approved": False, "n": 1},
        event_type="TOOL_INVOKED",
        missing_fields=("source_event_id", "event_type"),
    ))
    tool_sink.record(_tool_event(
        "snapshot:manual:1",
        {"tool": "echo", "action": "APPROVAL_ISSUED", "args_fp": "fp1"},
        event_type="APPROVAL_ISSUED",
        missing_fields=("source_event_id",),
    ))

    persisted = [
        (AuditSource.KNOWLEDGE, "evt_int_a", "2026-12-22T10:00:00+00:00",
         "node", "kn_a", {"v": "k"}),
        (AuditSource.LEARNING_TASK, "1", "2026-12-22T10:00:01+00:00",
         "learning_task", "lt_a", {"detail": "lt"}),
        (AuditSource.TRAINING_JOB, "1", "2026-12-22T10:00:01+00:00",
         "training_job", "job_a", {"detail": "job"}),
        (AuditSource.MODEL_VERSION, "1", "2026-12-22T10:00:02+00:00",
         "model_version", "mv_a", {"detail": "mv"}),
        (AuditSource.TEACHER_REVIEW, "1", "2026-12-22T10:00:03+00:00",
         "teacher_review_item", "tr_a", {"detail": "tr"}),
    ]
    for source, eid, ts, tt, tid, details in persisted:
        ev = _make_event(
            source, eid, event_type="INT_EVENT", actor="tester", timestamp=ts,
            target_type=tt, target_id=tid, details=details,
        )
        AuditSinkAdapter(source, db).record(ev)

    q = AuditQueryAdapter(db, tool_registry=registry)
    full = q.list_events(AuditQueryRequest(limit=50))
    ids = [e.event_id for e in full.events]
    assert len(ids) == 7
    tool_ids = ids[:2]
    assert all(i.startswith("tool_audit:snapshot:registry-") for i in tool_ids)
    assert tool_ids[0].endswith(":0") and tool_ids[1].endswith(":1")
    assert ids[2:] == [
        "knowledge:evt_int_a",
        "learning_task:1",       # 同秒按 source.value 稳定排序：learning_task < training_job
        "training_job:1",
        "model_version:1",
        "teacher_review:1",
    ]
    assert "2026-12-22T10:00:01+00:00" == full.events[3].timestamp == full.events[4].timestamp
    assert full.sources_queried == tuple(AuditSource)
    assert full.volatile_included is True

    # 跨页游标：limit=1/2/3 都无重复、无遗漏、顺序一致，最后一页 next_cursor=None。
    for page_size in (1, 2, 3):
        cursor = None
        collected: list[str] = []
        page_count = 0
        while True:
            page = q.list_events(AuditQueryRequest(limit=page_size, cursor=cursor))
            page_count += 1
            collected.extend(e.event_id for e in page.events)
            if page.next_cursor is None:
                assert page.has_more is False
                break
            assert page.has_more is True
            cursor = page.next_cursor
            assert page_count < 20
        assert collected == ids
        assert len(collected) == len(set(collected)) == 7

    # include_volatile=False：只返回五个持久化来源，排序仍稳定。
    persistent_only = q.list_events(AuditQueryRequest(include_volatile=False, limit=50))
    assert [e.event_id for e in persistent_only.events] == ids[2:]
    assert persistent_only.volatile_included is False
    assert persistent_only.sources_queried == (
        AuditSource.KNOWLEDGE, AuditSource.LEARNING_TASK, AuditSource.TRAINING_JOB,
        AuditSource.MODEL_VERSION, AuditSource.TEACHER_REVIEW,
    )
    assert all(e.persistence == AuditPersistence.PERSISTED for e in persistent_only.events)

    # 时间范围查询：无时间工具事件被排除（不伪造时间），但仍如实报告查询范围含 volatile。
    ranged = q.list_events(AuditQueryRequest(
        since="2026-12-22T10:00:01+00:00",
        until="2026-12-22T10:00:03+00:00",
        include_volatile=True, limit=50,
    ))
    assert [e.event_id for e in ranged.events] == [
        "learning_task:1", "training_job:1", "model_version:1",
    ]
    assert ranged.sources_queried == tuple(AuditSource)
    assert ranged.volatile_included is True

    # 显式来源子集 + include_volatile=False：工具来源被剔除，不泄露。
    subset = q.list_events(AuditQueryRequest(
        sources=(AuditSource.TOOL_AUDIT, AuditSource.KNOWLEDGE),
        include_volatile=False, limit=50,
    ))
    assert [e.event_id for e in subset.events] == ["knowledge:evt_int_a"]
    assert subset.sources_queried == (AuditSource.KNOWLEDGE,)
    assert subset.volatile_included is False


# ---------------- 4. transaction failure isolation ----------------
def test_integration_transaction_rollback_isolation_and_knowledge_independent_tx(tmp_path):
    db = _db(tmp_path)
    with db.transaction() as conn:
        conn.execute("CREATE TABLE tx_probe (v TEXT NOT NULL)")

    q = AuditQueryAdapter(db)
    lt_sink = AuditSinkAdapter(AuditSource.LEARNING_TASK, db)
    lt_event = _make_event(
        AuditSource.LEARNING_TASK, "10", event_type="CREATED", actor="planner",
        timestamp="2026-12-22T11:00:00+00:00", target_type="learning_task",
        target_id="lt_tx", details={"detail": "same tx"},
    )

    # 调用方事务写入事件后回滚：业务探针与事件一起回滚，查询不可见。
    conn = db.connect()
    try:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO tx_probe (v) VALUES ('rolled-back')")
        assert lt_sink.record(lt_event, conn) == lt_event.event_id
        assert conn.execute("SELECT COUNT(*) FROM learning_task_events").fetchone()[0] == 1
        conn.rollback()
    finally:
        conn.close()
    assert _count(db, "tx_probe") == 0
    assert _count(db, "learning_task_events") == 0
    assert q.get_event(lt_event.event_id) is None

    # 调用方提交后查询可见。
    conn = db.connect()
    try:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO tx_probe (v) VALUES ('committed')")
        assert lt_sink.record(lt_event, conn) == lt_event.event_id
        conn.commit()
    finally:
        conn.close()
    assert _count(db, "tx_probe") == 1
    loaded = q.get_event(lt_event.event_id)
    assert loaded is not None and loaded.details == {"detail": "same tx"}

    # knowledge 独立事务：传入 conn 时明确拒绝且不触碰调用方事务；conn=None 时自行提交。
    ksink = AuditSinkAdapter(AuditSource.KNOWLEDGE, db)
    kevent = _make_event(
        AuditSource.KNOWLEDGE, "evt_tx_k", event_type="NODE_CREATED", actor="alice",
        timestamp="2026-12-22T11:00:01+00:00", target_type="node", target_id="kn_tx",
        details={"independent": True},
    )
    conn = db.connect()
    try:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO tx_probe (v) VALUES ('caller-tx')")
        # 即使通过外部 conn 调 knowledge sink 也不允许（拒绝且不触碰事务）。
        bad_event = _make_event(
            AuditSource.KNOWLEDGE, "evt_tx_k_rejected", event_type="NODE_CREATED",
            actor="alice", timestamp="2026-12-22T11:00:02+00:00",
            target_type="node", target_id="kn_tx", details={},
        )
        with pytest.raises(AuditWriteError):
            ksink.record(bad_event, conn=conn)
        assert conn.execute("SELECT COUNT(*) FROM knowledge_events WHERE id='evt_tx_k_rejected'").fetchone()[0] == 0
        # SQLite 同一时刻只允许一个写者，因此不在 caller 写事务仍持锁时并发写；
        # 先回滚 caller 事务，证明 knowledge 不依赖 caller 提交。
        conn.rollback()
    finally:
        conn.close()

    assert _count(db, "tx_probe") == 1    # 只剩先前已提交探针；caller-tx 被回滚
    assert ksink.record(kevent) == "knowledge:evt_tx_k"  # 独立事务自行提交
    kloaded = q.get_event("knowledge:evt_tx_k")
    assert kloaded is not None
    assert kloaded.details == {"independent": True}
    assert q.get_event("knowledge:evt_tx_k_rejected") is None
    assert _count(db, "knowledge_events") == 1
    assert _count(db, "learning_task_events") == 1


# ---------------- 5. real DB read-only regression (92 events) ----------------
def test_integration_real_research_db_readonly_matches_92_event_baseline():
    before = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    assert before == REAL_SHA256

    q = AuditQueryAdapter(REAL_DB)
    result = q.list_events(AuditQueryRequest(include_volatile=False, limit=200))
    assert len(result.events) == 92
    assert Counter(e.source.value for e in result.events) == Counter({
        "knowledge": 84, "learning_task": 6, "model_version": 2,
    })
    assert result.volatile_included is False
    assert result.sources_queried == (
        AuditSource.KNOWLEDGE, AuditSource.LEARNING_TASK, AuditSource.TRAINING_JOB,
        AuditSource.MODEL_VERSION, AuditSource.TEACHER_REVIEW,
    )
    assert result.next_cursor is None

    first = result.events[0]
    last = result.events[-1]
    assert first.event_id == "knowledge:evt_1188abf268d0"
    assert first.timestamp == "2026-12-21T23:34:20+00:00"
    assert last.event_id == "learning_task:6"
    assert last.timestamp == "2026-12-22T01:32:51+00:00"

    ids = [e.event_id for e in result.events]
    assert len(ids) == len(set(ids)) == 92
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == REAL_IDS_SHA256
    payload = json.dumps(
        [e.to_dict() for e in result.events],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    assert hashlib.sha256(payload.encode()).hexdigest() == REAL_DICT_SHA256
    assert "learning_task:1" in ids and "model_version:1" in ids  # 真实命名空间碰撞基线

    after = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    assert after == REAL_SHA256 == before
"""M6-A4.4：AuditSink 单源写入适配器验收测试（SQLite 故障注入 + 事务所有权 + 无损往返）。"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant.tools import ToolRegistry, ToolRisk
from audit.audit_port import AuditEvent, AuditPersistence, AuditQueryRequest, AuditSource
from cognitive.audit_query_adapter import AuditQueryAdapter
from cognitive.audit_sink_adapter import AuditSinkAdapter, AuditWriteError
from memory.database import Database

ROOT = Path(__file__).resolve().parent.parent
REAL_DB = ROOT / "data" / "ontomesh_evo.db"
REAL_SHA256 = "e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad"

TS = "2026-12-22T10:00:00+00:00"
DETAIL_CASES = (
    (AuditSource.LEARNING_TASK, "learning_task_events", "task_id", "learning_task", "lt_1"),
    (AuditSource.TRAINING_JOB, "training_job_events", "job_id", "training_job", "job_1"),
    (AuditSource.MODEL_VERSION, "model_version_events", "model_version_id", "model_version", "mv_1"),
    (AuditSource.TEACHER_REVIEW, "teacher_review_events", "item_id", "teacher_review_item", "tr_1"),
)
PERSISTED_EVENT_TABLES = ("knowledge_events",) + tuple(c[1] for c in DETAIL_CASES)
BUSINESS_TABLES = (
    "knowledge_nodes", "knowledge_relations", "evidence", "learning_tasks",
    "training_jobs", "model_versions", "teacher_review_items",
)


def _db(tmp_path, name="audit_a44.db") -> Database:
    db = Database(tmp_path / name)
    db.init_schema()
    return db


def _count(db: Database, table: str) -> int:
    with db.cursor() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _event(source: AuditSource, source_event_id: str, **kw) -> AuditEvent:
    defaults = {
        "event_type": "EVENT",
        "actor": "tester",
        "timestamp": TS,
        "target_type": "learning_task" if source == AuditSource.LEARNING_TASK else "",
        "target_id": "",
        "details": {},
        "raw_payload": {},
    }
    defaults.update(kw)
    if source in {c[0] for c in DETAIL_CASES}:
        canonical = next(c[3] for c in DETAIL_CASES if c[0] == source)
        if "target_type" not in kw:
            defaults["target_type"] = canonical
        if "target_id" not in kw:
            defaults["target_id"] = "target_1"
    return AuditEvent(source=source, source_event_id=source_event_id, **defaults)


def _sink(source: AuditSource, db: Database) -> AuditSinkAdapter:
    return AuditSinkAdapter(source, db)


def _add_probe_and_maybe_trigger(db: Database, table: str | None = None) -> None:
    with db.transaction() as conn:
        conn.execute("CREATE TABLE tx_probe (v TEXT NOT NULL)")
        if table:
            conn.execute(
                f"CREATE TRIGGER fail_{table} BEFORE INSERT ON {table} "
                f"BEGIN SELECT RAISE(ABORT, 'injected sink failure'); END"
            )


# ---------------- 1. properties / construction ----------------
def test_sink_properties_single_source_and_constructor_validation(tmp_path):
    db = _db(tmp_path)
    for source in AuditSource:
        if source == AuditSource.TOOL_AUDIT:
            sink = AuditSinkAdapter(source, tool_registry=ToolRegistry())
            assert sink.persistence == AuditPersistence.VOLATILE
        else:
            sink = AuditSinkAdapter(source.value, db=db)
            assert sink.source == source
            assert sink.persistence == AuditPersistence.PERSISTED
        assert sink.source == source

        with pytest.raises(AuditWriteError):
            sink.record(_event(AuditSource.KNOWLEDGE if source != AuditSource.KNOWLEDGE
                               else AuditSource.LEARNING_TASK, "cross_source"))

    with pytest.raises(ValueError):
        AuditSinkAdapter("not_a_source", db=db)
    with pytest.raises(TypeError):
        AuditSinkAdapter(AuditSource.KNOWLEDGE)
    with pytest.raises(TypeError):
        AuditSinkAdapter(AuditSource.TOOL_AUDIT)
    with pytest.raises(AuditWriteError):
        AuditSinkAdapter(AuditSource.TOOL_AUDIT, db=db, tool_registry=ToolRegistry())
    with pytest.raises(AuditWriteError):
        AuditSinkAdapter(AuditSource.KNOWLEDGE, db=Database(db.path, readonly=True))
    with pytest.raises(TypeError):
        AuditSinkAdapter(AuditSource.KNOWLEDGE, db=SimpleNamespace(no_db=True))
    with pytest.raises(TypeError):
        AuditSinkAdapter(AuditSource.KNOWLEDGE, db=db, tool_registry=[])


# ---------------- 2. knowledge independent transaction ----------------
def test_knowledge_sink_independent_tx_lossless_roundtrip_and_duplicate(tmp_path):
    db = _db(tmp_path)
    sink = _sink(AuditSource.KNOWLEDGE, db)
    details = {"status": "VALIDATED", "nested": {"items": [1, 2, 3], "中文": "值"}, "ok": True}
    raw = {
        "id": "evt_a44_k1", "event_type": "NODE_CREATED", "actor": "alice",
        "target_type": "node", "target_id": "kn_1", "payload": copy.deepcopy(details),
        "created_at": TS,
    }
    event = _event(
        AuditSource.KNOWLEDGE, "evt_a44_k1", event_type="NODE_CREATED", actor="alice",
        target_type="node", target_id="kn_1", details=details, raw_payload=raw,
    )
    assert sink.record(event) == "knowledge:evt_a44_k1"

    q = AuditQueryAdapter(db)
    loaded = q.get_event("knowledge:evt_a44_k1")
    assert loaded is not None
    assert loaded.event_id == event.event_id
    assert loaded.source_event_id == "evt_a44_k1"
    assert loaded.details == details
    assert loaded.raw_payload == raw
    assert loaded.persistence == AuditPersistence.PERSISTED

    # 无外部 conn：独立事务已提交，新连接立即可见；未写任何业务表或其他事件表。
    assert _count(db, "knowledge_events") == 1
    for table in PERSISTED_EVENT_TABLES[1:] + BUSINESS_TABLES:
        assert _count(db, table) == 0
    with db.cursor() as conn:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert not any("audit_events" in t or "unified_audit" in t for t in tables)

    # 不引入幂等：重复调用同一 event 直接触发主键冲突，行数保持 1。
    with pytest.raises(sqlite3.IntegrityError):
        sink.record(event)
    assert _count(db, "knowledge_events") == 1


def test_knowledge_sink_rejects_external_conn_without_touching_caller_tx(tmp_path):
    db = _db(tmp_path)
    _add_probe_and_maybe_trigger(db)
    sink = _sink(AuditSource.KNOWLEDGE, db)
    event = _event(AuditSource.KNOWLEDGE, "evt_no_conn", target_type="node", target_id="kn_1")

    conn = db.connect()
    try:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO tx_probe (v) VALUES ('caller')")
        trace: list[str] = []
        conn.set_trace_callback(trace.append)
        with pytest.raises(AuditWriteError, match="独立事件事务"):
            sink.record(event, conn=conn)
        assert trace == []          # sink 一条 SQL 都没有执行
        assert conn.execute("SELECT COUNT(*) FROM tx_probe").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM knowledge_events").fetchone()[0] == 0
        conn.rollback()
    finally:
        conn.close()
    assert _count(db, "knowledge_events") == 0


# ---------------- 3. four detail sinks round-trip ----------------
def test_four_detail_sinks_roundtrip_lossless_no_truncation_single_table(tmp_path):
    db = _db(tmp_path)
    q = AuditQueryAdapter(db)
    for source, table, id_col, canonical, target_id in DETAIL_CASES:
        sink = _sink(source, db)
        before_counts = {t: _count(db, t) for t in PERSISTED_EVENT_TABLES}
        detail = ("长文本-" + "x" * 1600 + "-末尾")  # 超过既有 _event 的 1000/500 截断阈值
        raw = {
            "id": 1, id_col: target_id, "event_type": "EVENT", "actor": "tester",
            "detail": detail, "created_at": TS,
        }
        event = _event(
            source, "1", event_type="EVENT", actor="tester", target_type=canonical,
            target_id=target_id, details={"detail": detail}, raw_payload=raw,
        )
        assert sink.record(event) == f"{source.value}:1"

        loaded = q.get_event(event.event_id)
        assert loaded is not None
        assert loaded.event_id == event.event_id
        assert loaded.source_event_id == "1"
        assert loaded.target_type == canonical
        assert loaded.target_id == target_id
        assert loaded.details == {"detail": detail}
        assert loaded.raw_payload == raw          # 全列无损往返、未截断
        assert loaded.persistence == AuditPersistence.PERSISTED

        # 单源写入：只让本表 +1；其他事件表与业务表不变。
        assert _count(db, table) == before_counts[table] + 1
        for other in PERSISTED_EVENT_TABLES:
            if other != table:
                assert _count(db, other) == before_counts[other]
        for business in BUSINESS_TABLES:
            assert _count(db, business) == 0

        # 不做幂等：重复 event_id 由 SQLite 主键显式拒绝，行数不增。
        with pytest.raises(sqlite3.IntegrityError):
            sink.record(event)
        assert _count(db, table) == 1


# ---------------- 4. caller conn: no commit/rollback; rollback removes event ----------------
@pytest.mark.parametrize("source,table,id_col,canonical,target_id", DETAIL_CASES)
def test_caller_conn_never_commits_or_rolls_back_and_caller_rollback_removes_event(
        tmp_path, source, table, id_col, canonical, target_id):
    db = _db(tmp_path, f"{source.value}.db")
    _add_probe_and_maybe_trigger(db)
    sink = _sink(source, db)
    event = _event(source, "1", target_type=canonical, target_id=target_id,
                   details={"detail": "with caller tx"})

    # 调用方 rollback：sink 不自行 commit/rollback，事件与业务行一并回滚。
    conn = db.connect()
    try:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO tx_probe (v) VALUES ('before')")
        trace: list[str] = []
        conn.set_trace_callback(trace.append)
        assert sink.record(event, conn) == event.event_id
        assert not any(s.strip().upper().startswith(("COMMIT", "ROLLBACK", "BEGIN"))
                       for s in trace)
        assert conn.execute("SELECT COUNT(*) FROM tx_probe").fetchone()[0] == 1
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 1
        conn.rollback()
    finally:
        conn.close()
    assert _count(db, "tx_probe") == 0
    assert _count(db, table) == 0

    # 调用方 commit：同事务事件与业务行一起提交；sink 自己仍没有 commit/rollback。
    conn = db.connect()
    try:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO tx_probe (v) VALUES ('commit')")
        trace = []
        conn.set_trace_callback(trace.append)
        event2 = _event(source, "2", target_type=canonical, target_id=target_id,
                        details={"detail": "committed by caller"})
        assert sink.record(event2, conn) == event2.event_id
        assert not any(s.strip().upper().startswith(("COMMIT", "ROLLBACK", "BEGIN"))
                       for s in trace)
        conn.commit()
    finally:
        conn.close()
    assert _count(db, "tx_probe") == 1
    assert _count(db, table) == 1


# ---------------- 5. fault injection ----------------
@pytest.mark.parametrize("source,table,id_col,canonical,target_id", DETAIL_CASES)
def test_fault_injection_on_caller_conn_propagates_and_does_not_rollback_caller(
        tmp_path, source, table, id_col, canonical, target_id):
    db = _db(tmp_path, f"fail_{source.value}.db")
    _add_probe_and_maybe_trigger(db, table)
    sink = _sink(source, db)
    event = _event(source, "3", target_type=canonical, target_id=target_id,
                   details={"detail": "will fail"})

    conn = db.connect()
    try:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO tx_probe (v) VALUES ('keep_until_caller_rolls_back')")
        trace: list[str] = []
        conn.set_trace_callback(trace.append)
        with pytest.raises(sqlite3.IntegrityError, match="injected sink failure"):
            sink.record(event, conn)
        assert not any(s.strip().upper().startswith(("COMMIT", "ROLLBACK", "BEGIN"))
                       for s in trace)
        # sink 没有回滚调用方事务：业务探针仍在，事件表无行；异常已向上传播。
        assert conn.execute("SELECT COUNT(*) FROM tx_probe").fetchone()[0] == 1
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        conn.rollback()
    finally:
        conn.close()
    assert _count(db, "tx_probe") == 0
    assert _count(db, table) == 0

    # 调用方用 db.transaction() 包住业务写入与 sink 时，异常触发整个事务回滚。
    with pytest.raises(sqlite3.IntegrityError, match="injected sink failure"):
        with db.transaction() as c:
            c.execute("INSERT INTO tx_probe (v) VALUES ('rolled_back')")
            sink.record(event, c)
    assert _count(db, "tx_probe") == 0
    assert _count(db, table) == 0


@pytest.mark.parametrize("source,table,id_col,canonical,target_id", DETAIL_CASES)
def test_fault_injection_without_conn_rolls_back_own_tx_and_propagates(
        tmp_path, source, table, id_col, canonical, target_id):
    db = _db(tmp_path, f"ownfail_{source.value}.db")
    _add_probe_and_maybe_trigger(db, table)
    sink = _sink(source, db)
    event = _event(source, "4", target_type=canonical, target_id=target_id,
                   details={"detail": "will fail own tx"})
    with pytest.raises(sqlite3.IntegrityError, match="injected sink failure"):
        sink.record(event)
    assert _count(db, table) == 0
    # 连接关闭且没有半提交/后台补写。
    assert _count(db, "tx_probe") == 0


def test_knowledge_fault_injection_rolls_back_own_tx_and_propagates(tmp_path):
    db = _db(tmp_path, "knowledge_fail.db")
    _add_probe_and_maybe_trigger(db, "knowledge_events")
    sink = _sink(AuditSource.KNOWLEDGE, db)
    event = _event(AuditSource.KNOWLEDGE, "evt_fail", target_type="node",
                   target_id="kn_1", details={"v": 1})
    with pytest.raises(sqlite3.IntegrityError, match="injected sink failure"):
        sink.record(event)
    assert _count(db, "knowledge_events") == 0
    # 无静默丢失/补写：仍然 0 行，异常已抛出。
    assert _count(db, "knowledge_events") == 0


# ---------------- 6. missing fields not fabricated ----------------
def test_missing_fields_not_fabricated_on_roundtrip(tmp_path):
    db = _db(tmp_path)
    q = AuditQueryAdapter(db)

    ksink = _sink(AuditSource.KNOWLEDGE, db)
    ke = _event(
        AuditSource.KNOWLEDGE, "evt_missing", event_type="UNKNOWN",
        actor="", timestamp="", target_type="", target_id="", details={},
    )
    assert ksink.record(ke) == "knowledge:evt_missing"
    loaded = q.get_event("knowledge:evt_missing")
    assert loaded is not None
    assert loaded.actor == ""
    assert loaded.timestamp == ""
    assert loaded.target_type == ""
    assert loaded.target_id == ""
    for field_name in ("actor", "timestamp", "target_type", "target_id"):
        assert field_name in loaded.missing_fields
    assert loaded.raw_payload["actor"] == ""
    assert loaded.raw_payload["created_at"] == ""
    assert loaded.raw_payload["payload"] == {}

    for idx, (source, table, id_col, canonical, _) in enumerate(DETAIL_CASES, start=10):
        sink = _sink(source, db)
        event = _event(
            source, str(idx), event_type="UNKNOWN", actor="", timestamp="",
            target_type=canonical, target_id="", details={"detail": ""},
        )
        assert sink.record(event) == f"{source.value}:{idx}"
        loaded = q.get_event(event.event_id)
        assert loaded is not None
        assert loaded.actor == ""
        assert loaded.timestamp == ""
        assert loaded.target_id == ""
        assert loaded.target_type == canonical  # 来源固定映射，不是为缺失 target_type 补值
        for field_name in ("actor", "timestamp", "target_id"):
            assert field_name in loaded.missing_fields
        assert "target_type" not in loaded.missing_fields
        assert loaded.raw_payload["actor"] == ""
        assert loaded.raw_payload["created_at"] == ""
        assert loaded.raw_payload[id_col] == ""


# ---------------- 7. tool audit VOLATILE memory only ----------------
def test_tool_sink_volatile_memory_only_and_snapshot_locator_distinction(tmp_path):
    db = _db(tmp_path, "tool_query.db")
    registry = ToolRegistry()
    registry.register("echo", "echo", ToolRisk.LOW, lambda **kw: kw)
    sink = AuditSinkAdapter(AuditSource.TOOL_AUDIT, tool_registry=registry)
    entry = {"tool": "echo", "risk": "LOW", "approved": False, "nested": {"n": [1, 2]}}
    event = AuditEvent(
        source=AuditSource.TOOL_AUDIT,
        source_event_id="snapshot:manual:0",
        event_type="TOOL_INVOKED",
        details=entry,
        raw_payload=copy.deepcopy(entry),
        missing_fields=("source_event_id", "event_type"),
    )
    returned = sink.record(event)
    assert returned == "tool_audit:snapshot:manual:0"
    assert len(registry.audit_log) == 1
    assert registry.audit_log[0] == entry
    assert registry.audit_log[0] is not entry
    assert registry.audit_log[0]["nested"] is not entry["nested"]  # 深拷贝追加

    # 查询仍按 ToolRegistry 快照定位符编号：与 record 返回的手动 locator 不同，
    # 明确不是持久事件 ID。
    q = AuditQueryAdapter(db, tool_registry=registry)
    result = q.list_events(AuditQueryRequest())
    assert len(result.events) == 1
    assert result.volatile_included is True
    got = result.events[0]
    assert got.persistence == AuditPersistence.VOLATILE
    assert got.event_id.startswith("tool_audit:snapshot:registry-")
    assert got.event_id != returned
    assert got.details == entry and got.raw_payload == entry
    assert "source_event_id" in got.missing_fields and "event_type" in got.missing_fields

    # 不接受 DB/conn；不产生数据库表或文件；重复调用每次追加（不做幂等）。
    with pytest.raises(AuditWriteError):
        sink.record(event, conn=object())
    assert len(registry.audit_log) == 1
    assert sink.record(event) == returned
    assert len(registry.audit_log) == 2

    # 非 invoke 日志有显式 action；原始类型可无损保存并查询。
    try:
        registry.issue_approval("echo")
    except ValueError:
        pass
    action_entry = {"tool": "echo", "action": "APPROVAL_ISSUED", "args_fp": "abc"}
    action_event = AuditEvent(
        source=AuditSource.TOOL_AUDIT, source_event_id="snapshot:manual:1",
        event_type="APPROVAL_ISSUED", details=action_entry,
        missing_fields=("source_event_id",),
    )
    assert sink.record(action_event) == "tool_audit:snapshot:manual:1"
    assert registry.audit_log[-1] == action_entry


def test_tool_sink_rejects_lossy_or_invalid_tool_events():
    log: list[dict] = []
    sink = AuditSinkAdapter(AuditSource.TOOL_AUDIT, tool_log=log)
    base = dict(
        source=AuditSource.TOOL_AUDIT, source_event_id="snapshot:manual:0",
        event_type="TOOL_INVOKED", details={"tool": "x", "risk": "LOW", "approved": False},
        missing_fields=("source_event_id", "event_type"),
    )
    sink.record(AuditEvent(**base))
    assert len(log) == 1

    bad_cases = [
        # 未声明 source_event_id 缺失
        dict(base, missing_fields=("event_type",)),
        # 日志不能保存 actor/timestamp/target
        dict(base, actor="user"),
        dict(base, timestamp=TS),
        dict(base, target_type="tool"),
        dict(base, target_id="x"),
        # details 与 raw_payload 不一致
        dict(base, raw_payload={"tool": "different", "risk": "LOW"}),
        # 空日志内容
        dict(base, details={}, raw_payload={}),
        # event_type 与日志映射不一致（raw 会读出 TOOL_INVOKED）
        dict(base, event_type="CUSTOM"),
        # 派生类型未声明 event_type 缺失
        dict(base, missing_fields=("source_event_id",)),
        # 无 action/无 invoke 形状：查询映射为 TOOL_EVENT_UNKNOWN
        dict(base, event_type="TOOL_INVOKED", details={"foo": "bar"},
             raw_payload={"foo": "bar"}),
    ]
    for bad in bad_cases:
        with pytest.raises(AuditWriteError):
            sink.record(AuditEvent(**bad))
    assert len(log) == 1


# ---------------- 8. validation rejection before write ----------------
def test_lossy_or_invalid_events_rejected_before_any_database_write(tmp_path):
    db = _db(tmp_path)
    k = _sink(AuditSource.KNOWLEDGE, db)
    d = _sink(AuditSource.LEARNING_TASK, db)

    bad_knowledge = [
        dict(event_type="X", timestamp="2026-12-22T10:00:00"),        # naive 时间
        dict(event_type="X", timestamp="not-a-time"),
        dict(event_type="X", details={"bad": {1, 2}}),                # 不可 JSON 序列化
        dict(event_type="X", raw_payload={"extra": 1}),               # 目标表无此列
        dict(event_type="X", raw_payload={"actor": "other"}),         # 与 DTO 不一致
        dict(event_type="X", raw_payload={"payload": {"different": True}}),
    ]
    for i, kw in enumerate(bad_knowledge):
        ev = _event(AuditSource.KNOWLEDGE, f"evt_bad_{i}",
                    target_type="node", target_id="n1", **kw)
        with pytest.raises(AuditWriteError):
            k.record(ev)

    bad_detail = [
        dict(source_event_id="01"), dict(source_event_id="0"),
        dict(source_event_id="abc"), dict(source_event_id="-1"),
        dict(target_type="wrong"),
        dict(details={"detail": "x", "extra": 1}),
        dict(details={"detail": 123}),
        dict(raw_payload={"extra": 1}),
        dict(raw_payload={"actor": "other"}),
        dict(raw_payload={"id": "1"}),
        dict(timestamp="bad-time"),
    ]
    for i, kw in enumerate(bad_detail):
        base = dict(source=AuditSource.LEARNING_TASK, source_event_id=str(100 + i),
                    event_type="EVENT", actor="a", timestamp=TS,
                    target_type="learning_task", target_id="lt_1",
                    details={"detail": "ok"})
        base.update(kw)
        with pytest.raises(AuditWriteError):
            d.record(AuditEvent(**base))

    for table in PERSISTED_EVENT_TABLES:
        assert _count(db, table) == 0


# ---------------- 9. schema / readonly boundary ----------------
def test_no_schema_initialization_and_readonly_database_rejected(tmp_path):
    empty = Database(tmp_path / "empty_a44.db")
    sink = _sink(AuditSource.LEARNING_TASK, empty)
    ev = _event(AuditSource.LEARNING_TASK, "1", target_type="learning_task",
                target_id="lt_1", details={"detail": "x"})
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        sink.record(ev)
    with empty.cursor() as conn:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    assert tables == []  # 只抛异常，不建 schema/事件表

    db = _db(tmp_path, "readonly_a44.db")
    with pytest.raises(AuditWriteError, match="只读"):
        AuditSinkAdapter(AuditSource.KNOWLEDGE, Database(db.path, readonly=True))
    with pytest.raises(AuditWriteError, match="只读"):
        AuditSinkAdapter(AuditSource.KNOWLEDGE, SimpleNamespace(db=Database(db.path, readonly=True)))

    # 带 .db.path 的既有对象可适配；写入仍落在它原有的 db 上。
    repo_like = SimpleNamespace(db=db)
    wrapper = AuditSinkAdapter(AuditSource.KNOWLEDGE, repo_like)
    kev = _event(AuditSource.KNOWLEDGE, "evt_wrapper", target_type="node", target_id="n1")
    assert wrapper.record(kev) == "knowledge:evt_wrapper"
    assert _count(db, "knowledge_events") == 1


# ---------------- 10. dependency / write boundary / real DB ----------------
def test_dependency_write_boundary_and_real_research_db_unchanged():
    before = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    assert before == REAL_SHA256

    source_path = ROOT / "cognitive" / "audit_sink_adapter.py"
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    assert "memory.database" in imports
    for forbidden in ("memory.repository", "assistant", "learning", "training", "sqlite3"):
        assert all(not imp.startswith(forbidden) for imp in imports)

    upper = source.upper()
    assert "UPDATE " not in upper and "DELETE " not in upper
    assert "INIT_SCHEMA" not in source and "CREATE TABLE" not in upper
    assert "RESET(" not in source
    assert "INSERT INTO KNOWLEDGE_EVENTS" in upper
    assert "INSERT INTO {TABLE}" in upper
    assert "COMMIT(" not in source and "ROLLBACK(" not in source

    after = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    assert after == REAL_SHA256 == before
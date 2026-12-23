"""M6-A4.3：AuditQuery 只读查询适配器验收测试（临时库 + 真实库只读校验）。"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from audit.audit_port import (
    AuditCursor,
    AuditEvent,
    AuditPersistence,
    AuditQueryRequest,
    AuditQueryResult,
    AuditSource,
    AuditTimestampError,
)
from cognitive.audit_query_adapter import AuditQueryAdapter
from memory.database import Database

ROOT = Path(__file__).resolve().parent.parent
REAL_DB = ROOT / "data" / "ontomesh_evo.db"


def _db(tmp_path, name="audit.db") -> Database:
    db = Database(tmp_path / name)
    db.init_schema()
    return db


def _seed_all(db: Database) -> None:
    with db.transaction() as conn:
        conn.executemany(
            "INSERT INTO knowledge_events (id, event_type, actor, target_type, target_id, payload, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            [
                ("evt_k1", "NODE_CREATED", "alice", "node", "kn_1",
                 json.dumps({"validation_passed": True, "status": "VALIDATED"}), "2026-01-01T00:00:00+00:00"),
                ("evt_k2", "RELATION_CREATED", "bob", "relation", "kr_1",
                 json.dumps({"status": "ACTIVE"}), "2026-01-01T00:00:03+00:00"),
            ],
        )
        conn.execute(
            "INSERT INTO learning_task_events (task_id,event_type,actor,detail,created_at) VALUES (?,?,?,?,?)",
            ("lt_1", "CREATED", "alice", "d1", "2026-01-01T00:00:01+00:00"),
        )
        conn.execute(
            "INSERT INTO learning_task_events (task_id,event_type,actor,detail,created_at) VALUES (?,?,?,?,?)",
            ("lt_2", "CLAIMED", "", "", "2026-01-01T00:00:04+00:00"),
        )
        conn.execute(
            "INSERT INTO training_job_events (job_id,event_type,actor,detail,created_at) VALUES (?,?,?,?,?)",
            ("job_1", "CREATED", "runner", "run", "2026-01-01T00:00:02+00:00"),
        )
        conn.execute(
            "INSERT INTO model_version_events (model_version_id,event_type,actor,detail,created_at) "
            "VALUES (?,?,?,?,?)",
            ("mv_1", "REGISTERED", "user", "reg", "2026-01-01T00:00:02+00:00"),
        )
        conn.execute(
            "INSERT INTO model_version_events (model_version_id,event_type,actor,detail,created_at) "
            "VALUES (?,?,?,?,?)",
            ("mv_2", "EVALUATED", "evaluator", "eval", "2026-01-01T00:00:05+00:00"),
        )
        conn.execute(
            "INSERT INTO teacher_review_events (item_id,event_type,actor,detail,created_at) "
            "VALUES (?,?,?,?,?)",
            ("tr_1", "APPROVED", "reviewer", "ok", "2026-01-01T00:00:05+00:00"),
        )


def _ids(result: AuditQueryResult) -> list[str]:
    return [e.event_id for e in result.events]


def test_cross_five_tables_merge_mapping_and_namespaced_ids(tmp_path):
    db = _db(tmp_path); _seed_all(db)
    adapter = AuditQueryAdapter(Database(db.path, readonly=True))
    assert all(hasattr(adapter, name) for name in (
        "list_events", "get_event", "list_by_actor", "list_by_target", "list_by_source"))
    result = adapter.list_events(AuditQueryRequest(include_volatile=False, limit=100))
    assert result.sources_queried == (
        AuditSource.KNOWLEDGE, AuditSource.LEARNING_TASK, AuditSource.TRAINING_JOB,
        AuditSource.MODEL_VERSION, AuditSource.TEACHER_REVIEW,
    )
    assert result.volatile_included is False
    assert _ids(result) == [
        "knowledge:evt_k1", "learning_task:1",
        "model_version:1", "training_job:1",
        "knowledge:evt_k2", "learning_task:2",
        "model_version:2", "teacher_review:1",
    ]
    # 相同原始 ID 在不同 source 下不冲突
    same_raw = [e for e in result.events if e.source_event_id == "1"]
    assert {e.event_id for e in same_raw} == {
        "learning_task:1", "training_job:1", "model_version:1", "teacher_review:1",
    }
    assert len({e.event_id for e in result.events}) == len(result.events) == 8
    by_id = {e.event_id: e for e in result.events}

    k = by_id["knowledge:evt_k1"]
    assert k.source == AuditSource.KNOWLEDGE and k.target_type == "node" and k.target_id == "kn_1"
    assert k.details == {"validation_passed": True, "status": "VALIDATED"}
    assert k.raw_payload["payload"] == k.details
    assert k.raw_payload["id"] == "evt_k1" and k.raw_payload["actor"] == "alice"
    assert k.persistence == AuditPersistence.PERSISTED

    lt = by_id["learning_task:1"]
    assert lt.target_type == "learning_task" and lt.target_id == "lt_1"
    assert lt.details == {"detail": "d1"} and lt.raw_payload["task_id"] == "lt_1"
    assert lt.raw_payload["id"] == 1
    job = by_id["training_job:1"]
    assert job.target_type == "training_job" and job.target_id == "job_1"
    assert job.details == {"detail": "run"}
    mv = by_id["model_version:1"]
    assert mv.target_type == "model_version" and mv.target_id == "mv_1"
    tr = by_id["teacher_review:1"]
    assert tr.target_type == "teacher_review_item" and tr.target_id == "tr_1"
    assert tr.details == {"detail": "ok"}
    # 空 actor 保持为空且显式缺失，不补 system
    lt2 = by_id["learning_task:2"]
    assert lt2.actor == "" and "actor" in lt2.missing_fields
    assert lt2.target_type == "learning_task" and lt2.target_id == "lt_2"


def test_pagination_full_sort_key_no_duplicates_or_misses(tmp_path):
    db = _db(tmp_path); _seed_all(db)
    adapter = AuditQueryAdapter(db)
    full = adapter.list_events(AuditQueryRequest(include_volatile=False, limit=100))
    expected = _ids(full)
    for limit in (1, 2, 3):
        collected: list[str] = []
        cursor = None
        pages = 0
        while True:
            res = adapter.list_events(AuditQueryRequest(
                include_volatile=False, limit=limit, cursor=cursor))
            pages += 1
            assert len(res.events) <= limit
            collected.extend(_ids(res))
            if res.next_cursor is None:
                assert len(res.events) < limit or len(collected) == len(expected)
                break
            assert res.events and res.next_cursor == AuditCursor.from_event(res.events[-1])
            cursor = res.next_cursor
            assert pages < 20
        assert collected == expected
        assert len(collected) == len(set(collected)) == 8
    # 同秒 model_version:1 与 training_job:1 在 limit=1 时也不重复/遗漏
    page1 = adapter.list_events(AuditQueryRequest(include_volatile=False, limit=3))
    page2 = adapter.list_events(AuditQueryRequest(
        include_volatile=False, limit=3, cursor=page1.next_cursor))
    assert page1.events[-1].event_id == "model_version:1"
    assert page2.events[0].event_id == "training_job:1"
    assert not (set(_ids(page1)) & set(_ids(page2)))


def test_time_range_half_open_and_mixed_utc_formats(tmp_path):
    db = _db(tmp_path); _seed_all(db)
    adapter = AuditQueryAdapter(db)
    base = adapter.list_events(AuditQueryRequest(
        include_volatile=False, limit=100,
        since="2026-01-01T00:00:01+00:00", until="2026-01-01T00:00:03+00:00"))
    assert _ids(base) == ["learning_task:1", "model_version:1", "training_job:1"]
    # 不同偏移写法、Z 结尾、同一真实 UTC 边界；不能按字典序比较
    mixed = adapter.list_events(AuditQueryRequest(
        include_volatile=False, limit=100,
        since="2026-01-01T08:00:01+08:00", until="2026-01-01T00:00:03Z"))
    assert _ids(mixed) == _ids(base)
    # 相等区间边界 [t, t) 为空；混合写法仍应被 DTO 接受
    equal = AuditQueryRequest(
        since="2026-01-01T08:00:00+08:00", until="2026-01-01T00:00:00Z")
    assert adapter.list_events(equal).events == ()

    # 事件原始时间字符串保留；跨格式同秒按规范 UTC + 来源 + ID 排序
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_zone", "ZONE_TEST", "alice", "node", "kn_z", "{}", "2026-01-01T08:00:06+08:00"),
        )
        conn.execute(
            "INSERT INTO model_version_events (model_version_id,event_type,actor,detail,created_at) "
            "VALUES (?,?,?,?,?)",
            ("mv_z", "REGISTERED", "user", "reg", "2026-01-01T00:00:06Z"),
        )
    res = adapter.list_events(AuditQueryRequest(
        include_volatile=False, limit=100,
        since="2026-01-01T00:00:06+00:00", until="2026-01-01T00:00:07+00:00"))
    assert [e.event_id for e in res.events] == ["knowledge:evt_zone", "model_version:3"]
    assert res.events[0].timestamp == "2026-01-01T08:00:06+08:00"
    assert res.events[1].timestamp == "2026-01-01T00:00:06Z"


def test_invalid_timestamp_is_explicit_error_not_silently_excluded(tmp_path):
    db = _db(tmp_path)
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_ok", "OK", "alice", "node", "kn_1", "{}", "2026-01-01T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_bad", "BAD", "alice", "node", "kn_bad", "{}", "not-a-timestamp"),
        )
        conn.execute(
            "INSERT INTO model_version_events (model_version_id,event_type,actor,detail,created_at) "
            "VALUES (?,?,?,?,?)",
            ("mv_1", "REGISTERED", "user", "reg", "2026-01-01T00:00:00+00:00"),
        )
    adapter = AuditQueryAdapter(db)
    with pytest.raises(AuditTimestampError) as exc1:
        adapter.list_events(AuditQueryRequest(include_volatile=False))
    assert "knowledge:evt_bad" in str(exc1.value)
    with pytest.raises(AuditTimestampError):
        adapter.list_events(AuditQueryRequest(
            include_volatile=False, since="2025-01-01T00:00:00+00:00"))
    # 只查其他来源时不会被坏行拖垮；不静默跳过后仍能查到正常行
    only_mv = adapter.list_events(AuditQueryRequest(
        sources=(AuditSource.MODEL_VERSION,), include_volatile=False))
    assert _ids(only_mv) == ["model_version:1"]
    # 查 knowledge 时即使带时间范围也必须显式报告坏时间，而不是静默跳过坏行
    with pytest.raises(AuditTimestampError):
        adapter.list_events(AuditQueryRequest(
            sources=(AuditSource.KNOWLEDGE,), include_volatile=False,
            since="2025-12-31T00:00:00+00:00", until="2026-01-01T00:00:01+00:00"))
    good = adapter.list_events(AuditQueryRequest(
        sources=(AuditSource.MODEL_VERSION,), include_volatile=False,
        since="2025-12-31T00:00:00+00:00", until="2026-01-01T00:00:01+00:00"))
    assert _ids(good) == ["model_version:1"]
    with pytest.raises(AuditTimestampError):
        AuditQueryRequest(since="not-a-timestamp")
    with pytest.raises(AuditTimestampError):
        adapter.list_events(AuditQueryRequest(
            include_volatile=False, cursor=AuditCursor("bad-time", AuditSource.KNOWLEDGE, "evt_ok")))


def test_volatile_tool_snapshot_missing_fields_and_exclusion(tmp_path):
    db = _db(tmp_path)

    class Registry:
        def __init__(self):
            self.audit_log = [
                {"tool": "deprecate", "action": "APPROVAL_ISSUED", "args_fp": "fp1"},
                {"tool": "deprecate", "risk": "HIGH", "approved": True},
                "not-a-dict",
            ]

    registry = Registry()
    adapter = AuditQueryAdapter(db, registry, snapshot_scope="test")
    result = adapter.list_events(AuditQueryRequest(limit=100))
    assert result.volatile_included is True
    assert AuditSource.TOOL_AUDIT in result.sources_queried
    assert [e.event_id for e in result.events] == [
        "tool_audit:snapshot:test:0",
        "tool_audit:snapshot:test:1",
        "tool_audit:snapshot:test:2",
    ]
    e0, e1, e2 = result.events
    assert e0.persistence == AuditPersistence.VOLATILE and e0.is_volatile
    assert e0.event_type == "APPROVAL_ISSUED"
    assert e0.actor == "" and e0.timestamp == "" and e0.target_type == "" and e0.target_id == ""
    assert {"source_event_id", "actor", "timestamp", "target_type", "target_id"} <= set(e0.missing_fields)
    assert e0.details == {"tool": "deprecate", "action": "APPROVAL_ISSUED", "args_fp": "fp1"}
    assert e0.raw_payload == e0.details and e0.raw_payload is not e0.details
    assert e1.event_type == "TOOL_INVOKED" and "event_type" in e1.missing_fields
    assert e1.raw_payload == {"tool": "deprecate", "risk": "HIGH", "approved": True}
    assert e2.raw_payload == {"value": "not-a-dict"} and e2.event_type == "TOOL_EVENT_UNKNOWN"
    assert "event_type" in e2.missing_fields

    # 排除 VOLATILE
    no_vol = adapter.list_events(AuditQueryRequest(include_volatile=False))
    assert no_vol.events == () and no_vol.volatile_included is False
    assert AuditSource.TOOL_AUDIT not in no_vol.sources_queried
    # 指定时间范围时，无时间的工具日志不能被判定，排除而不伪造时间
    ranged = adapter.list_events(AuditQueryRequest(
        include_volatile=True, since="2025-01-01T00:00:00+00:00"))
    assert ranged.events == () and ranged.volatile_included is True

    # 新请求看到新日志；旧结果不受后续原地修改影响
    registry.audit_log[0]["action"] = "MUTATED"
    registry.audit_log.append({"tool": "x", "action": "LATER"})
    again = adapter.list_events(AuditQueryRequest(limit=100))
    assert len(again.events) == 4
    assert again.events[0].event_type == "MUTATED"
    assert e0.event_type == "APPROVAL_ISSUED"  # 旧快照/旧结果未被影响
    assert again.events[-1].source_event_id == "snapshot:test:3"
    got = adapter.get_event("tool_audit:snapshot:test:1")
    assert got is not None and got.event_id == "tool_audit:snapshot:test:1"
    assert adapter.get_event("tool_audit:snapshot:test:99") is None


def test_get_event_namespaced_lookup_unknown_and_invalid(tmp_path):
    db = _db(tmp_path); _seed_all(db)
    adapter = AuditQueryAdapter(db)
    for eid, source in [
        ("knowledge:evt_k1", AuditSource.KNOWLEDGE),
        ("learning_task:1", AuditSource.LEARNING_TASK),
        ("training_job:1", AuditSource.TRAINING_JOB),
        ("model_version:1", AuditSource.MODEL_VERSION),
        ("teacher_review:1", AuditSource.TEACHER_REVIEW),
    ]:
        ev = adapter.get_event(eid)
        assert isinstance(ev, AuditEvent) and ev.event_id == eid and ev.source == source
    assert adapter.get_event("learning_task:1").target_id == "lt_1"
    assert adapter.get_event("model_version:1").target_id == "mv_1"
    for unknown in ("knowledge:evt_missing", "learning_task:999", "unknown:1",
                    "not-an-event-id", "knowledge:", "tool_audit:snapshot:test:0"):
        assert adapter.get_event(unknown) is None
    with pytest.raises(TypeError):
        adapter.get_event(None)  # type: ignore[arg-type]


def test_convenience_filters_merge_are_logical_and(tmp_path):
    db = _db(tmp_path); _seed_all(db)
    adapter = AuditQueryAdapter(db)
    alice = adapter.list_by_actor("alice")
    assert set(_ids(alice)) == {"knowledge:evt_k1", "learning_task:1"}
    empty_actor = adapter.list_by_actor("")
    assert _ids(empty_actor) == ["learning_task:2"]
    lt = adapter.list_by_source(AuditSource.LEARNING_TASK)
    assert _ids(lt) == ["learning_task:1", "learning_task:2"]
    assert lt.sources_queried == (AuditSource.LEARNING_TASK,)
    mv = adapter.list_by_target("model_version", "mv_1")
    assert _ids(mv) == ["model_version:1"]
    # request 与专用参数冲突 => AND 语义为空
    assert adapter.list_by_actor(
        "bob", AuditQueryRequest(include_volatile=False, actor="alice")).events == ()
    assert adapter.list_by_target(
        "node", "kn_1", AuditQueryRequest(target_type="relation")).events == ()
    assert adapter.list_by_source(
        AuditSource.KNOWLEDGE,
        AuditQueryRequest(sources=(AuditSource.MODEL_VERSION,))).events == ()
    tool_only = adapter.list_by_source(AuditSource.TOOL_AUDIT)
    assert tool_only.events == () and tool_only.sources_queried == (AuditSource.TOOL_AUDIT,)
    assert tool_only.volatile_included is True
    no_tool = adapter.list_events(AuditQueryRequest(sources=(AuditSource.TOOL_AUDIT,),
                                                    include_volatile=False))
    assert no_tool.events == () and no_tool.sources_queried == () and not no_tool.volatile_included


def test_empty_database_all_sources_return_explicit_empty_results(tmp_path):
    db = _db(tmp_path)
    adapter = AuditQueryAdapter(db)
    all_res = adapter.list_events(AuditQueryRequest())
    assert all_res.events == () and all_res.next_cursor is None and all_res.is_empty
    assert all_res.sources_queried == tuple(AuditSource)
    assert all_res.volatile_included is True
    persisted = adapter.list_events(AuditQueryRequest(include_volatile=False))
    assert persisted.events == () and len(persisted.sources_queried) == 5
    assert persisted.volatile_included is False
    for source in AuditSource:
        one = adapter.list_by_source(source)
        assert one.events == () and one.next_cursor is None
        assert one.sources_queried in ((source,), ())  # tool_audit with default includes it


def test_abnormal_fields_do_not_break_other_rows_or_sources(tmp_path):
    db = _db(tmp_path)
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_bad_json", "NODE_CREATED", "", "", "", "not-json", "2026-01-01T00:00:00+00:00"),
        )
        conn.execute(
            "INSERT INTO teacher_review_events (item_id,event_type,actor,detail,created_at) "
            "VALUES (?,?,?,?,?)",
            ("tr_1", "CREATED", "", "", "2026-01-01T00:00:01+00:00"),
        )
    adapter = AuditQueryAdapter(db)
    res = adapter.list_events(AuditQueryRequest(include_volatile=False, limit=100))
    assert _ids(res) == ["knowledge:evt_bad_json", "teacher_review:1"]
    bad = res.events[0]
    assert bad.raw_payload["payload"] == "not-json"
    assert bad.details["payload"] == "not-json" and "payload_parse_error" in bad.details
    assert bad.actor == "" and bad.target_type == "" and bad.target_id == ""
    assert {"actor", "target_type", "target_id"} <= set(bad.missing_fields)
    tr = res.events[1]
    assert tr.actor == "" and tr.details == {"detail": ""} and "actor" in tr.missing_fields
    # 空 actor 查询匹配空值，不伪造为 system
    assert _ids(adapter.list_by_actor("")) == ["knowledge:evt_bad_json", "teacher_review:1"]


def test_real_database_readonly_hash_and_namespaced_collision():
    before = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    adapter = AuditQueryAdapter(Database(REAL_DB, readonly=True))
    assert adapter.readonly is True and adapter._db.readonly is True
    result = adapter.list_events(AuditQueryRequest(include_volatile=False, limit=200))
    after = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    assert before == after == "e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad"
    assert len(result.events) >= 80 and result.volatile_included is False
    assert all(e.persistence == AuditPersistence.PERSISTED for e in result.events)
    lt1 = adapter.get_event("learning_task:1")
    mv1 = adapter.get_event("model_version:1")
    assert lt1 is not None and mv1 is not None
    assert lt1.source_event_id == mv1.source_event_id == "1"
    assert lt1.event_id == "learning_task:1" and mv1.event_id == "model_version:1"
    # 真实库多页分页无重复/遗漏
    collected: list[str] = []
    cursor = None
    while True:
        page = adapter.list_events(AuditQueryRequest(
            include_volatile=False, limit=50, cursor=cursor))
        collected.extend(_ids(page))
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
        assert len(collected) < 1000
    assert collected == _ids(result)
    assert len(collected) == len(set(collected))
    assert hashlib.sha256(REAL_DB.read_bytes()).hexdigest() == before


def test_adapter_dependencies_and_read_only_implementation_boundary():
    script = (
        "import sys; import cognitive.audit_query_adapter; "
        "bad = [m for m in ('memory.repository', 'assistant') if m in sys.modules "
        "or any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    source = (ROOT / "cognitive" / "audit_query_adapter.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
    assert imports <= {
        "__future__", "copy", "json", "contextlib", "dataclasses", "datetime",
        "pathlib", "typing", "audit.audit_port", "memory.database",
    }, imports
    for forbidden in ("INSERT INTO", "UPDATE ", "DELETE FROM", "init_schema", "reset("):
        assert forbidden not in source
    with pytest.raises(TypeError):
        AuditQueryAdapter(object())
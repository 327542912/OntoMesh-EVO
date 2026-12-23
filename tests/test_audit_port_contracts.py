"""M6-A4.2：统一审计 DTO 与契约测试（不触碰数据库/真实研究库）。"""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from audit.audit_port import (
    AuditCursor,
    AuditEvent,
    AuditPersistence,
    AuditQuery,
    AuditQueryRequest,
    AuditQueryResult,
    AuditSink,
    AuditSource,
    event_sort_key,
    make_event_id,
    parse_event_id,
)

ROOT = Path(__file__).resolve().parent.parent


def _event(source=AuditSource.KNOWLEDGE, source_event_id="evt_abc", event_type="NODE_CREATED", **kw):
    base = dict(
        actor="user", timestamp="2026-12-22T00:00:00+00:00",
        target_type="node", target_id="kn_1",
        details={"status": "VALIDATED"},
        raw_payload={"id": source_event_id, "event_type": event_type,
                     "actor": "user", "payload": {"status": "VALIDATED"}},
    )
    base.update(kw)
    return AuditEvent(source=source, source_event_id=source_event_id,
                      event_type=event_type, **base)


def test_source_and_persistence_enums_are_frozen_contract():
    assert [s.value for s in AuditSource] == [
        "knowledge", "learning_task", "training_job",
        "model_version", "teacher_review", "tool_audit",
    ]
    assert AuditPersistence.PERSISTED.value == "PERSISTED"
    assert AuditPersistence.VOLATILE.value == "VOLATILE"
    assert AuditSource.KNOWLEDGE == "knowledge"


def test_event_id_is_namespaced_and_deterministic():
    a = _event(AuditSource.KNOWLEDGE, "evt_abc")
    b = _event(AuditSource.LEARNING_TASK, "evt_abc", event_type="CREATED")
    c = _event(AuditSource.TRAINING_JOB, "evt_abc", event_type="CREATED")
    assert a.event_id == "knowledge:evt_abc"
    assert b.event_id == "learning_task:evt_abc"
    assert c.event_id == "training_job:evt_abc"
    assert len({a.event_id, b.event_id, c.event_id}) == 3
    assert a.source_event_id == "evt_abc"     # 原始 ID 不被替代/修改
    assert make_event_id(AuditSource.MODEL_VERSION, "1") == "model_version:1"
    assert parse_event_id("learning_task:1") == (AuditSource.LEARNING_TASK, "1")
    assert parse_event_id("knowledge:evt:x") == (AuditSource.KNOWLEDGE, "evt:x")
    with pytest.raises(ValueError):
        parse_event_id("no_colon")
    with pytest.raises(ValueError):
        parse_event_id("unknown:1")


def test_explicit_event_id_must_match_namespace():
    with pytest.raises(ValueError):
        _event(event_id="other:evt_abc")
    ok = _event(event_id="knowledge:evt_abc")
    assert ok.event_id == "knowledge:evt_abc"


def test_event_is_frozen_and_json_serializable():
    e = _event()
    with pytest.raises(FrozenInstanceError):
        e.actor = "system"          # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        e.missing_fields = ()       # type: ignore[misc]
    d = e.to_dict()
    assert d["event_id"] == "knowledge:evt_abc"
    assert d["source"] == "knowledge" and d["persistence"] == "PERSISTED"
    assert d["missing_fields"] == []
    assert json.loads(json.dumps(d, ensure_ascii=False))["details"] == {"status": "VALIDATED"}


def test_tool_audit_is_volatile_and_persistence_not_confused():
    tool = AuditEvent(
        source=AuditSource.TOOL_AUDIT, source_event_id="snapshot:abc:0", event_type="APPROVAL_ISSUED",
        details={"tool": "deprecate_node", "action": "APPROVAL_ISSUED", "args_fp": "abc"},
        raw_payload={"tool": "deprecate_node", "action": "APPROVAL_ISSUED", "args_fp": "abc"},
        missing_fields=("source_event_id",),
    )
    assert tool.persistence == AuditPersistence.VOLATILE
    assert tool.is_volatile and not tool.is_persisted
    assert tool.event_id == "tool_audit:snapshot:abc:0"
    assert {"source_event_id", "actor", "timestamp", "target_type", "target_id"} <= set(tool.missing_fields)
    assert tool.actor == "" and tool.timestamp == ""

    with pytest.raises(ValueError):
        AuditEvent(source=AuditSource.TOOL_AUDIT, source_event_id="", event_type="APPROVAL_ISSUED")
    with pytest.raises(ValueError):
        AuditEvent(source=AuditSource.TOOL_AUDIT, source_event_id="idx:1", event_type="INVOKED",
                   persistence=AuditPersistence.PERSISTED)
    with pytest.raises(ValueError):
        _event(persistence=AuditPersistence.VOLATILE)
    assert _event().persistence == AuditPersistence.PERSISTED


def test_missing_fields_stay_empty_and_are_explicit():
    e = AuditEvent(
        source=AuditSource.MODEL_VERSION, source_event_id="1", event_type="EVALUATED",
        actor="", timestamp="", target_type="", target_id="",
        missing_fields=("actor", "timestamp", "source_custom"),
    )
    assert e.actor == "" and e.timestamp == ""
    assert e.target_type == "" and e.target_id == ""
    assert "actor" in e.missing_fields and "timestamp" in e.missing_fields
    assert "source_custom" in e.missing_fields
    assert e.target_type != "system" and e.actor != "system"
    # 字段非空时 missing 自动结果中不应包含它
    full = _event()
    assert full.missing_fields == ()


def test_details_and_raw_payload_are_separate_and_defensively_copied():
    details_in = {"normalized": "value"}
    raw_in = {"id": "evt_1", "event_type": "X", "extra": {"nested": [1, 2]}}
    e = _event(details=details_in, raw_payload=raw_in)
    details_in["normalized"] = "mutated"
    raw_in["extra"]["nested"].append(3)
    assert e.details == {"normalized": "value"}
    assert e.raw_payload["extra"]["nested"] == [1, 2]
    assert e.details is not e.raw_payload
    dumped = e.to_dict()
    dumped["details"]["normalized"] = "changed"
    dumped["raw_payload"]["extra"]["nested"].append(9)
    assert e.details["normalized"] == "value"
    assert e.raw_payload["extra"]["nested"] == [1, 2]


def test_query_request_defaults_and_normalization_validation():
    req = AuditQueryRequest()
    assert req.since is None and req.until is None
    assert req.sources == () and req.event_types == ()
    assert req.actor is None and req.target_type is None and req.target_id is None
    assert req.include_volatile is True and req.limit == 100 and req.cursor is None
    assert req.empty_filters is True

    req2 = AuditQueryRequest(sources=["knowledge", AuditSource.TOOL_AUDIT],
                             event_types=["NODE_CREATED"], actor="", limit=2)
    assert req2.sources == (AuditSource.KNOWLEDGE, AuditSource.TOOL_AUDIT)
    assert req2.event_types == ("NODE_CREATED",)
    assert req2.actor == "" and req2.limit == 2
    assert req2.empty_filters is False

    with pytest.raises(ValueError):
        AuditQueryRequest(since="2026-12-22T02:00:00+00:00", until="2026-12-22T01:00:00+00:00")
    with pytest.raises(ValueError):
        AuditQueryRequest(limit=0)
    with pytest.raises(TypeError):
        AuditQueryRequest(limit=True)
    with pytest.raises(TypeError):
        AuditQueryRequest(include_volatile="yes")
    with pytest.raises(ValueError):
        AuditQueryRequest(sources=["not_a_source"])
    with pytest.raises(ValueError):
        AuditQueryRequest(since="")
    with pytest.raises(TypeError):
        AuditQueryRequest(cursor={"timestamp": "x"})


def test_cursor_uses_full_sort_key_and_handles_same_second_events():
    e1 = _event(AuditSource.KNOWLEDGE, "evt_a", timestamp="2026-12-22T00:00:00+00:00")
    e2 = _event(AuditSource.LEARNING_TASK, "1", event_type="CREATED",
                timestamp="2026-12-22T00:00:00+00:00")
    e3 = _event(AuditSource.KNOWLEDGE, "evt_b", timestamp="2026-12-22T00:00:00+00:00")
    assert e1.sort_key == ("2026-12-22T00:00:00+00:00", "knowledge", "evt_a")
    assert event_sort_key(e1) == e1.sort_key
    c1 = AuditCursor.from_event(e1)
    assert c1.sort_key == e1.sort_key and c1.event_id == "knowledge:evt_a"
    # 同一秒、不同来源/ID 的排序键必须不同，cursor 不能只按 timestamp 比较。
    assert c1.sort_key != AuditCursor.from_event(e2).sort_key
    assert c1.sort_key < AuditCursor.from_event(e2).sort_key  # knowledge < learning_task
    ordered = sorted([e3, e2, e1], key=event_sort_key)
    assert [e.source_event_id for e in ordered] == ["evt_a", "evt_b", "1"]
    assert AuditCursor.from_event(ordered[0]).to_dict() == {
        "timestamp": "2026-12-22T00:00:00+00:00", "source": "knowledge",
        "source_event_id": "evt_a",
    }
    assert AuditCursor(**c1.to_dict()) == c1


def test_query_result_empty_and_pagination_contract():
    empty = AuditQueryResult()
    assert empty.events == () and empty.next_cursor is None
    assert empty.is_empty and not empty.has_more
    assert empty.sources_queried == () and empty.volatile_included is False
    e = _event()
    cursor = AuditCursor.from_event(e)
    res = AuditQueryResult(events=[e], next_cursor=cursor,
                           sources_queried=[AuditSource.KNOWLEDGE], volatile_included=False)
    assert res.events == (e,) and res.has_more and not res.is_empty
    assert res.next_cursor == cursor
    assert res.to_dict()["events"][0]["event_id"] == e.event_id
    with pytest.raises(TypeError):
        AuditQueryResult(events=("not_event",))
    with pytest.raises(TypeError):
        AuditQueryResult(next_cursor="bad")


def test_query_and_sink_protocol_signatures():
    q_methods = {name: inspect.signature(getattr(AuditQuery, name))
                 for name in ("list_events", "get_event", "list_by_actor", "list_by_target", "list_by_source")}
    assert list(q_methods["list_events"].parameters) == ["self", "request"]
    assert list(q_methods["get_event"].parameters) == ["self", "event_id"]
    assert list(q_methods["list_by_actor"].parameters) == ["self", "actor", "request"]
    assert list(q_methods["list_by_target"].parameters) == ["self", "target_type", "target_id", "request"]
    assert list(q_methods["list_by_source"].parameters) == ["self", "source", "request"]

    sig = inspect.signature(AuditSink.record)
    assert list(sig.parameters) == ["self", "event", "conn"]
    assert sig.parameters["conn"].default is None
    assert "conn" in inspect.getsource(AuditSink.record)
    assert "source" in AuditSink.__dict__ and "persistence" in AuditSink.__dict__


def test_contract_module_has_no_database_repository_or_writer_dependency():
    script = (
        "import sys; import audit.audit_port; "
        "bad = [m for m in ('memory.repository', 'memory.database', 'assistant', 'cognitive') "
        "if m in sys.modules or any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    import ast
    tree = ast.parse((ROOT / "audit" / "audit_port.py").read_text())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
    assert imports <= {"__future__", "copy", "dataclasses", "datetime", "enum", "typing"}, imports
    assert "sqlite3" not in imports
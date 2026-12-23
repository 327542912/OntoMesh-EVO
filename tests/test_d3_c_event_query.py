"""D3-C 契约测试：独立只读事件查询 C8–C10（HMAC 游标、损坏行与分页）。"""
from __future__ import annotations

import base64
import json
import sqlite3

import pytest

from audit.audit_port import AuditSource
from tests.d3_c_helpers import expect_task_error, init_v11_db, make_task, new_event_query, new_task_store, task_counts


def _setup(tmp_path):
    path = init_v11_db(tmp_path)
    store, _ = new_task_store(path)
    res = make_task(store, title="事件查询")
    return path, store, res.task.id


def _corrupt_event(path, event_id, **sets):
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TRIGGER IF EXISTS trg_personal_task_events_no_update")
        cols = ",".join(f"{k}=?" for k in sets)
        conn.execute(f"UPDATE personal_task_events SET {cols} WHERE id=?", (*sets.values(), event_id))
        conn.commit()
    finally:
        conn.close()


def test_c8_audit_boundary_and_query_validation(tmp_path):
    path, store, tid = _setup(tmp_path)
    assert "personal_task" not in [s.value for s in AuditSource]
    q = new_event_query(path)
    with pytest.raises(ValueError):
        new_event_query(path, key=b"short")
    for bad in (0, 201, True, "20"):
        expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                          owner_id="user:alice", task_id=tid, limit=bad)
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                      owner_id="user:alice", task_id=tid, event_types=["BAD"])
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                      owner_id="user:alice", task_id=tid, since="2026-12-23T12:00:00")
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.get_event,
                      owner_id="user:alice", task_id=tid, event_id=0)


def test_c9_three_outcomes_and_corrupt_get_event(tmp_path):
    path, store, tid = _setup(tmp_path)
    q = new_event_query(path)
    assert q.get_event(owner_id="user:bob", task_id=tid, event_id=1).outcome == "TASK_NOT_FOUND"
    assert q.get_event(owner_id="user:alice", task_id="pt_missing", event_id=1).outcome == "TASK_NOT_FOUND"
    assert q.get_event(owner_id="user:alice", task_id=tid, event_id=999).outcome == "EVENT_NOT_FOUND"
    empty = make_task(store, title="空事件")
    # 新任务有 TASK_CREATED；构造无事件任务的判定用过滤掉所有合法事件
    p = q.list_events(owner_id="user:alice", task_id=tid, event_types=["TASK_STATUS_CHANGED"])
    assert p.outcome == "EVENT_NOT_FOUND" and p.task_exists is True and p.events == ()
    assert p.scanned_count == p.filtered_out_count
    # 损坏事件
    _corrupt_event(path, 1, changes="{bad json")
    lookup = q.get_event(owner_id="user:alice", task_id=tid, event_id=1)
    assert lookup.outcome == "EVENT_CORRUPT" and lookup.event is None and "INVALID_JSON" in lookup.reason
    page = q.list_events(owner_id="user:alice", task_id=tid)
    assert page.outcome == "FOUND" and page.valid_count == 0 and page.corrupt_count == 1
    assert page.corrupt[0].event_id == 1 and page.corrupt[0].reason == "INVALID_JSON"


def test_c10_filters_corrupt_rows_pagination_and_snapshot_high_water(tmp_path):
    path, store, tid = _setup(tmp_path)
    store.update_task(task_id=tid, owner_id="user:alice", actor="bob", expected_version=1,
                      changes={"description": "d1"})
    store.update_task(task_id=tid, owner_id="user:alice", actor="alice", expected_version=2,
                      changes={"description": "d2"})
    store.update_task(task_id=tid, owner_id="user:alice", actor="alice", expected_version=3,
                      changes={"description": "d3"})
    store.update_task(task_id=tid, owner_id="user:alice", actor="alice", expected_version=4,
                      changes={"description": "d4"})
    q = new_event_query(path)
    # 损坏 id 2、3，合法 id 1、4、5
    _corrupt_event(path, 2, changes="{bad")
    _corrupt_event(path, 3, reason="tampered")
    page1 = q.list_events(owner_id="user:alice", task_id=tid, limit=1)
    assert page1.outcome == "FOUND"
    assert [e.id for e in page1.events] == [1]
    assert page1.valid_count == 1 and page1.corrupt_count == 0 and page1.scanned_count == 1
    assert page1.next_cursor is not None
    # 首屏后新增事件不进入当前快照分页
    store.update_task(task_id=tid, owner_id="user:alice", actor="alice", expected_version=5,
                      changes={"description": "d5"})
    collected = [1]
    corrupt_ids = []
    cursor = page1.next_cursor
    while cursor:
        page = q.list_events(owner_id="user:alice", task_id=tid, limit=1, cursor=cursor)
        assert page.scanned_count == page.valid_count + page.corrupt_count + page.filtered_out_count
        collected.extend(e.id for e in page.events)
        corrupt_ids.extend(c.event_id for c in page.corrupt)
        cursor = page.next_cursor
    assert collected == [1, 4, 5]
    assert corrupt_ids == [2, 3]
    # 损坏行在任何过滤条件下都进入 corrupt，不消失
    filtered = q.list_events(owner_id="user:alice", task_id=tid, actor="nobody", limit=50)
    assert filtered.events == () and {c.event_id for c in filtered.corrupt} == {2, 3}
    assert filtered.outcome == "FOUND" and filtered.filtered_out_count >= 1
    # 过滤后无正常事件但有损坏 -> FOUND；无损坏且无正常 -> EVENT_NOT_FOUND
    only_corrupt = q.list_events(owner_id="user:alice", task_id=tid, event_types=["TASK_STATUS_CHANGED"])
    assert only_corrupt.events == () and {c.event_id for c in only_corrupt.corrupt} == {2, 3}
    assert only_corrupt.outcome == "FOUND"


def test_c10_cursor_hmac_tamper_and_binding_validation(tmp_path):
    path, store, tid = _setup(tmp_path)
    for i in range(2, 5):
        store.update_task(task_id=tid, owner_id="user:alice", actor="alice", expected_version=i - 1,
                          changes={"description": f"d{i}"})
    q = new_event_query(path, key=b"a" * 32)
    p1 = q.list_events(owner_id="user:alice", task_id=tid, limit=2)
    cursor = p1.next_cursor
    assert cursor and cursor.startswith("v1.")
    # 篡改签名
    parts = cursor.split(".")
    bad_sig = parts[0] + "." + parts[1] + "." + ("A" if parts[2][0] != "A" else "B") + parts[2][1:]
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                      owner_id="user:alice", task_id=tid, limit=2, cursor=bad_sig)
    # 替换 payload 但保留旧签名
    payload = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * ((4 - len(parts[1]) % 4) % 4)))
    payload["last_scanned_id"] = 0
    changed = base64.urlsafe_b64encode(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).decode().rstrip("=")
    bad_payload = f"v1.{changed}.{parts[2]}"
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                      owner_id="user:alice", task_id=tid, limit=2, cursor=bad_payload)
    # cursor 绑定 owner / task / 过滤器 / limit
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                      owner_id="user:bob", task_id=tid, limit=2, cursor=cursor)
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                      owner_id="user:alice", task_id="pt_other", limit=2, cursor=cursor)
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                      owner_id="user:alice", task_id=tid, limit=2, actor="alice", cursor=cursor)
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q.list_events,
                      owner_id="user:alice", task_id=tid, limit=3, cursor=cursor)
    # 不同密钥签发的游标失败
    q2 = new_event_query(path, key=b"b" * 32)
    expect_task_error("TASK_QUERY_VALIDATION_ERROR", q2.list_events,
                      owner_id="user:alice", task_id=tid, limit=2, cursor=cursor)
    # 查询只读：前后所有表不变
    before = task_counts(path)
    q.list_events(owner_id="user:alice", task_id=tid, limit=2)
    assert task_counts(path) == before
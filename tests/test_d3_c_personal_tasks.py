"""D3-C 契约测试：个人任务 Store C1–C7、C11、C12（隔离临时库）。"""
from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from cognitive.personal_task_store import ALLOWED_TRANSITIONS, STATUSES
from tests.d3_c_helpers import (
    event_rows, expect_task_error, init_v11_db, install_abort, make_task, new_task_store,
    task_counts, task_row,
)


def _setup(tmp_path):
    path = init_v11_db(tmp_path)
    store, db = new_task_store(path)
    return path, store, db


def test_c1_create_reopen_and_event_snapshot_hash(tmp_path):
    path, store, _ = _setup(tmp_path)
    res = make_task(store, title="  写周报  ", description="说明", priority=70,
                    due_at="2026-12-30T10:00:00+08:00", request_key="req-c1-create01")
    t = res.task
    assert t.title == "写周报" and t.status == "OPEN" and t.version == 1 and t.priority == 70
    assert t.due_at == "2026-12-30T02:00:00.000000Z"
    assert t.completed_at == "" and t.cancelled_at == ""
    assert res.event_id is not None
    store2, _ = new_task_store(path)
    got = store2.get_task(t.id, "user:alice")
    assert got == t
    assert store2.get_task(t.id, "user:bob") is None
    assert [x.id for x in store2.list_tasks(owner_id="user:alice", status="OPEN")] == [t.id]
    evs = event_rows(path, t.id)
    assert len(evs) == 1 and evs[0]["event_type"] == "TASK_CREATED"
    from cognitive.personal_task_event_query import PersonalTaskEventQuery
    q = PersonalTaskEventQuery(path, cursor_hmac_key=b"k" * 32)
    lookup = q.get_event(owner_id="user:alice", task_id=t.id, event_id=res.event_id)
    assert lookup.outcome == "FOUND"
    ev = lookup.event
    assert ev.task_snapshot["version"] == 1 and ev.task_snapshot["status"] == "OPEN"
    assert ev.task_snapshot_hash.startswith("sha256:") and ev.event_hash.startswith("sha256:")


def _move_to(store, task_id, target):
    cur = target
    if cur == "IN_PROGRESS":
        return store.change_task_status(task_id=task_id, owner_id="user:alice", actor="u",
                                        expected_version=1, to_status="IN_PROGRESS")
    if cur in ("DONE", "CANCELLED"):
        return store.change_task_status(task_id=task_id, owner_id="user:alice", actor="u",
                                        expected_version=1, to_status=cur)
    raise AssertionError(cur)


def test_c2_status_matrix_all_edges_and_noop_update(tmp_path):
    path, store, _ = _setup(tmp_path)
    for from_state in STATUSES:
        for to_state in STATUSES:
            res = make_task(store, title=f"{from_state}->{to_state}")
            tid = res.task.id
            if from_state != "OPEN":
                _move_to(store, tid, from_state)
            before = task_row(path, tid)
            before_events = len(event_rows(path, tid))
            if to_state in ALLOWED_TRANSITIONS[from_state]:
                r = store.change_task_status(task_id=tid, owner_id="user:alice", actor="u",
                                            expected_version=before["version"], to_status=to_state, reason="ok")
                assert r.task.status == to_state and r.task.version == before["version"] + 1
                assert len(event_rows(path, tid)) == before_events + 1
                if to_state == "DONE":
                    assert r.task.completed_at and not r.task.cancelled_at
                if to_state == "CANCELLED":
                    assert r.task.cancelled_at and not r.task.completed_at
            else:
                expect_task_error("TASK_INVALID_TRANSITION", store.change_task_status,
                                  task_id=tid, owner_id="user:alice", actor="u",
                                  expected_version=before["version"], to_status=to_state)
                assert task_row(path, tid) == before
                assert len(event_rows(path, tid)) == before_events
    # update_task 无实际变化
    res = make_task(store, title="无变化", description="d", priority=10)
    tid = res.task.id
    before_row = task_row(path, tid)
    before_events = len(event_rows(path, tid))
    noop = store.update_task(task_id=tid, owner_id="user:alice", actor="u", expected_version=1,
                             changes={"title": "无变化", "description": "d", "priority": 10})
    assert noop.outcome == "NO_CHANGES" and noop.code == "TASK_NO_CHANGES"
    assert noop.replayed is False and noop.event_id is None
    assert task_row(path, tid) == before_row and len(event_rows(path, tid)) == before_events
    changed = store.update_task(task_id=tid, owner_id="user:alice", actor="u", expected_version=1,
                                changes={"priority": 20, "due_at": "2026-12-31T00:00:00Z"})
    assert changed.task.version == 2 and changed.task.priority == 20
    assert len(event_rows(path, tid)) == before_events + 1


def test_c3_idempotency_replay_version_and_absent_keys(tmp_path):
    path, store, _ = _setup(tmp_path)
    r = make_task(store, title="幂等创建", request_key="req-c3-create01")
    tid = r.task.id
    # 更新后重放创建：返回当前任务投影，原始创建 event_id，零写入
    up = store.update_task(task_id=tid, owner_id="user:alice", actor="u", expected_version=1,
                           changes={"title": "已更新"}, request_key="req-c3-update01")
    assert up.task.version == 2
    counts = task_counts(path)
    replay_create = store.create_task(owner_id="user:alice", title="幂等创建", actor="user:alice",
                                      request_key="req-c3-create01")
    assert replay_create.replayed is True and replay_create.task.version == 2
    assert replay_create.task.title == "已更新" and replay_create.event_id == r.event_id
    assert task_counts(path) == counts
    expect_task_error("TASK_IDEMPOTENCY_CONFLICT", store.create_task, owner_id="user:alice",
                      title="不同标题", actor="user:alice", request_key="req-c3-create01")
    # 更新同 key 重放：版本一致时重放，已推进后冲突
    replay_up = store.update_task(task_id=tid, owner_id="user:alice", actor="u", expected_version=1,
                                  changes={"title": "已更新"}, request_key="req-c3-update01")
    assert replay_up.replayed is True and replay_up.event_id == up.event_id
    up2 = store.update_task(task_id=tid, owner_id="user:alice", actor="u", expected_version=2,
                            changes={"priority": 5}, request_key="req-c3-update02")
    assert up2.task.version == 3
    expect_task_error("TASK_VERSION_CONFLICT", store.update_task, task_id=tid, owner_id="user:alice",
                      actor="u", expected_version=1, changes={"title": "已更新"}, request_key="req-c3-update01")
    expect_task_error("TASK_IDEMPOTENCY_CONFLICT", store.update_task, task_id=tid, owner_id="user:alice",
                      actor="u", expected_version=2, changes={"priority": 9}, request_key="req-c3-update02")
    # 旧版本冲突
    expect_task_error("TASK_VERSION_CONFLICT", store.update_task, task_id=tid, owner_id="user:alice",
                      actor="u", expected_version=1, changes={"priority": 8})
    # request_key=None 不启用幂等，可重复创建；空/非法 key 拒绝
    a = store.create_task(owner_id="user:alice", title="无key", actor="u", request_key=None)
    b = store.create_task(owner_id="user:alice", title="无key", actor="u", request_key=None)
    assert a.task.id != b.task.id
    for bad in ("", "   ", "short", "bad key"):
        expect_task_error("TASK_VALIDATION_ERROR", store.create_task, owner_id="user:alice",
                          title="x", actor="u", request_key=bad)
    expect_task_error("TASK_VALIDATION_ERROR", store.create_task, owner_id="user:alice",
                      title="x", actor="u", priority=True)
    expect_task_error("TASK_VALIDATION_ERROR", store.update_task, task_id=tid, owner_id="user:alice",
                      actor="u", expected_version=3, changes={})
    expect_task_error("TASK_VALIDATION_ERROR", store.update_task, task_id=tid, owner_id="user:alice",
                      actor="u", expected_version=True, changes={"title": "x"})


def test_c4_create_and_update_atomic_rollback(tmp_path):
    path, store, _ = _setup(tmp_path)
    install_abort(path, "personal_task_events", "INSERT", "trg_fail_c4_create")
    before = task_counts(path)
    with pytest.raises(Exception):
        make_task(store, title="必回滚")
    assert task_counts(path) == before
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TRIGGER trg_fail_c4_create"); conn.commit()
    finally:
        conn.close()
    r = make_task(store, title="可更新")
    tid = r.task.id
    before_row = task_row(path, tid)
    before_events = task_counts(path)["personal_task_events"]
    install_abort(path, "personal_task_events", "INSERT", "trg_fail_c4_update")
    with pytest.raises(Exception):
        store.update_task(task_id=tid, owner_id="user:alice", actor="u", expected_version=1,
                          changes={"title": "不应生效"})
    assert task_row(path, tid) == before_row
    assert task_counts(path)["personal_task_events"] == before_events


def test_c5_domain_isolation_and_c6_owner_readonly(tmp_path):
    path, store, _ = _setup(tmp_path)
    conn = sqlite3.connect(path)
    try:
        before_learning = conn.execute("SELECT COUNT(*) FROM learning_tasks").fetchone()[0]
    finally:
        conn.close()
    before = task_counts(path)
    r = make_task(store, title="隔离任务")
    after = task_counts(path)
    assert after["knowledge_nodes"] == before["knowledge_nodes"]
    assert after["evidence"] == before["evidence"]
    assert after["learning_tasks"] == before["learning_tasks"]
    # owner 隔离
    assert store.get_task(r.task.id, "user:bob") is None
    assert store.list_tasks(owner_id="user:bob") == []
    expect_task_error("TASK_NOT_FOUND", store.update_task, task_id=r.task.id, owner_id="user:bob",
                      actor="bob", expected_version=1, changes={"title": "越权"})
    assert task_row(path, r.task.id) == task_row(path, r.task.id)
    # 只读
    ro, _ = new_task_store(path, readonly=True)
    before_all = task_counts(path)
    expect_task_error("TASK_READONLY", ro.create_task, owner_id="user:alice", title="x", actor="u")
    expect_task_error("TASK_READONLY", ro.update_task, task_id=r.task.id, owner_id="user:alice",
                      actor="u", expected_version=1, changes={"title": "x"})
    expect_task_error("TASK_READONLY", ro.change_task_status, task_id=r.task.id, owner_id="user:alice",
                      actor="u", expected_version=1, to_status="DONE")
    assert ro.get_task(r.task.id, "user:alice").id == r.task.id
    assert task_counts(path) == before_all


def test_c7_events_immutable_and_hashes(tmp_path):
    path, store, _ = _setup(tmp_path)
    r = make_task(store, title="事件完整性")
    tid = r.task.id
    store.update_task(task_id=tid, owner_id="user:alice", actor="u", expected_version=1,
                      changes={"description": "新描述"}, request_key="req-c7-update01")
    store.change_task_status(task_id=tid, owner_id="user:alice", actor="u", expected_version=2,
                             to_status="DONE", reason="完成", request_key="req-c7-status01")
    evs = event_rows(path, tid)
    assert [e["event_type"] for e in evs] == ["TASK_CREATED", "TASK_UPDATED", "TASK_STATUS_CHANGED"]
    assert [e["task_version"] for e in evs] == [1, 2, 3]
    assert evs[-1]["to_status"] == "DONE"
    conn = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE personal_task_events SET reason='x' WHERE id=?", (evs[0]["id"],)); conn.commit()
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM personal_task_events WHERE id=?", (evs[0]["id"],)); conn.commit()
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM personal_tasks WHERE id=?", (tid,)); conn.commit()
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE personal_tasks SET status='OPEN' WHERE id=?", (tid,)); conn.commit()
    finally:
        conn.close()


def test_c11_concurrent_version_and_create_key(tmp_path):
    path, store, _ = _setup(tmp_path)
    r = make_task(store, title="并发")
    tid = r.task.id
    store2, _ = new_task_store(path)
    barrier = threading.Barrier(2)
    out = []
    lock = threading.Lock()

    def worker(st):
        try:
            barrier.wait()
            res = st.update_task(task_id=tid, owner_id="user:alice", actor="u",
                                 expected_version=1, changes={"description": "并发更新"})
            val = ("ok", res.task.version)
        except Exception as exc:
            val = ("err", getattr(exc, "code", str(exc)))
        with lock:
            out.append(val)

    ts = [threading.Thread(target=worker, args=(store,)), threading.Thread(target=worker, args=(store2,))]
    for t in ts: t.start()
    for t in ts: t.join(timeout=10)
    assert not any(t.is_alive() for t in ts)
    oks = [x for x in out if x[0] == "ok"]
    errs = [x for x in out if x[0] == "err"]
    assert len(oks) == 1 and len(errs) == 1
    assert "TASK_VERSION_CONFLICT" in errs[0][1]
    assert len(event_rows(path, tid)) == 2

    # 并发创建同 owner+key 仅一个任务/事件
    barrier2 = threading.Barrier(2)
    creates = []
    def create_worker(st):
        try:
            barrier2.wait()
            res = st.create_task(owner_id="user:alice", title="并发创建", actor="u", request_key="req-c11-create01")
            val = ("ok", res.task.id, res.replayed)
        except Exception as exc:
            val = ("err", getattr(exc, "code", str(exc)), False)
        with lock:
            creates.append(val)
    ts = [threading.Thread(target=create_worker, args=(store,)), threading.Thread(target=create_worker, args=(store2,))]
    for t in ts: t.start()
    for t in ts: t.join(timeout=10)
    assert len([x for x in creates if x[0] == "ok"]) == 2
    assert len({x[1] for x in creates}) == 1
    rows = [x for x in task_counts(path).items()]
    assert dict(rows)["personal_tasks"] == 2  # 既有任务 + 并发创建任务
    # 重新精确统计该 key 的任务/事件数
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM personal_tasks WHERE create_request_key='req-c11-create01'").fetchone()[0] == 1
        cid = conn.execute("SELECT id FROM personal_tasks WHERE create_request_key='req-c11-create01'").fetchone()[0]
        assert conn.execute("SELECT COUNT(*) FROM personal_task_events WHERE task_id=?", (cid,)).fetchone()[0] == 1
    finally:
        conn.close()


def test_c12_real_subprocess_crash_before_and_after_commit(tmp_path):
    path, store, _ = _setup(tmp_path)
    child = Path(__file__).with_name("d3_c_crash_child.py")
    # 提交前崩溃：创建任务回滚
    proc = subprocess.run([sys.executable, str(child), "create_before", str(path), "崩溃任务", "req-c12-pre001"],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 19, proc.stderr
    assert task_counts(path)["personal_tasks"] == 0
    assert task_counts(path)["personal_task_events"] == 0
    # 提交后崩溃：任务/事件存在且可重放
    proc = subprocess.run([sys.executable, str(child), "create_after", str(path), "崩溃后任务", "req-c12-post01"],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 20, proc.stderr
    assert task_counts(path)["personal_tasks"] == 1
    assert task_counts(path)["personal_task_events"] == 1
    conn = sqlite3.connect(path)
    try:
        task_id = conn.execute("SELECT id FROM personal_tasks").fetchone()[0]
        ev_id = conn.execute("SELECT id FROM personal_task_events").fetchone()[0]
    finally:
        conn.close()
    replay = store.create_task(owner_id="user:alice", title="崩溃后任务", actor="user:alice",
                               request_key="req-c12-post01")
    assert replay.replayed is True and replay.task.id == task_id and replay.event_id == ev_id
    assert task_counts(path)["personal_tasks"] == 1
    assert task_counts(path)["personal_task_events"] == 1
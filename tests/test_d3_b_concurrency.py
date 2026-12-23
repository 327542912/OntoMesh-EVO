"""D3-B 契约测试：B11 并发、B11-B1/B11-B2 唯一约束分类与恢复（隔离临时库）。"""
from __future__ import annotations

import sqlite3
import threading

import pytest

from tests.d3_b_helpers import (
    append_turn, attr, contract_api, count_rows, create_session, expect_error,
    init_v10_db, make_answer, make_identity, new_store, request_hash, session_id,
)


def _setup(tmp_path):
    api = contract_api()
    path = init_v10_db(tmp_path)
    store, _ = new_store(api, path)
    sid = session_id(create_session(store))
    return api, path, store, sid


def test_b11_real_two_connections_same_request_key(tmp_path):
    api, path, store, sid = _setup(tmp_path)
    store2, _ = new_store(api, path)
    ident = make_identity(api, session_id=sid, query="并发同请求")
    answer = make_answer(api, "同答")
    barrier = threading.Barrier(2)
    results, errors = [], []

    def worker(st):
        try:
            barrier.wait()
            res = append_turn(api, st, sid, "user:alice", "并发同请求", answer, ident,
                              request_key="req-b11-0001", expected_last_turn_index=0)
            results.append(res)
        except Exception as exc:  # 并发失败分支
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(store,)), threading.Thread(target=worker, args=(store2,))]
    for t in threads: t.start()
    for t in threads: t.join()
    assert len(results) + len(errors) == 2
    assert count_rows(path)["assistant_turns"] == 1
    assert count_rows(path)["knowledge_events"] == 1
    # 同 key/hash 的落败方必须重放成功，不能冒成 IDEMPOTENCY_KEY_CONFLICT
    assert len(errors) == 0
    assert sorted(bool(attr(r, "replayed")) for r in results) == [False, True]
    reloaded = store.load_turns(sid, "user:alice")
    assert [t.turn_index for t in reloaded.turns] == [1]


def test_b11_real_two_connections_different_keys_same_expected(tmp_path):
    api, path, store, sid = _setup(tmp_path)
    store2, _ = new_store(api, path)
    barrier = threading.Barrier(2)
    outcomes = []
    lock = threading.Lock()

    def worker(st, key, query):
        try:
            barrier.wait()
            res = append_turn(api, st, sid, "user:alice", query, make_answer(api, query),
                              make_identity(api, session_id=sid, query=query),
                              request_key=key, expected_last_turn_index=0)
            out = ("ok", attr(res, "turn").turn_index)
        except Exception as exc:
            out = ("err", getattr(exc, "code", str(exc)))
        with lock:
            outcomes.append(out)

    threads = [
        threading.Thread(target=worker, args=(store, "req-b11-a001", "A")),
        threading.Thread(target=worker, args=(store2, "req-b11-b001", "B")),
    ]
    for t in threads: t.start()
    for t in threads: t.join()
    assert count_rows(path)["assistant_turns"] == 1
    assert count_rows(path)["knowledge_events"] == 1
    oks = [o for o in outcomes if o[0] == "ok"]
    errs = [o for o in outcomes if o[0] == "err"]
    assert len(oks) == 1 and len(errs) == 1
    assert "TURN_SEQUENCE_CONFLICT" in str(errs[0][1])


def test_b11_b1_sequence_unique_recovery(tmp_path):
    api, path, store, sid = _setup(tmp_path)
    # 直接预置 turn_index=1，模拟预检查后存在并发序号占用
    ident1 = make_identity(api, session_id=sid, query="既有")
    h1 = request_hash(api, ident1)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT INTO assistant_turns(id,session_id,turn_index,request_key,request_hash,user_text,assistant_text,decision,content_hash,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            ("turn_preexisting01", sid, 1, "req-old-0001", h1, "既有", "答", "ANSWERABLE", "sha256:" + "1" * 64, "2026-12-23T12:00:00.000000Z"),
        )
        conn.commit()
    finally:
        conn.close()
    # 会话 last_turn_index 仍为 0（模拟不一致并发窗口），expected=0 放行至 INSERT 触发序号唯一约束
    ident = make_identity(api, session_id=sid, query="新请求")
    expect_error("TURN_SEQUENCE_CONFLICT", append_turn, api, store, sid, "user:alice", "新请求",
                 make_answer(api, "答"), ident, request_key="req-b11-seq01", expected_last_turn_index=0)
    assert count_rows(path)["assistant_turns"] == 1
    assert count_rows(path)["knowledge_events"] == 0


def test_b11_b1_request_key_unique_recovery_only_for_request_key(tmp_path):
    api, path, store, sid = _setup(tmp_path)
    ident = make_identity(api, session_id=sid, query="重放")
    h = request_hash(api, ident)
    created = "2026-12-23T12:00:00.000000Z"
    payload = {
        "hash_version": "turn-content/1", "session_id": sid, "owner_id": "user:alice",
        "turn_id": "turn_race0001", "turn_index": 1, "request_key": "req-b11-key01",
        "request_hash": h, "user_text": "重放", "assistant_text": "答", "decision": "ANSWERABLE",
        "refusal_reason": "", "model_id": "evo-0.5b", "adapter_id": "adapter-a", "readonly": False,
        "used_node_ids": [], "evidence_ids": [], "conflict_ids": [], "version_map": {}, "created_at": created,
    }
    ch = api.session_request.compute_turn_content_hash(payload)
    ev_payload = {
        "session_id": sid, "turn_id": "turn_race0001", "turn_index": 1,
        "turn_content_hash": ch, "persisted": True, "query": "重放",
    }
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT INTO assistant_turns(id,session_id,turn_index,request_key,request_hash,user_text,assistant_text,decision,model_id,adapter_id,content_hash,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            ("turn_race0001", sid, 1, "req-b11-key01", h, "重放", "答", "ANSWERABLE", "evo-0.5b", "adapter-a", ch, created),
        )
        conn.execute(
            "INSERT INTO knowledge_events(id,event_type,actor,target_type,target_id,payload,created_at) VALUES(?,?,?,?,?,?,?)",
            ("evt_ans_turn_race0001", "ASSISTANT_ANSWER", "assistant", "conversation", sid,
             api.canonical.canonical_json_v1(ev_payload).decode(), created),
        )
        conn.execute("UPDATE assistant_sessions SET last_turn_index=1 WHERE id=?", (sid,))
        conn.commit()
    finally:
        conn.close()
    # 绕过预查询，强制走 INSERT 的唯一约束恢复分支；仅 request_key 唯一约束允许重读恢复
    original = store.find_turn_by_request
    calls = {"n": 0}

    def miss_first_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return original(*args, **kwargs)

    store.find_turn_by_request = miss_first_once
    res = append_turn(api, store, sid, "user:alice", "重放", make_answer(api, "答"), ident,
                      request_key="req-b11-key01", expected_last_turn_index=0)
    assert attr(res, "replayed") is True
    assert count_rows(path)["assistant_turns"] == 1
    assert count_rows(path)["knowledge_events"] == 1


@pytest.mark.parametrize("message,expected_code", [
    ("UNIQUE constraint failed: assistant_turns.id", "TURN_PRIMARY_KEY_CONFLICT"),
    ("UNIQUE constraint failed: knowledge_events.id", "ASSISTANT_EVENT_PRIMARY_KEY_CONFLICT"),
    ("UNIQUE constraint failed: assistant_sessions.id", "OTHER_UNIQUE_CONSTRAINT"),
    ("FOREIGN KEY constraint failed", "FOREIGN_KEY_CONSTRAINT"),
    ("NOT NULL constraint failed: assistant_turns.user_text", "NOT_NULL_CONSTRAINT"),
    ("CHECK constraint failed: assistant_turns", "CHECK_CONSTRAINT"),
    ("some unrecognized sqlite failure", "UNCLASSIFIED_PERSISTENCE_ERROR"),
])
def test_b11_b2_constraint_exception_classification_not_replay(tmp_path, message, expected_code):
    api, path, store, sid = _setup(tmp_path)
    # 通过测试触发器伪造指定 sqlite 异常消息，验证分类器不将非目标唯一约束误判为序号/幂等恢复
    table, event = "assistant_turns", "INSERT"
    if "knowledge_events" in message:
        table, event = "knowledge_events", "INSERT"
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            f"CREATE TRIGGER trg_b11b2 BEFORE {event} ON {table} "
            f"BEGIN SELECT RAISE(ABORT, '{message.replace(chr(39), chr(39)*2)}'); END;"
        )
        conn.commit()
    finally:
        conn.close()
    ident = make_identity(api, session_id=sid, query="分类")
    with pytest.raises(Exception) as excinfo:
        append_turn(api, store, sid, "user:alice", "分类", make_answer(api), ident,
                    request_key="req-b11-cls01", expected_last_turn_index=0)
    exc = excinfo.value
    code = getattr(exc, "code", None) or getattr(exc, "error_code", None) or str(exc)
    text = f"{code} {getattr(exc, 'reason', '')}"
    assert "TURN_PERSISTENCE_ERROR" in text
    assert expected_code in text
    assert "IDEMPOTENCY_KEY_CONFLICT" not in text
    assert count_rows(path)["assistant_turns"] == 0
    assert count_rows(path)["knowledge_events"] == 0

def _run_crash_child(mode, path, sid, query, key, expected):
    import subprocess, sys
    from pathlib import Path
    child = Path(__file__).with_name("d3_b_crash_child.py")
    return subprocess.run(
        [sys.executable, str(child), mode, str(path), sid, query, key, str(expected)],
        capture_output=True, text=True, timeout=60,
    )


def test_b12_real_subprocess_crash_before_commit_rolls_back(tmp_path):
    api, path, store, sid = _setup(tmp_path)
    before = count_rows(path)
    proc = _run_crash_child("before_commit", path, sid, "崩溃前问题", "req-b12-pre001", 0)
    assert proc.returncode == 17, proc.stderr
    assert count_rows(path)["assistant_turns"] == before["assistant_turns"]
    assert count_rows(path)["knowledge_events"] == before["knowledge_events"]
    assert store.get_session(sid, "user:alice").last_turn_index == 0


def test_b12_real_subprocess_crash_after_commit_is_replayable(tmp_path):
    api, path, store, sid = _setup(tmp_path)
    before = count_rows(path)
    proc = _run_crash_child("after_commit", path, sid, "崩溃后问题", "req-b12-post01", 0)
    assert proc.returncode == 18, proc.stderr
    assert count_rows(path)["assistant_turns"] == before["assistant_turns"] + 1
    assert count_rows(path)["knowledge_events"] == before["knowledge_events"] + 1
    sid_obj = store.get_session(sid, "user:alice")
    assert sid_obj.last_turn_index == 1
    ident = make_identity(api, session_id=sid, query="崩溃后问题")
    res = append_turn(api, store, sid, "user:alice", "崩溃后问题", make_answer(api, "崩溃回答"), ident,
                      request_key="req-b12-post01", expected_last_turn_index=0)
    assert attr(res, "replayed") is True
    assert count_rows(path)["assistant_turns"] == before["assistant_turns"] + 1
    assert count_rows(path)["knowledge_events"] == before["knowledge_events"] + 1

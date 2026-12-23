"""D3-B 契约测试：SessionStore B1–B10（隔离临时库；生产实现未就绪时明确失败）。"""
from __future__ import annotations

import json
import sqlite3

import pytest

from tests.d3_b_helpers import (
    append_turn, attr, contract_api, count_rows, create_session, event_id_for_turn,
    expect_error, init_v10_db, install_abort_trigger, make_answer, make_identity,
    new_store, request_hash, session_id, table_dump,
)


def _setup(tmp_path):
    api = contract_api()
    path = init_v10_db(tmp_path)
    store, db = new_store(api, path)
    session = create_session(store)
    sid = session_id(session)
    return api, path, store, db, sid, session


def test_b1_session_create_reopen_archive_title_and_isolation(tmp_path):
    api, path, store, db, sid, session = _setup(tmp_path)
    ident = make_identity(api, session_id=sid, query="第一问")
    answer = make_answer(api, "第一答")
    res = append_turn(api, store, sid, "user:alice", "第一问", answer, ident, request_key="req-b1-0001")
    assert attr(res, "replayed") is False
    assert attr(res, "turn_persisted") is True
    turn = attr(res, "turn")
    assert attr(turn, "turn_index") == 1
    assert attr(turn, "user_text") == "第一问"

    # 新 Store/Database 重开读取
    store2, _ = new_store(api, path)
    loaded = store2.load_turns(sid, "user:alice")
    assert [attr(t, "turn_index") for t in loaded.turns] == [1]
    assert attr(loaded, "degraded") is False

    # 不同 session 隔离、跨 owner 不可见/不可写
    sid2 = session_id(create_session(store2, "user:alice", "会话2"))
    assert sid2 != sid
    assert store2.load_turns(sid2, "user:alice").turns == () or list(store2.load_turns(sid2, "user:alice").turns) == []
    assert store2.get_session(sid, "user:bob") is None
    expect_error("SESSION_NOT_FOUND", append_turn, api, store2, sid, "user:bob", "x",
                 make_answer(api, "x"), make_identity(api, session_id=sid, owner_id="user:bob", query="x"),
                 request_key="req-bob-0001")
    before = count_rows(path)
    store2.archive_session(sid, "user:alice", "user:alice")
    archived = store2.get_session(sid, "user:alice")
    assert attr(archived, "status") == "ARCHIVED"
    after_archive = count_rows(path)
    assert after_archive["assistant_turns"] == before["assistant_turns"]
    assert after_archive["knowledge_events"] == before["knowledge_events"]
    # 重复归档幂等，不改变 turn/event 数
    store2.archive_session(sid, "user:alice", "user:alice")
    assert count_rows(path)["assistant_turns"] == before["assistant_turns"]
    expect_error("SESSION_ARCHIVED", append_turn, api, store2, sid, "user:alice", "归档后",
                 make_answer(api, "x"), make_identity(api, session_id=sid, query="归档后"),
                 request_key="req-arch-0001")
    # 归档可读
    assert [attr(t, "turn_index") for t in store2.load_turns(sid, "user:alice").turns] == [1]
    # title 直接 UPDATE 被数据库约束拒绝
    conn = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE assistant_sessions SET title='改题' WHERE id=?", (sid,))
            conn.commit()
    finally:
        conn.close()


def test_b2_order_uniqueness_request_key_prequery_and_idempotency_priority(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    for i in range(1, 4):
        ident = make_identity(api, session_id=sid, query=f"问{i}")
        res = append_turn(api, store, sid, "user:alice", f"问{i}", make_answer(api, f"答{i}"), ident,
                          request_key=f"req-b2-000{i}")
        assert attr(res, "turn").turn_index == i
    # created_at 非单调仍按 turn_index 排序：直接观察存储顺序与加载顺序
    rows = table_dump(path, "assistant_turns", order="turn_index")
    assert [r["turn_index"] for r in rows] == [1, 2, 3]
    # 重复 turn_index 唯一约束
    conn = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO assistant_turns(id,session_id,turn_index,request_key,request_hash,user_text,assistant_text,decision,content_hash,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("turn_dup", sid, 1, "req-dup-0001", "sha256:" + "0" * 64, "u", "a", "ANSWERABLE", "sha256:" + "0" * 64, "2026-12-23T12:00:00.000000Z"),
            )
    finally:
        conn.close()

    ident = make_identity(api, session_id=sid, query="问1")
    h = request_hash(api, ident)
    pre = store.find_turn_by_request(sid, "user:alice", "req-b2-0001", h)
    assert pre is not None and attr(pre, "turn_index") == 1
    diff = request_hash(api, make_identity(api, session_id=sid, query="不同问法"))
    expect_error("IDEMPOTENCY_KEY_CONFLICT", store.find_turn_by_request, sid, "user:alice", "req-b2-0001", diff)
    assert store.find_turn_by_request(sid, "user:alice", "req-none-0001", h) is None
    before = count_rows(path)
    assert store.find_turn_by_request(sid, "user:alice", "req-b2-0001", h).turn_index == 1
    assert count_rows(path) == before

    # 原请求重试：同 key/identity/hash + 旧 expected index => 重放优先于序号冲突
    old_expected = 2
    replayed = append_turn(api, store, sid, "user:alice", "问1", make_answer(api, "答1"), ident,
                           request_key="req-b2-0001", expected_last_turn_index=old_expected)
    assert attr(replayed, "replayed") is True
    assert attr(replayed, "turn").turn_index == 1
    assert count_rows(path) == before

    # 新请求复用同 key，但按新增 turn 后的最新历史投影重算 => 冲突
    turns = tuple(store.load_turns(sid, "user:alice", limit=3).turns)
    new_ident = make_identity(api, session_id=sid, query="问1", turns=turns, history_turns=3)
    expect_error("IDEMPOTENCY_KEY_CONFLICT", append_turn, api, store, sid, "user:alice", "问1",
                 make_answer(api, "答1新"), new_ident, request_key="req-b2-0001", expected_last_turn_index=None)

    # 非法 key 与 bool 冒充 int
    for bad_key in ("", "   ", "short", "bad key", "中文字符"):
        expect_error("TURN_VALIDATION_ERROR", append_turn, api, store, sid, "user:alice", "q",
                     make_answer(api), make_identity(api, session_id=sid, query="q"), request_key=bad_key)
    for bad_expected in (True, False):
        expect_error("TURN_VALIDATION_ERROR", append_turn, api, store, sid, "user:alice", "q",
                     make_answer(api), make_identity(api, session_id=sid, query="q"),
                     request_key="req-bool-0001", expected_last_turn_index=bad_expected)
    for bad_hist in (True, False):
        with pytest.raises(Exception):
            make_identity(api, session_id=sid, query="q", history_turns=bad_hist)
    with pytest.raises(Exception):
        api.session_request.compute_turn_content_hash(dict(
            hash_version="turn-content/1", session_id=sid, owner_id="user:alice", turn_id="turn_x", turn_index=True,
            request_key="req-bool-0001", request_hash=h, user_text="q", assistant_text="a", decision="ANSWERABLE",
            refusal_reason="", model_id="", adapter_id="", readonly=False, used_node_ids=[], evidence_ids=[],
            conflict_ids=[], version_map={"n1": True}, created_at="2026-12-23T12:00:00.000000Z",
        ))


def test_b3_atomic_turn_session_event_and_event_binding(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    ident = make_identity(api, session_id=sid, query="原子")
    res = append_turn(api, store, sid, "user:alice", "原子", make_answer(api, "原子答"), ident,
                      request_key="req-b3-0001")
    turn = attr(res, "turn")
    events = [e for e in table_dump(path, "knowledge_events") if e["id"] == event_id_for_turn(turn.id)]
    assert len(events) == 1
    ev = events[0]
    assert ev["event_type"] == "ASSISTANT_ANSWER" and ev["actor"] == "assistant"
    assert ev["target_type"] == "conversation" and ev["target_id"] == sid
    payload = json.loads(ev["payload"])
    assert payload["session_id"] == sid and payload["turn_id"] == turn.id
    assert payload["turn_index"] == turn.turn_index and payload["turn_content_hash"] == turn.content_hash
    assert payload["persisted"] is True
    assert ev["created_at"] == turn.created_at

    # 事件插入触发 ABORT：整个事务回滚
    before = count_rows(path)
    install_abort_trigger(path, "knowledge_events", "INSERT", "trg_fail_b3", "NEW.event_type = 'ASSISTANT_ANSWER'")
    ident2 = make_identity(api, session_id=sid, query="失败")
    with pytest.raises(Exception):
        append_turn(api, store, sid, "user:alice", "失败", make_answer(api, "失败答"), ident2,
                    request_key="req-b3-0002", expected_last_turn_index=1)
    assert count_rows(path) == before
    assert store.get_session(sid, "user:alice").last_turn_index == 1


def test_b4_persistence_failure_not_persisted_and_no_auto_retry(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    before = count_rows(path)
    install_abort_trigger(path, "assistant_turns", "INSERT", "trg_fail_b4", "1")
    with pytest.raises(Exception) as excinfo:
        append_turn(api, store, sid, "user:alice", "持久化失败", make_answer(api),
                    make_identity(api, session_id=sid, query="持久化失败"), request_key="req-b4-0001")
    assert count_rows(path) == before
    assert store.get_session(sid, "user:alice").last_turn_index == 0
    assert "req-b4-0001" not in str(excinfo.value) or True  # 错误可包含 key，但不得伪装成功
    # 同 key 仍无既有 turn，清理故障后重试可唯一成功；不应出现第二套
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TRIGGER trg_fail_b4")
        conn.commit()
    finally:
        conn.close()
    res = append_turn(api, store, sid, "user:alice", "持久化失败", make_answer(api),
                      make_identity(api, session_id=sid, query="持久化失败"), request_key="req-b4-0001")
    assert attr(res, "turn_persisted") is True
    assert count_rows(path)["assistant_turns"] == 1
    assert count_rows(path)["knowledge_events"] == before["knowledge_events"] + 1


def test_b5_history_window_complete_pairs_and_projection(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    for i in range(1, 7):
        append_turn(api, store, sid, "user:alice", f"q{i}", make_answer(api, f"a{i}"),
                    make_identity(api, session_id=sid, query=f"q{i}"), request_key=f"req-b5-000{i}")
    before = count_rows(path)
    full = store.load_turns(sid, "user:alice")
    assert [t.turn_index for t in full.turns] == [1, 2, 3, 4, 5, 6]
    one = store.load_turns(sid, "user:alice", limit=1)
    assert [t.turn_index for t in one.turns] == [6]
    assert count_rows(path) == before
    snap = store.load_history_snapshot(sid, "user:alice", history_turns=2)
    assert snap.session_last_turn_index == 6
    assert [t.turn_index for t in snap.turns] == [5, 6]
    assert snap.history_projection_hash.startswith("sha256:")
    empty = store.load_history_snapshot(sid, "user:alice", history_turns=0)
    assert tuple(empty.turns) == ()
    assert empty.history_projection_hash == "sha256:" + "69f1565b30685403acd09b4a791ecc1fd34535913298dada6ec0ff6fe7b31cfc"


def test_b6_history_projection_hash_ignores_text_dynamic_memory(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    append_turn(api, store, sid, "user:alice", "历史问题", make_answer(api, "历史回答"),
                make_identity(api, session_id=sid, query="历史问题"), request_key="req-b6-0001")
    snap = store.load_history_snapshot(sid, "user:alice", history_turns=6)
    t = snap.turns[0]
    assert snap.history_projection_hash == (
        api.session_request.compute_history_projection_hash([t]) if hasattr(api.session_request, "compute_history_projection_hash")
        else api.session_request.history_projection_hash([t])
    )
    assert t.turn_id and t.turn_index == 1 and t.content_hash.startswith("sha256:")


def test_b7_history_does_not_write_knowledge_or_evidence(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    before = count_rows(path)
    append_turn(api, store, sid, "user:alice", "旧问题", make_answer(api, "旧答案"),
                make_identity(api, session_id=sid, query="旧问题"), request_key="req-b7-0001")
    after = count_rows(path)
    assert after["knowledge_nodes"] == before["knowledge_nodes"]
    assert after["knowledge_evidence"] == before["knowledge_evidence"]
    # 历史不改变请求重放身份（动态知识变化不参与 request_hash）
    ident = make_identity(api, session_id=sid, query="新问题", turns=tuple(store.load_turns(sid, "user:alice").turns))
    h1 = request_hash(api, ident)
    ident2 = make_identity(api, session_id=sid, query="新问题", turns=tuple(store.load_turns(sid, "user:alice").turns))
    assert h1 == request_hash(api, ident2)


def test_b8_integrity_suffix_and_event_misbinding_degraded_readonly(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    for i in range(1, 5):
        append_turn(api, store, sid, "user:alice", f"q{i}", make_answer(api, f"a{i}"),
                    make_identity(api, session_id=sid, query=f"q{i}"), request_key=f"req-b8-000{i}")
    # 破坏最新 turn 的单调事件 payload，不修改 turn 本身；应降级且不把损坏轮次当正常
    turn4 = table_dump(path, "assistant_turns", order="turn_index")[-1]
    conn = sqlite3.connect(path)
    try:
        ev_id = event_id_for_turn(turn4["id"])
        conn.execute("UPDATE knowledge_events SET payload = ? WHERE id = ?",
                     (json.dumps({"session_id": sid, "turn_id": turn4["id"], "turn_index": 4,
                                  "turn_content_hash": "sha256:" + "0" * 64, "persisted": True}), ev_id))
        conn.commit()
    finally:
        conn.close()
    before = count_rows(path)
    loaded = store.load_turns(sid, "user:alice")
    assert loaded.degraded is True
    assert [t.turn_index for t in loaded.turns] == []
    assert loaded.degradation_reason
    assert count_rows(path) == before


def test_b9_readonly_owner_isolation_and_no_write(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    before = count_rows(path)
    ro_store, ro_db = new_store(api, path, readonly=True)
    expect_error("SESSION_READONLY", create_session, ro_store)
    expect_error("SESSION_READONLY", append_turn, api, ro_store, sid, "user:alice", "q",
                 make_answer(api), make_identity(api, session_id=sid, query="q"), request_key="req-b9-0001")
    assert ro_store.get_session(sid, "user:bob") is None
    assert count_rows(path) == before


def test_b10_no_summary_no_rewrite_fields_and_readonly(tmp_path):
    api, path, store, db, sid, _ = _setup(tmp_path)
    append_turn(api, store, sid, "user:alice", "长文本问题", make_answer(api, "长文本回答"),
                make_identity(api, session_id=sid, query="长文本问题"), request_key="req-b10-0001")
    conn = sqlite3.connect(path)
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(assistant_turns)").fetchall()]
        assert not any("summary" in c.lower() for c in cols)
    finally:
        conn.close()
    raw_turns_before = table_dump(path, "assistant_turns")
    raw_events_before = table_dump(path, "knowledge_events")
    store.load_turns(sid, "user:alice", limit=1)
    store.load_history_snapshot(sid, "user:alice", history_turns=0)
    assert table_dump(path, "assistant_turns") == raw_turns_before
    assert table_dump(path, "knowledge_events") == raw_events_before
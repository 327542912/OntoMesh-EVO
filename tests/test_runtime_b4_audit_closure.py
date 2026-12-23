"""M6-B4：审计闭环验收/加固（不修改 A4 已冻结 DTO/枚举/接口）。

覆盖：
- 五态回答（ANSWERABLE/CONFLICT/INSUFFICIENT_EVIDENCE/NOT_FOUND/NOT_ADMITTED）逐字段 A4 追溯；
- 旧写路径（repo.add_event）与可选 AuditSinkAdapter(KNOWLEDGE) 路径事件一致；
- D3-B 持久会话回答事件与 turn 行、content_hash、重放不重复写入一致；
- 只读模式零写入（含真实研究库查询只读）；
- D3-C 个人任务事件不被 A4 KNOWLEDGE 混入、不新增 AuditSource。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant.runtime import AssistantRuntime
from audit.audit_port import (
    AuditPersistence, AuditQueryRequest, AuditSource, parse_utc_timestamp,
)
from cognitive.audit_query_adapter import AuditQueryAdapter
from cognitive.audit_sink_adapter import AuditSinkAdapter
from cognitive.memory_port import AnswerDecision
from cognitive.memory_reader_adapter import MemoryReaderAdapter
from cognitive.personal_task_store import PersonalTaskStore
from cognitive.service import OntoMeshMemory
from cognitive.session_store import SessionStore
from cognitive.session_request import SessionError
from core.config import Config
from core.types import Evidence
from memory.database import Database
from memory.repository import utc_now
from model.adapter import EchoAdapter

ROOT = Path(__file__).resolve().parent.parent
REAL_DB = ROOT / "data" / "ontomesh_evo.db"
REAL_DB_SHA256 = "e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad"

_LEGACY_KEYS = {
    "query", "decision", "status", "used_node_ids", "evidence_ids",
    "conflict_ids", "version_map", "refusal_reason", "model_id", "adapter", "readonly",
}
_SESSION_KEYS = _LEGACY_KEYS | {
    "session_id", "turn_id", "turn_index", "turn_content_hash", "persisted",
}


class CounterEcho(EchoAdapter):
    def __init__(self):
        super().__init__()
        self.load_calls = 0
        self.generate_calls = 0

    def load(self):
        self.load_calls += 1
        super().load()

    def generate(self, messages, max_new_tokens=256, temperature=0.7, **kwargs):
        self.generate_calls += 1
        return super().generate(messages, max_new_tokens=max_new_tokens,
                                temperature=temperature, **kwargs)


def _mem(tmp_path, name: str) -> OntoMeshMemory:
    return OntoMeshMemory(Config(db_path=tmp_path / f"b4_{name}.db", confidence_threshold=0.60))


def _ev(mem: OntoMeshMemory, eid: str, text: str = "证据摘要") -> Evidence:
    return mem.repo.add_evidence(Evidence(
        id=eid, source_type="DOCUMENT", source_ref=f"doc://b4/{eid}", excerpt=text,
        license="internal-b4", content_hash="sha256:b4-evidence", created_at=utc_now(),
    ))


def _node(mem: OntoMeshMemory, title: str, content: str, evidence_ids: list[str], *,
          confidence: float = 0.9, expected: str = "VALIDATED"):
    n = mem.nodes.create_node("FACT", title, content, confidence, evidence_ids)
    stored = mem.repo.get_node(n.id)
    assert stored is not None and stored.status == expected
    return stored


def _answer_events(mem_or_port):
    return AuditQueryAdapter(mem_or_port).list_by_source(
        AuditSource.KNOWLEDGE,
        AuditQueryRequest(event_types=("ASSISTANT_ANSWER",), limit=1000),
    ).events


def _expected_payload(res, query: str) -> dict:
    return {
        "query": query,
        "decision": res.decision.value,
        "status": res.status,
        "used_node_ids": [h.node_id for h in res.used_hits],
        "evidence_ids": [c.evidence_id for c in res.citations],
        "conflict_ids": [c.relation_id for c in res.conflicts],
        "version_map": res.versions,
        "refusal_reason": res.refusal_reason,
        "model_id": res.model_id,
        "adapter": res.adapter_id,
        "readonly": res.readonly,
    }


def _assert_audit_event(mem: OntoMeshMemory, res, query: str, *, keys=_LEGACY_KEYS):
    events = _answer_events(mem)
    assert len(events) == 1
    evt = events[0]
    assert set(evt.details) == keys
    assert evt.event_type == "ASSISTANT_ANSWER" and evt.actor == "assistant"
    assert evt.target_type == "conversation" and evt.target_id == "cli-session"
    expected = _expected_payload(res, query)
    for k, v in expected.items():
        assert evt.details[k] == v, k
    assert evt.details["used_node_ids"] == [h.node_id for h in res.used_hits]
    assert evt.details["evidence_ids"] == [c.evidence_id for c in res.citations]
    assert evt.details["conflict_ids"] == [c.relation_id for c in res.conflicts]
    assert evt.details["version_map"] == res.versions
    assert evt.raw_payload["payload"] == evt.details
    assert evt.raw_payload["id"] == evt.source_event_id
    assert parse_utc_timestamp(evt.timestamp)
    # list_by_target 与 get_event 均可查回同一事件
    by_target = AuditQueryAdapter(mem).list_by_target("conversation", "cli-session").events
    assert any(e.event_id == evt.event_id for e in by_target)
    fetched = AuditQueryAdapter(mem).get_event(evt.event_id)
    assert fetched is not None and fetched.event_id == evt.event_id
    return evt


# ---------------- 五态回答审计闭环 ----------------
def _build_decision_case(tmp_path, name: str):
    mem = _mem(tmp_path, name)
    if name == "answerable":
        e1 = _ev(mem, "ev_b4_ans1", "B4 可回答证据")
        _node(mem, "B4可回答主题", "B4可回答事实正文", [e1.id])
        return mem, "B4可回答主题", AnswerDecision.ANSWERABLE
    if name == "conflict":
        e1 = _ev(mem, "ev_b4_c1", "冲突证据1")
        e2 = _ev(mem, "ev_b4_c2", "冲突证据2")
        a = _node(mem, "B4冲突主题", "B4冲突说法A", [e1.id])
        b = _node(mem, "B4冲突主题", "B4冲突说法B", [e2.id])
        rel = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [e1.id, e2.id], actor="user:alice")
        assert rel.status == "ACTIVE"
        return mem, "B4冲突主题", AnswerDecision.CONFLICT
    if name == "insufficient":
        e1 = _ev(mem, "ev_b4_i1", "即将缺失的证据")
        _node(mem, "B4缺证据主题", "B4缺证据正文", [e1.id])
        # 模拟证据丢失：准入节点引用的证据不可读
        with mem.db.transaction() as conn:
            conn.execute("DELETE FROM evidence WHERE id=?", (e1.id,))
        return mem, "B4缺证据主题", AnswerDecision.INSUFFICIENT_EVIDENCE
    if name == "not_found":
        _ev(mem, "ev_b4_nf", "无关证据")
        return mem, "B4完全不存在的问题主题ZZZ", AnswerDecision.NOT_FOUND
    if name == "not_admitted":
        e1 = _ev(mem, "ev_b4_na", "候选证据")
        _node(mem, "B4候选主题", "B4候选正文", [e1.id], confidence=0.2, expected="CANDIDATE")
        return mem, "B4候选主题", AnswerDecision.NOT_ADMITTED
    raise AssertionError(name)


@pytest.mark.parametrize("case_name", ["answerable", "conflict", "insufficient", "not_found", "not_admitted"])
def test_b4_every_decision_traceable_via_a4_audit_query(tmp_path, case_name):
    mem, query, expected = _build_decision_case(tmp_path, case_name)
    adapter = CounterEcho()
    rt = AssistantRuntime(mem, adapter, top_k=5, history_turns=0)
    res = rt.answer(query)
    assert res.decision == expected and res.status == expected.value
    assert res.readonly is False and res.adapter_id == "echo"
    if expected == AnswerDecision.ANSWERABLE:
        assert adapter.generate_calls == 1
    else:
        assert adapter.generate_calls == 0  # 非可回答状态不调用模型、不伪造引用
    evt = _assert_audit_event(mem, res, query)
    assert evt.details["readonly"] is False
    if expected == AnswerDecision.NOT_FOUND:
        assert evt.details["used_node_ids"] == [] and evt.details["evidence_ids"] == []
    if expected == AnswerDecision.CONFLICT:
        assert evt.details["conflict_ids"] and evt.details["version_map"]
    if expected == AnswerDecision.INSUFFICIENT_EVIDENCE:
        assert evt.details["refusal_reason"] == "missing_evidence"
    # 全库生命周期事件也都能通过 A4 知识来源查询
    all_events = AuditQueryAdapter(mem).list_by_source(
        AuditSource.KNOWLEDGE, AuditQueryRequest(limit=1000),
    ).events
    assert any(e.event_type == "ASSISTANT_ANSWER" and e.event_id == evt.event_id for e in all_events)


def test_b4_legacy_writable_answer_event_count_increments_exactly_once(tmp_path):
    mem, query, expected = _build_decision_case(tmp_path, "answerable")
    rt = AssistantRuntime(mem, CounterEcho(), history_turns=0)
    before = len(_answer_events(mem))
    r1 = rt.answer(query)
    r2 = rt.answer("B4可回答主题")
    events = _answer_events(mem)
    assert len(events) == before + 2
    assert [e.source_event_id for e in events] != ["", ""]
    assert len({e.event_id for e in events}) == len(events)
    assert r1.decision == r2.decision == expected


# ---------------- AuditSinkAdapter 加固路径 ----------------
def test_b4_optional_audit_sink_writes_same_event_without_modifying_a4_contract(tmp_path):
    mem, query, expected = _build_decision_case(tmp_path, "answerable")
    sink = AuditSinkAdapter(AuditSource.KNOWLEDGE, mem.db)
    assert sink.source == AuditSource.KNOWLEDGE and sink.persistence == AuditPersistence.PERSISTED
    rt = AssistantRuntime(mem, CounterEcho(), history_turns=0, audit_sink=sink)
    assert rt.audit_sink is sink
    res = rt.answer(query)
    assert res.decision == expected
    evt = _assert_audit_event(mem, res, query)
    assert evt.persistence == AuditPersistence.PERSISTED
    # 只读模式下即便提供 sink 也绝不写库
    path = mem.db.path
    before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    before_count = len(_answer_events(mem))
    ro_db = Database(path, readonly=True)
    ro_repo = __import__("memory.repository", fromlist=["Repository"]).Repository(ro_db)
    shim = SimpleNamespace(repo=ro_repo)
    ro_sink = AuditSinkAdapter(AuditSource.KNOWLEDGE, path)  # 构造本身不写库
    ro_rt = AssistantRuntime(shim, CounterEcho(), read_port=MemoryReaderAdapter(shim),
                             history_turns=0, audit_sink=ro_sink)
    assert ro_rt.read_only is True
    ro_res = ro_rt.answer(query)
    assert ro_res.readonly is True
    assert len(_answer_events(mem)) == before_count
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before_hash


def test_b4_audit_sink_rejects_non_knowledge_source_and_readonly_writes_rejected(tmp_path):
    mem, _query, _expected = _build_decision_case(tmp_path, "answerable")
    # 单源 sink 的非 KNOWLEDGE 来源不能接入 AssistantRuntime（不修改 A4 枚举/接口）
    task_sink = AuditSinkAdapter(AuditSource.LEARNING_TASK, mem.db)
    with pytest.raises(ValueError):
        AssistantRuntime(mem, CounterEcho(), audit_sink=task_sink)
    assert "LEARNING_TASK" in {s.name for s in AuditSource}
    # 只读 Database 不允许创建持久化 sink；Runtime 只读模式仍可查询且零写入
    ro_path = tmp_path / "b4_ro_sink.db"
    ro_path.write_bytes(mem.db.path.read_bytes())
    ro_db = Database(ro_path, readonly=True)
    with pytest.raises(Exception):
        AuditSinkAdapter(AuditSource.KNOWLEDGE, ro_db)
    before = ro_path.read_bytes()
    ro_repo = __import__("memory.repository", fromlist=["Repository"]).Repository(ro_db)
    shim = SimpleNamespace(repo=ro_repo)
    rt = AssistantRuntime(shim, CounterEcho(), read_port=MemoryReaderAdapter(shim), history_turns=0)
    res = rt.answer("B4可回答主题")
    assert res.readonly is True and res.decision == AnswerDecision.ANSWERABLE
    assert ro_path.read_bytes() == before


# ---------------- D3-B 会话持久化回答与审计闭环 ----------------
def test_b4_session_persisted_answer_audit_matches_turn_and_replay_no_duplicate(tmp_path):
    mem = _mem(tmp_path, "session")
    e1 = _ev(mem, "ev_b4_sess1", "B4 会话证据")
    _node(mem, "B4会话主题", "B4会话事实正文", [e1.id])
    store = SessionStore(mem.db)
    sess = store.create_session("user:alice", "B4 审计会话")
    rt = AssistantRuntime(mem, CounterEcho(), session_store=store, session_id=sess.id,
                          owner_id="user:alice", history_turns=6)
    res = rt.answer("B4会话主题", request_key="b4-sess-req-0001")
    assert res.turn_persisted is True and res.replayed is False and res.turn_id
    events = _answer_events(mem)
    assert len(events) == 1
    evt = events[0]
    assert evt.event_id == f"knowledge:evt_ans_{res.turn_id}"
    assert evt.source_event_id == f"evt_ans_{res.turn_id}"
    assert evt.target_type == "conversation" and evt.target_id == sess.id
    assert set(evt.details) == _SESSION_KEYS
    exp = _expected_payload(res, "B4会话主题")
    for k, v in exp.items():
        assert evt.details[k] == v, k
    turns = store.load_turns(sess.id, "user:alice").turns
    assert len(turns) == 1
    turn = turns[0]
    assert turn.id == res.turn_id and turn.turn_index == 1
    assert turn.content_hash == evt.details["turn_content_hash"]
    assert evt.details["session_id"] == sess.id
    assert evt.details["turn_id"] == turn.id and evt.details["turn_index"] == 1
    assert evt.details["persisted"] is True and evt.details["readonly"] is False
    assert evt.raw_payload["payload"] == evt.details and parse_utc_timestamp(evt.timestamp)
    # 同一 request_key 重放：新 Runtime 实例（模拟重启/响应丢失）按该轮之前历史快照重放原结果，
    # 不误报哈希冲突、不新增事件/轮次
    rt2 = AssistantRuntime(mem, CounterEcho(), session_store=store, session_id=sess.id,
                           owner_id="user:alice", history_turns=6)
    replay = rt2.answer("B4会话主题", request_key="b4-sess-req-0001")
    assert replay.replayed is True and replay.turn_id == res.turn_id
    assert replay.turn_persisted is True and replay.text == res.text
    assert len(_answer_events(mem)) == 1
    assert len(store.load_turns(sess.id, "user:alice").turns) == 1
    # 后续新增一轮后重放旧 request_key 仍返回原轮次，不追加审计
    r2 = rt2.answer("B4第二轮无依据问题", request_key="b4-sess-req-0002")
    assert r2.turn_persisted is True and r2.turn_id != res.turn_id
    replay_old = rt2.answer("B4会话主题", request_key="b4-sess-req-0001")
    assert replay_old.replayed is True and replay_old.turn_id == res.turn_id
    assert len(_answer_events(mem)) == 2
    assert len(store.load_turns(sess.id, "user:alice").turns) == 2
    # 同一 request_key 不同 query 必须冲突且零新增
    before_events = len(_answer_events(mem))
    with pytest.raises(SessionError) as ei:
        rt2.answer("B4会话主题但查询被篡改", request_key="b4-sess-req-0001")
    assert ei.value.code == "IDEMPOTENCY_KEY_CONFLICT"
    assert len(_answer_events(mem)) == before_events
    assert len(store.load_turns(sess.id, "user:alice").turns) == 2
    by_target = AuditQueryAdapter(mem).list_by_target("conversation", sess.id).events
    assert by_target[0].event_id == evt.event_id
    assert len(by_target) == 2


def test_b4_session_readonly_mode_never_appends_turn_or_audit(tmp_path):
    mem = _mem(tmp_path, "session_ro")
    e1 = _ev(mem, "ev_b4_sro", "B4 只读会话证据")
    _node(mem, "B4只读会话主题", "B4只读会话事实", [e1.id])
    store = SessionStore(mem.db)
    sess = store.create_session("user:alice", "只读")
    before_events = len(_answer_events(mem))
    rt = AssistantRuntime(mem, CounterEcho(), session_store=store, session_id=sess.id,
                          owner_id="user:alice", read_only=True, history_turns=6)
    res = rt.answer("B4只读会话主题", request_key="b4-sro-0001")
    assert res.readonly is True and res.turn_persisted is False
    assert len(_answer_events(mem)) == before_events
    assert store.get_session(sess.id, "user:alice").last_turn_index == 0
    assert store.load_turns(sess.id, "user:alice").turns == ()
    assert rt._log is not None  # 只读路径直接提前返回，不触发审计写入


# ---------------- A4 来源边界与真实研究库 ----------------
def test_b4_personal_task_events_do_not_leak_into_a4_knowledge_and_no_new_audit_source(tmp_path):
    mem = _mem(tmp_path, "task_isolation")
    e1 = _ev(mem, "ev_b4_task", "B4 任务证据")
    tasks = PersonalTaskStore(mem.db)
    created = tasks.create_task(owner_id="user:alice", title="B4 隔离任务", description="",
                                priority=50, due_at=None, actor="user:alice")
    task = created.task
    task2 = tasks.change_task_status(task_id=task.id, owner_id="user:alice", actor="user:alice",
                                     expected_version=task.version, to_status="IN_PROGRESS", reason="开始")
    assert task2.task.status == "IN_PROGRESS"
    with mem.db.cursor() as conn:
        conn.execute("SELECT COUNT(*) FROM knowledge_events").fetchone()
        knowledge_events = [tuple(r) for r in conn.execute(
            "SELECT id,event_type,target_type,target_id FROM knowledge_events ORDER BY rowid"
        ).fetchall()]
        task_events = [tuple(r) for r in conn.execute(
            "SELECT id,event_type FROM personal_task_events ORDER BY rowid"
        ).fetchall()]
    assert task_events and not any(e[1].startswith("TASK_") for e in knowledge_events)
    # A4 冻结枚举未被 D3 扩展
    assert {s.name for s in AuditSource} == {
        "KNOWLEDGE", "LEARNING_TASK", "TRAINING_JOB", "MODEL_VERSION", "TEACHER_REVIEW", "TOOL_AUDIT",
    }
    a4_events = _answer_events(mem)
    assert list(a4_events) == []


def test_b4_real_research_db_readonly_audit_query_and_hash_unchanged(tmp_path):
    before = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    assert before == REAL_DB_SHA256
    db = Database(REAL_DB, readonly=True)
    aq = AuditQueryAdapter(db)
    result = aq.list_by_source(AuditSource.KNOWLEDGE, AuditQueryRequest(limit=5000))
    assert len(result.events) == 84
    assert all(parse_utc_timestamp(e.timestamp) for e in result.events)
    assert not (REAL_DB.parent / (REAL_DB.name + "-wal")).exists()
    assert not (REAL_DB.parent / (REAL_DB.name + "-shm")).exists()
    assert hashlib.sha256(REAL_DB.read_bytes()).hexdigest() == before
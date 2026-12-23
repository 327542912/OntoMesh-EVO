"""M6-B3：记忆生命周期端到端测试（L1 候选 → L2 准入 → L3 修订 → L4 重新校验 → L5 冲突 → L6 解除）。

边界：
- 只在临时库执行状态变更，真实研究库只读验证；
- 不新增 schema、不改 A4 契约、不绕过节点/关系既有的状态机与校验；
- 使用 EchoAdapter 计数包装；验证决策、消息、引用、版本、关系状态、历史追溯与 A4 审计闭环。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant.runtime import AssistantRuntime
from audit.audit_port import AuditQueryRequest, AuditSource, parse_utc_timestamp
from cognitive.audit_query_adapter import AuditQueryAdapter
from cognitive.memory_port import AnswerDecision
from cognitive.memory_reader_adapter import MemoryReaderAdapter
from cognitive.service import OntoMeshMemory
from core.config import Config
from core.types import Evidence
from memory.database import Database
from memory.repository import Repository, utc_now
from model.adapter import EchoAdapter

ROOT = Path(__file__).resolve().parent.parent
REAL_DB = ROOT / "data" / "ontomesh_evo.db"

_AUDIT_PAYLOAD_KEYS = {
    "query", "decision", "status", "used_node_ids", "evidence_ids",
    "conflict_ids", "version_map", "refusal_reason", "model_id", "adapter", "readonly",
}


class RecordingEchoAdapter(EchoAdapter):
    def __init__(self):
        super().__init__()
        self.load_calls = 0
        self.generate_calls = 0
        self.calls: list[list[dict[str, str]]] = []

    def load(self) -> None:
        self.load_calls += 1
        super().load()

    def generate(self, messages, max_new_tokens=256, temperature=0.7, **kwargs):
        self.generate_calls += 1
        self.calls.append(messages)
        return super().generate(messages, max_new_tokens=max_new_tokens,
                                temperature=temperature, **kwargs)


def _mem(tmp_path, name: str) -> OntoMeshMemory:
    return OntoMeshMemory(Config(db_path=tmp_path / f"b3_{name}.db", confidence_threshold=0.60))


def _add_ev(mem: OntoMeshMemory, evidence_id: str, *, source_ref: str, excerpt: str,
            license: str = "internal-b3", source_type: str = "DOCUMENT",
            content_hash: str = "sha256:b3-evidence") -> Evidence:
    ev = Evidence(
        id=evidence_id, source_type=source_type, source_ref=source_ref, excerpt=excerpt,
        license=license, content_hash=content_hash, created_at=utc_now(),
    )
    return mem.repo.add_evidence(ev)


def _add_node(mem: OntoMeshMemory, title: str, content: str, evidence_ids: list[str], *,
              confidence: float = 0.9, expected_status: str = "VALIDATED"):
    node = mem.nodes.create_node("FACT", title, content, confidence, evidence_ids)
    stored = mem.repo.get_node(node.id)
    assert stored is not None and stored.status == expected_status
    return stored


def _audit_answers(mem: OntoMeshMemory):
    return AuditQueryAdapter(mem).list_by_source(
        AuditSource.KNOWLEDGE,
        AuditQueryRequest(event_types=("ASSISTANT_ANSWER",), limit=1000),
    ).events


def _answer(mem: OntoMeshMemory, query: str):
    """执行一次可写临时库回答，并逐字段核对 A4 审计事件与 AnswerResult 一致。"""
    before_ids = {e.event_id for e in _audit_answers(mem)}
    adapter = RecordingEchoAdapter()
    rt = AssistantRuntime(mem, adapter, top_k=5, history_turns=0)
    res = rt.answer(query)
    after = _audit_answers(mem)
    new_events = [e for e in after if e.event_id not in before_ids]
    assert len(new_events) == 1
    evt = new_events[0]
    assert set(evt.details) == _AUDIT_PAYLOAD_KEYS
    expected_payload = {
        "query": query,
        "decision": res.decision.value,
        "status": res.status,
        "used_node_ids": [h.node_id for h in res.used_hits],
        "evidence_ids": [c.evidence_id for c in res.citations],
        "conflict_ids": [c.relation_id for c in res.conflicts],
        "version_map": res.versions,
        "refusal_reason": res.refusal_reason,
        "model_id": res.model_id,
        "adapter": "echo",
        "readonly": False,
    }
    assert res.readonly is False and res.adapter_id == "echo"
    assert evt.event_type == "ASSISTANT_ANSWER"
    assert evt.actor == "assistant" and evt.target_type == "conversation" and evt.target_id == "cli-session"
    assert evt.details == expected_payload
    assert evt.details["readonly"] is False
    assert evt.raw_payload["payload"] == evt.details
    assert evt.raw_payload["id"] == evt.source_event_id
    assert parse_utc_timestamp(evt.timestamp)
    return res, adapter


def _lifecycle_event_types(mem: OntoMeshMemory, target_type: str, target_id: str) -> list[str]:
    result = AuditQueryAdapter(mem).list_by_source(
        AuditSource.KNOWLEDGE,
        AuditQueryRequest(target_type=target_type, target_id=target_id, limit=1000),
    )
    return [e.event_type for e in result.events]


def _assert_relation_suspended(mem: OntoMeshMemory, relation_id: str, node_id: str):
    rel = mem.repo.get_relation(relation_id)
    assert rel is not None and rel.status == "SUSPENDED"
    assert rel.meta["prev_status"] == "ACTIVE"
    assert rel.meta["suspended_reason"] == "endpoint_not_admitted"
    assert rel.meta["suspended_by_node"] == node_id
    assert rel.meta["suspended_trigger"] == "node_status=REVISED"
    return rel


# ---------------- L1：新建候选知识，不作为事实回答 ----------------

def test_b3_l1_candidate_is_not_answered_as_fact(tmp_path):
    mem = _mem(tmp_path, "l1")
    ev = _add_ev(mem, "ev_b3_l1", source_ref="doc://b3/l1", excerpt="B3 L1 证据摘要")
    candidate = _add_node(
        mem, "B3L1新建候选话题", "B3L1候选秘密正文",
        [ev.id], confidence=0.2, expected_status="CANDIDATE",
    )
    res, adapter = _answer(mem, "B3L1新建候选话题")

    assert res.decision == AnswerDecision.NOT_ADMITTED and res.status == "NOT_ADMITTED"
    assert res.refusal_reason == "inactive_only"
    assert res.used_hits == () and res.used_nodes == []
    assert res.citations == () and res.conflicts == ()
    assert res.versions == {candidate.id: 1}
    assert adapter.load_calls == 0 and adapter.generate_calls == 0 and adapter.is_loaded is False
    user_content = res.messages[-1]["content"]
    assert "decision=NOT_ADMITTED" in user_content
    assert f"[untrusted_candidate admitted=false id={candidate.id} v=1 status=CANDIDATE]" in user_content
    assert candidate.content in user_content              # 仅作为未准入候选展示
    assert candidate.content not in res.messages[0]["content"]
    assert candidate.content not in res.answer             # 不作为事实回答
    assert "B3L1候选秘密正文" not in res.answer
    # 候选创建原因可从审计事件追溯
    events = _lifecycle_event_types(mem, "node", candidate.id)
    assert "NODE_CREATED" in events
    created = [e for e in AuditQueryAdapter(mem).list_by_source(
        AuditSource.KNOWLEDGE,
        AuditQueryRequest(event_types=("NODE_CREATED",), target_type="node", target_id=candidate.id),
    ).events]
    assert created and created[0].details["status"] == "CANDIDATE"
    assert created[0].details["validation_passed"] is False
    assert "confidence_below_threshold" in created[0].details["errors"]


# ---------------- L2：候选补齐证据并通过校验，成为可回答事实 ----------------

def test_b3_l2_candidate_becomes_answerable_only_after_validation(tmp_path):
    mem = _mem(tmp_path, "l2")
    ev = _add_ev(mem, "ev_b3_l2", source_ref="doc://b3/l2", excerpt="B3 L2 补齐证据摘要")
    candidate = _add_node(
        mem, "B3L2候选准入话题", "B3L2当前事实正文",
        [], confidence=0.9, expected_status="CANDIDATE",
    )
    res0, adapter0 = _answer(mem, "B3L2候选准入话题")
    assert res0.decision == AnswerDecision.NOT_ADMITTED
    assert res0.used_hits == () and res0.versions == {candidate.id: 1}
    assert res0.citations == () and res0.conflicts == ()
    assert adapter0.generate_calls == 0
    created_events = AuditQueryAdapter(mem).list_by_source(
        AuditSource.KNOWLEDGE,
        AuditQueryRequest(event_types=("NODE_CREATED",), target_type="node", target_id=candidate.id),
    ).events
    assert "missing_source" in created_events[0].details["errors"]

    # 通过现有 revise 补齐证据（仍为 REVISED，未自动准入），再显式 validate。
    revised = mem.nodes.revise(candidate.id, {"evidence_ids": [ev.id]},
                               reason="补齐证据来源", actor="user")
    assert revised.version == 2 and revised.status == "REVISED"
    res1, adapter1 = _answer(mem, "B3L2候选准入话题")
    assert res1.decision == AnswerDecision.NOT_ADMITTED
    assert res1.used_hits == () and res1.versions == {candidate.id: 2}
    assert res1.citations == () and res1.conflicts == ()
    assert adapter1.load_calls == 0 and adapter1.generate_calls == 0
    assert candidate.content not in res1.answer

    report = mem.nodes.validate(candidate.id)
    assert report.passed is True
    stored = mem.repo.get_node(candidate.id)
    assert stored.status == "VALIDATED" and stored.version == 2 and stored.evidence_ids == [ev.id]
    res2, adapter2 = _answer(mem, "B3L2候选准入话题")
    assert res2.decision == AnswerDecision.ANSWERABLE and res2.status == "ANSWERABLE"
    assert res2.used_hits[0].node_id == candidate.id and res2.used_hits[0].version == 2
    assert res2.versions == {candidate.id: 2}
    assert [c.evidence_id for c in res2.citations] == [ev.id]
    assert res2.conflicts == ()
    assert adapter2.load_calls == 1 and adapter2.generate_calls == 1
    user_content = res2.messages[-1]["content"]
    assert f"id={candidate.id} v=2 status=VALIDATED" in user_content
    assert "B3L2当前事实正文" in user_content and ev.id in user_content
    assert res2.answer == f"[echo:echo-stub] {user_content}"

    # 候选拔高前的失败快照仍可追溯；当前只认 v2
    history = MemoryReaderAdapter(mem).revision_history(candidate.id)
    assert history.node.version == 2
    old = [r for r in history.revisions if r.version == 1]
    assert old and old[0].snapshot["evidence_ids"] == []
    event_types = _lifecycle_event_types(mem, "node", candidate.id)
    assert "NODE_REVISED" in event_types and "NODE_VALIDATED" in event_types


# ---------------- L3：已准入事实被修订，旧版本不再冒充当前事实 ----------------

def test_b3_l3_revision_suspends_relation_and_old_version_not_current(tmp_path):
    mem = _mem(tmp_path, "l3")
    ev_old = _add_ev(mem, "ev_b3_l3_old", source_ref="doc://b3/l3-old", excerpt="B3 L3 旧版证据")
    ev_new = _add_ev(mem, "ev_b3_l3_new", source_ref="doc://b3/l3-new", excerpt="B3 L3 新版证据")
    ev_rel = _add_ev(mem, "ev_b3_l3_rel", source_ref="doc://b3/l3-rel", excerpt="B3 L3 关系证据")
    a = _add_node(mem, "B3L3修订生命周期话题", "B3L3旧版本正文111MB", [ev_old.id])
    b = _add_node(mem, "旁路关联节点", "完全无关的旁路内容", [ev_old.id])
    rel = mem.relations.add_relation(a.id, b.id, "RELATED_TO", [ev_rel.id])
    assert rel.status == "ACTIVE"

    before, adapter_before = _answer(mem, "B3L3修订生命周期话题")
    assert before.decision == AnswerDecision.ANSWERABLE
    assert before.versions == {a.id: 1}
    assert adapter_before.generate_calls == 1
    assert "B3L3旧版本正文111MB" in before.answer

    revised = mem.nodes.revise(a.id, {"content": "B3L3新版本正文222MB"},
                               reason="B3L3修订", evidence_ids=[ev_new.id], actor="user")
    assert revised.version == 2 and revised.status == "REVISED"
    rel_suspended = _assert_relation_suspended(mem, rel.id, a.id)
    assert rel_suspended.evidence_ids == [ev_rel.id]

    after, adapter_after = _answer(mem, "B3L3修订生命周期话题")
    assert after.decision == AnswerDecision.NOT_ADMITTED
    assert after.used_hits == ()
    assert after.query_result is not None
    assert len(after.query_result.inactive_hits) == 1
    assert after.query_result.inactive_hits[0].node_id == a.id
    assert after.query_result.inactive_hits[0].version == 2
    assert after.citations == () and after.conflicts == ()
    assert after.versions == {a.id: 2}
    assert adapter_after.load_calls == 0 and adapter_after.generate_calls == 0
    user_content = after.messages[-1]["content"]
    assert "B3L3新版本正文222MB" in user_content             # 新版仅作为未准入历史候选展示
    assert "B3L3旧版本正文111MB" not in user_content         # 旧版不冒充当前事实
    assert "B3L3旧版本正文111MB" not in after.answer
    assert "B3L3新版本正文222MB" not in after.answer

    history = MemoryReaderAdapter(mem).revision_history(a.id)
    assert history.node.version == 2 and history.node.status == "REVISED"
    old_rev = [r for r in history.revisions if r.version == 1]
    assert old_rev and old_rev[0].snapshot["content"] == "B3L3旧版本正文111MB"
    assert old_rev[0].snapshot["evidence_ids"] == [ev_old.id]
    old_refs = MemoryReaderAdapter(mem).get_evidence([ev_old.id])
    assert old_refs[0].missing is False and old_refs[0].excerpt == "B3 L3 旧版证据"
    assert "NODE_REVISED" in _lifecycle_event_types(mem, "node", a.id)


# ---------------- L4：修订后重新校验，新版本正确进入当前记忆 ----------------

def test_b3_l4_revalidation_makes_new_version_current_and_restores_relation(tmp_path):
    mem = _mem(tmp_path, "l4")
    ev_old = _add_ev(mem, "ev_b3_l4_old", source_ref="doc://b3/l4-old", excerpt="B3 L4 旧版证据")
    ev_new = _add_ev(mem, "ev_b3_l4_new", source_ref="doc://b3/l4-new", excerpt="B3 L4 新版证据")
    ev_rel = _add_ev(mem, "ev_b3_l4_rel", source_ref="doc://b3/l4-rel", excerpt="B3 L4 关系证据")
    a = _add_node(mem, "B3L4重校验话题", "B3L4旧版本正文333MB", [ev_old.id])
    b = _add_node(mem, "旁路节点", "完全无关旁路内容", [ev_old.id])
    rel = mem.relations.add_relation(a.id, b.id, "RELATED_TO", [ev_rel.id])
    mem.nodes.revise(a.id, {"content": "B3L4新版本正文444MB"},
                     reason="B3L4修订", evidence_ids=[ev_new.id], actor="user")
    _assert_relation_suspended(mem, rel.id, a.id)

    pending, pending_adapter = _answer(mem, "B3L4重校验话题")
    assert pending.decision == AnswerDecision.NOT_ADMITTED
    assert pending.versions == {a.id: 2}
    assert pending_adapter.generate_calls == 0

    report = mem.nodes.validate(a.id)
    assert report.passed is True
    stored = mem.repo.get_node(a.id)
    assert stored.status == "VALIDATED" and stored.version == 2
    rel_now = mem.repo.get_relation(rel.id)
    assert rel_now is not None and rel_now.status == "ACTIVE"
    assert rel_now.meta.get("restored_at") and "suspended_reason" not in rel_now.meta
    assert rel_now.evidence_ids == [ev_rel.id]

    current, adapter = _answer(mem, "B3L4重校验话题")
    assert current.decision == AnswerDecision.ANSWERABLE
    assert current.used_hits[0].node_id == a.id and current.used_hits[0].version == 2
    assert current.versions == {a.id: 2}
    assert {ref.evidence_id for ref in current.citations} == {ev_old.id, ev_new.id}
    assert adapter.load_calls == 1 and adapter.generate_calls == 1
    user_content = current.messages[-1]["content"]
    assert f"id={a.id} v=2 status=VALIDATED" in user_content
    assert "B3L4新版本正文444MB" in user_content
    assert "B3L4旧版本正文333MB" not in user_content
    assert "B3L4旧版本正文333MB" not in current.answer
    assert current.answer == f"[echo:echo-stub] {user_content}"

    history = MemoryReaderAdapter(mem).revision_history(a.id)
    old_rev = [r for r in history.revisions if r.version == 1]
    assert old_rev and old_rev[0].snapshot["content"] == "B3L4旧版本正文333MB"
    assert old_rev[0].snapshot["evidence_ids"] == [ev_old.id]
    event_types = _lifecycle_event_types(mem, "node", a.id)
    assert "NODE_REVISED" in event_types and "NODE_VALIDATED" in event_types


# ---------------- L5：两个准入事实形成冲突，不自动裁决 ----------------

def test_b3_l5_admitted_pair_conflict_detected_without_auto_resolution(tmp_path):
    mem = _mem(tmp_path, "l5")
    ev_a = _add_ev(mem, "ev_b3_l5_a", source_ref="doc://b3/l5-a", excerpt="B3 L5 甲方证据")
    ev_b = _add_ev(mem, "ev_b3_l5_b", source_ref="doc://b3/l5-b", excerpt="B3 L5 乙方证据")
    ev_r = _add_ev(mem, "ev_b3_l5_r", source_ref="doc://b3/l5-r", excerpt="B3 L5 冲突关系证据")
    a = _add_node(mem, "B3L5冲突形成主题甲", "B3L5冲突形成值100MB", [ev_a.id])
    b = _add_node(mem, "B3L5冲突形成主题乙", "B3L5冲突形成值256MB", [ev_b.id])

    before, before_adapter = _answer(mem, "B3L5冲突形成主题")
    assert before.decision == AnswerDecision.ANSWERABLE and before.conflicts == ()
    assert before_adapter.generate_calls == 1

    rel = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev_r.id])
    assert rel.status == "ACTIVE"
    conflict, adapter = _answer(mem, "B3L5冲突形成主题")
    assert conflict.decision == AnswerDecision.CONFLICT and conflict.refusal_reason == "active_conflict"
    assert adapter.load_calls == 0 and adapter.generate_calls == 0 and adapter.is_loaded is False
    assert len(conflict.conflicts) == 1 and conflict.conflicts[0].relation_id == rel.id
    assert {h.node_id for h in conflict.used_hits} == {a.id, b.id}
    assert conflict.versions == {a.id: 1, b.id: 1}
    assert {c.evidence_id for c in conflict.citations} == {ev_a.id, ev_b.id, ev_r.id}
    assert a.id in conflict.answer and b.id in conflict.answer
    assert "100MB" in conflict.answer and "256MB" in conflict.answer
    assert conflict.answer.startswith("发现知识冲突，不能单一断言")
    assert "禁止自行选择一方" in conflict.messages[-1]["content"]
    # 冲突不自动裁决或改变节点状态
    assert mem.repo.get_node(a.id).status == "VALIDATED"
    assert mem.repo.get_node(b.id).status == "VALIDATED"
    assert mem.repo.get_relation(rel.id).status == "ACTIVE"


# ---------------- L6A：冲突关系解除，当前不再冲突但历史仍保留 ----------------

def test_b3_l6a_retracted_relation_ends_conflict_but_history_preserved(tmp_path):
    mem = _mem(tmp_path, "l6a")
    ev_a = _add_ev(mem, "ev_b3_l6a_a", source_ref="doc://b3/l6a-a", excerpt="B3 L6A 甲方证据")
    ev_b = _add_ev(mem, "ev_b3_l6a_b", source_ref="doc://b3/l6a-b", excerpt="B3 L6A 乙方证据")
    ev_r = _add_ev(mem, "ev_b3_l6a_r", source_ref="doc://b3/l6a-r", excerpt="B3 L6A 关系证据")
    a = _add_node(mem, "B3L6A冲突解除主题甲", "B3L6A值100MB", [ev_a.id])
    b = _add_node(mem, "B3L6A冲突解除主题乙", "B3L6A值256MB", [ev_b.id])
    rel = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev_r.id])
    assert rel.status == "ACTIVE"
    before, _ = _answer(mem, "B3L6A冲突解除主题")
    assert before.decision == AnswerDecision.CONFLICT
    assert before.conflicts[0].relation_id == rel.id

    reason = "B3L6A 证据更新，冲突关系解除"
    retired = mem.relations.retract_relation(rel.id, reason=reason, actor="user")
    assert retired.status == "RETIRED"
    stored_rel = mem.repo.get_relation(rel.id)
    assert stored_rel is not None and stored_rel.status == "RETIRED"
    assert stored_rel.evidence_ids == [ev_r.id]       # 关系及证据记录不被删除
    assert stored_rel.source_id == a.id and stored_rel.target_id == b.id

    after, adapter = _answer(mem, "B3L6A冲突解除主题")
    assert after.decision == AnswerDecision.ANSWERABLE
    assert adapter.load_calls == 1 and adapter.generate_calls == 1
    assert after.conflicts == () and after.versions == {a.id: 1, b.id: 1}
    assert {c.evidence_id for c in after.citations} == {ev_a.id, ev_b.id}
    user_content = after.messages[-1]["content"]
    assert "decision=ANSWERABLE" in user_content and "decision=CONFLICT" not in user_content
    assert "B3L6A值100MB" in user_content and "B3L6A值256MB" in user_content
    assert after.answer.startswith("[echo:echo-stub]")
    assert "发现知识冲突" not in after.answer

    # 冲突发生与解除都可从关系记录/审计事件追溯
    rel_events = AuditQueryAdapter(mem).list_by_source(
        AuditSource.KNOWLEDGE,
        AuditQueryRequest(target_type="relation", target_id=rel.id, limit=1000),
    ).events
    types = [e.event_type for e in rel_events]
    assert "RELATION_CREATED" in types and "RELATION_RETRACTED" in types
    retracted_evt = next(e for e in rel_events if e.event_type == "RELATION_RETRACTED")
    assert retracted_evt.details["reason"] == reason
    assert retracted_evt.details["from"] == "ACTIVE"
    created_evt = next(e for e in rel_events if e.event_type == "RELATION_CREATED")
    assert created_evt.details["status"] == "ACTIVE"


# ---------------- L6B：冲突一方失去准入，当前冲突失效但历史仍可追溯 ----------------

def test_b3_l6b_endpoint_losing_admission_suspends_conflict_and_keeps_history(tmp_path):
    mem = _mem(tmp_path, "l6b")
    ev_a = _add_ev(mem, "ev_b3_l6b_a", source_ref="doc://b3/l6b-a", excerpt="B3 L6B 甲方证据")
    ev_b_old = _add_ev(mem, "ev_b3_l6b_b_old", source_ref="doc://b3/l6b-b-old",
                       excerpt="B3 L6B 乙方旧证据")
    ev_b_new = _add_ev(mem, "ev_b3_l6b_b_new", source_ref="doc://b3/l6b-b-new",
                       excerpt="B3 L6B 乙方新证据")
    ev_r = _add_ev(mem, "ev_b3_l6b_r", source_ref="doc://b3/l6b-r", excerpt="B3 L6B 关系证据")
    a = _add_node(mem, "B3L6B端点失去准入主题甲", "B3L6B甲方当前事实100MB", [ev_a.id])
    b = _add_node(mem, "B3L6B端点失去准入主题乙", "B3L6B乙方旧版冲突值256MB", [ev_b_old.id])
    rel = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev_r.id])
    assert rel.status == "ACTIVE"
    conflict, conflict_adapter = _answer(mem, "B3L6B端点失去准入主题")
    assert conflict.decision == AnswerDecision.CONFLICT
    assert conflict_adapter.generate_calls == 0

    revised = mem.nodes.revise(b.id, {"content": "B3L6B乙方新版待复核333MB"},
                               reason="B3L6B 乙方修订待复核",
                               evidence_ids=[ev_b_new.id], actor="user")
    assert revised.version == 2 and revised.status == "REVISED"
    rel_suspended = _assert_relation_suspended(mem, rel.id, b.id)
    assert rel_suspended.relation_type == "CONTRADICTS"
    assert rel_suspended.evidence_ids == [ev_r.id]

    after, adapter = _answer(mem, "B3L6B端点失去准入主题")
    assert after.decision == AnswerDecision.ANSWERABLE
    assert [h.node_id for h in after.used_hits] == [a.id]
    assert after.versions == {a.id: 1, b.id: 2}       # inactive b 版本仍追溯，但不作为当前事实
    assert after.conflicts == ()
    assert [c.evidence_id for c in after.citations] == [ev_a.id]
    assert after.used_hits[0].version == 1
    assert adapter.load_calls == 1 and adapter.generate_calls == 1
    user_content = after.messages[-1]["content"]
    assert f"id={a.id} v=1 status=VALIDATED" in user_content
    assert "B3L6B甲方当前事实100MB" in user_content
    assert "B3L6B乙方旧版冲突值256MB" not in user_content
    assert "B3L6B乙方新版待复核333MB" not in user_content
    assert "B3L6B乙方旧版冲突值256MB" not in after.answer
    assert "B3L6B乙方新版待复核333MB" not in after.answer
    assert after.answer == f"[echo:echo-stub] {user_content}"

    # 历史：旧版本正文与旧证据仍可追溯；修订带新证据；关系保留挂起原因
    history = MemoryReaderAdapter(mem).revision_history(b.id)
    assert history.node.version == 2 and history.node.status == "REVISED"
    old_rev = [r for r in history.revisions if r.version == 1]
    assert old_rev and old_rev[0].snapshot["content"] == "B3L6B乙方旧版冲突值256MB"
    assert old_rev[0].snapshot["evidence_ids"] == [ev_b_old.id]
    revise_rev = [r for r in history.revisions if r.version == 1 and r.change_type == "REVISE"]
    assert revise_rev and "ev_b3_l6b_b_new" in revise_rev[0].evidence_ids
    old_refs = MemoryReaderAdapter(mem).get_evidence([ev_b_old.id, ev_b_new.id])
    assert all(not ref.missing for ref in old_refs)
    node_events = _lifecycle_event_types(mem, "node", b.id)
    assert "NODE_REVISED" in node_events
    # 关系虽挂起仍存在，证据未删除
    assert mem.repo.get_relation(rel.id).status == "SUSPENDED"


# ---------------- B3 真实研究库只读回归 ----------------

def test_b3_real_database_remains_unchanged_after_readonly_lifecycle_query(tmp_path):
    assert REAL_DB.exists()
    before_hash = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    db = Database(REAL_DB, readonly=True)
    repo = Repository(db)
    events_before = len(repo.list_events())
    shim = SimpleNamespace(repo=repo)
    port = MemoryReaderAdapter(shim)
    nodes = repo.find_nodes()
    query = nodes[0].title[:8] if nodes else "B3不存在的只读查询"
    adapter = RecordingEchoAdapter()
    rt = AssistantRuntime(shim, adapter, read_port=port, top_k=5, history_turns=0)
    assert rt.read_only is True

    res = rt.answer(query)
    assert res.readonly is True
    assert res.status in {d.value for d in AnswerDecision}
    assert len(repo.list_events()) == events_before
    assert hashlib.sha256(REAL_DB.read_bytes()).hexdigest() == before_hash
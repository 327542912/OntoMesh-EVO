import pytest

from cognitive.node_manager import InvalidTransition
from core.types import NodeStatus

ARGS = dict(node_type="EXPERIMENT", title="v14a 结果", content="v14a val loss 5.9543，比 v11 差 1.2%", confidence=0.9)


def test_valid_node_becomes_validated(mem, ev):
    n = mem.nodes.create_node(**ARGS, evidence_ids=[ev.id], actor="user")
    assert n.status == NodeStatus.VALIDATED.value
    assert n.version == 1 and n.lineage_id == n.id
    rec = mem.repo.list_validations(n.id)[-1]
    assert rec["passed"] is True and set(rec["report"]["checks_run"]) == {
        "required_fields", "source", "confidence", "duplicate"}


def test_missing_source_stays_candidate(mem):
    n = mem.nodes.create_node(**ARGS, evidence_ids=[])
    assert n.status == NodeStatus.CANDIDATE.value
    rec = mem.repo.list_validations(n.id)[-1]
    assert rec["passed"] is False
    assert "missing_source" in [i["code"] for i in rec["report"]["issues"]]


def test_low_confidence_stays_candidate(mem, ev):
    n = mem.nodes.create_node(**{**ARGS, "confidence": 0.3}, evidence_ids=[ev.id])
    assert n.status == NodeStatus.CANDIDATE.value
    assert "confidence_below_threshold" in [i["code"] for i in mem.repo.list_validations(n.id)[-1]["report"]["issues"]]


def test_candidate_promotes_only_after_fix(mem, ev):
    n = mem.nodes.create_node(**ARGS, evidence_ids=[])       # CANDIDATE
    assert not mem.nodes.validate(n.id).passed               # 仍然缺来源
    assert mem.repo.get_node(n.id).status == NodeStatus.CANDIDATE.value
    mem.nodes.revise(n.id, {}, reason="补证据", evidence_ids=[ev.id], actor="user")  # REVISED
    assert mem.repo.get_node(n.id).status == NodeStatus.REVISED.value
    assert mem.nodes.validate(n.id).passed
    assert mem.repo.get_node(n.id).status == NodeStatus.VALIDATED.value


def test_revise_history_and_version(mem, ev):
    n = mem.nodes.create_node(**ARGS, evidence_ids=[ev.id])
    n2 = mem.nodes.revise(n.id, {"content": "更正：v14a val loss 5.9543（原记录有误）"}, reason="数字更正", actor="user")
    assert n2.version == 2 and n2.status == NodeStatus.REVISED.value
    hist = mem.nodes.history(n.id)
    assert len(hist) == 1
    assert hist[0]["version"] == 1 and hist[0]["snapshot"]["content"] == ARGS["content"]
    assert hist[0]["reason"] == "数字更正"
    assert n2.content_hash != n.content_hash
    # 修订后校验通过 → 回到 VALIDATED
    mem.nodes.validate(n.id)
    assert mem.repo.get_node(n.id).status == NodeStatus.VALIDATED.value


def test_illegal_transitions_rejected(mem, ev):
    n = mem.nodes.create_node(**ARGS, evidence_ids=[ev.id])
    with pytest.raises(InvalidTransition):
        mem.nodes.transition(n.id, NodeStatus.CONSOLIDATED)          # VALIDATED 不能直接 CONSOLIDATED
    mem.nodes.transition(n.id, NodeStatus.CONSOLIDATION_READY)
    mem.nodes.transition(n.id, NodeStatus.CONSOLIDATED)
    assert mem.repo.get_node(n.id).status == NodeStatus.CONSOLIDATED.value
    mem.nodes.deprecate(n.id, "结论被推翻")
    with pytest.raises(InvalidTransition):
        mem.nodes.transition(n.id, NodeStatus.VALIDATED)             # 废弃后不可复活
    with pytest.raises(InvalidTransition):
        mem.nodes.revise(n.id, {"title": "x"}, reason="不应允许")


def test_revise_rejects_non_revisable_field(mem, ev):
    n = mem.nodes.create_node(**ARGS, evidence_ids=[ev.id])
    with pytest.raises(ValueError):
        mem.nodes.revise(n.id, {"status": "CONSOLIDATED"}, reason="越权")
    with pytest.raises(ValueError):
        mem.nodes.revise(n.id, {}, reason="空变更")


def test_full_lifecycle_events_logged(mem, ev):
    n = mem.nodes.create_node(**ARGS, evidence_ids=[ev.id])
    mem.nodes.transition(n.id, NodeStatus.CONSOLIDATION_READY, reason="进入巩固队列")
    types = [e.event_type for e in mem.repo.list_events(n.id)]
    assert types == ["NODE_CREATED", "NODE_TRANSITION"]
import pytest

from core.types import NodeStatus, RelationStatus

N1 = dict(node_type="EXPERIMENT", title="v14a", content="v14a val 5.9543", confidence=0.9)
N2 = dict(node_type="CONCEPT", title="跨通道注意力", content="理通道读取象数表征的机制", confidence=0.8)


def _two(mem, ev):
    a = mem.nodes.create_node(**N1, evidence_ids=[ev.id])
    b = mem.nodes.create_node(**N2, evidence_ids=[ev.id])
    return a, b


def test_add_relation_requires_evidence(mem, ev):
    a, b = _two(mem, ev)
    with pytest.raises(ValueError):
        mem.relations.add_relation(a.id, b.id, "RELATED_TO", [])
    r = mem.relations.add_relation(a.id, b.id, "RELATED_TO", [ev.id])
    assert r.status == RelationStatus.ACTIVE.value
    assert [x.id for x in mem.relations.neighbors(a.id)] == [r.id]


def test_relation_bad_endpoint_or_type_stored_candidate(mem, ev):
    a, _ = _two(mem, ev)
    r1 = mem.relations.add_relation(a.id, "kn_missing", "RELATED_TO", [ev.id])
    assert r1.status == RelationStatus.CANDIDATE.value
    r2 = mem.relations.add_relation(a.id, a.id, "RELATED_TO", [ev.id])
    assert r2.status == RelationStatus.CANDIDATE.value and "self_loop" in [
        i["code"] for i in mem.repo.list_validations(r2.id)[-1]["report"]["issues"]]
    b = mem.nodes.create_node(node_type="FACT", title="另一事实", content="内容", confidence=0.9, evidence_ids=[ev.id])
    r3 = mem.relations.add_relation(a.id, b.id, "MADE_UP", [ev.id])
    assert r3.status == RelationStatus.CANDIDATE.value


def test_duplicate_relation_blocked(mem, ev):
    a, b = _two(mem, ev)
    mem.relations.add_relation(a.id, b.id, "RELATED_TO", [ev.id])
    dup = mem.relations.add_relation(a.id, b.id, "RELATED_TO", [ev.id])
    assert dup.status == RelationStatus.CANDIDATE.value
    assert "duplicate_relation" in [i["code"] for i in mem.repo.list_validations(dup.id)[-1]["report"]["issues"]]


def test_retract_and_conflict_detection(mem, ev):
    a, b = _two(mem, ev)
    c = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev.id])
    assert [r.id for r in mem.relations.find_conflicts(a.id)] == [c.id]
    gone = mem.relations.retract_relation(c.id, "误判，撤回")
    assert gone.status == RelationStatus.RETIRED.value
    assert mem.relations.find_conflicts(a.id) == []
    # 撤回后允许重新建立同一三元组
    again = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev.id])
    assert again.status == RelationStatus.ACTIVE.value


def test_deprecated_node_cannot_get_new_active_relation(mem, ev):
    a, b = _two(mem, ev)
    mem.nodes.deprecate(b.id, "废弃")
    r = mem.relations.add_relation(a.id, b.id, "SUPPORTS", [ev.id])
    assert r.status == RelationStatus.CANDIDATE.value
    assert "deprecated_endpoint" in [i["code"] for i in mem.repo.list_validations(r.id)[-1]["report"]["issues"]]
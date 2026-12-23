"""关系生命周期一致性（GPT 审阅第 2.1 条）：端点状态变化必须影响已有关系。"""
import sqlite3

import pytest

from cognitive.node_manager import InvalidTransition
from core.config import Config
from core.types import RelationStatus


def _setup(mem, ev):
    a = mem.nodes.create_node(node_type="EXPERIMENT", title="expA", content="实验结论 A", confidence=0.9, evidence_ids=[ev.id])
    b = mem.nodes.create_node(node_type="HYPOTHESIS", title="hypB", content="假设 B", confidence=0.8, evidence_ids=[ev.id])
    r = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev.id])
    assert r.status == RelationStatus.ACTIVE.value
    return a, b, r


def test_deprecate_endpoint_suspends_relation(mem, ev):
    a, b, r = _setup(mem, ev)
    mem.nodes.deprecate(b.id, "结论被推翻")
    r2 = mem.repo.get_relation(r.id)
    assert r2.status == RelationStatus.SUSPENDED.value
    assert r2.meta["suspended_reason"] == "endpoint_not_admitted"
    assert r2.meta["prev_status"] == "ACTIVE" and r2.meta["suspended_by_node"] == b.id
    assert mem.relations.neighbors(a.id) == []                 # 不再作为有效关系参与检索
    assert mem.relations.find_conflicts(a.id) == []
    # 废弃节点不可复活
    with pytest.raises(InvalidTransition):
        mem.nodes.transition(b.id, "VALIDATED")


def test_revise_then_revalidate_restores_relation(mem, ev):
    a, b, r = _setup(mem, ev)
    mem.nodes.revise(b.id, {"content": "假设 B（补充限定）"}, reason="补充限定")
    assert mem.repo.get_relation(r.id).status == RelationStatus.SUSPENDED.value
    assert mem.relations.neighbors(a.id) == []
    assert mem.nodes.validate(b.id).passed            # REVISED → VALIDATED
    r2 = mem.repo.get_relation(r.id)
    assert r2.status == RelationStatus.ACTIVE.value   # 原为 ACTIVE → 还原 ACTIVE
    assert [x.id for x in mem.relations.neighbors(a.id)] == [r.id]


def test_failed_revalidation_demotes_and_suspends(mem, ev):
    a, b, r = _setup(mem, ev)
    # 提高准入阈值模拟"复验失败"：VALIDATED 节点被降级回 CANDIDATE
    mem.nodes.config = Config(db_path=mem.config.db_path, confidence_threshold=0.95)
    rep = mem.nodes.validate(b.id)
    assert rep.passed is False
    assert mem.repo.get_node(b.id).status == "CANDIDATE"
    assert mem.repo.get_relation(r.id).status == RelationStatus.SUSPENDED.value
    # 阈值恢复后重新校验 → 还原
    mem.nodes.config = Config(db_path=mem.config.db_path, confidence_threshold=0.60)
    assert mem.nodes.validate(b.id).passed
    assert mem.repo.get_node(b.id).status == "VALIDATED"
    assert mem.repo.get_relation(r.id).status == RelationStatus.ACTIVE.value


def test_either_endpoint_and_multiple_relations(mem, ev):
    a, b, r = _setup(mem, ev)
    c = mem.nodes.create_node(node_type="FACT", title="factC", content="事实 C", confidence=0.9, evidence_ids=[ev.id])
    r2 = mem.relations.add_relation(a.id, c.id, "SUPPORTS", [ev.id])
    r3 = mem.relations.add_relation(c.id, b.id, "RELATED_TO", [ev.id])
    mem.nodes.deprecate(a.id, "废弃 A")
    assert {x.id: x.status for x in mem.repo.list_relations()} == {
        r.id: "SUSPENDED", r2.id: "SUSPENDED", r3.id: "ACTIVE"}   # c↔b 两端都仍准入，不受影响
    mem.nodes.deprecate(b.id, "废弃 B")
    assert mem.repo.get_relation(r3.id).status == RelationStatus.SUSPENDED.value
    # 挂起中的关系同样算重复，不能借重新建关系绕过
    dup = mem.relations.add_relation(c.id, b.id, "RELATED_TO", [ev.id])
    assert dup.status == "CANDIDATE"
    codes = [i["code"] for i in mem.repo.list_validations(dup.id)[-1]["report"]["issues"]]
    assert "deprecated_endpoint" in codes and "duplicate_relation" in codes


def test_state_change_failure_rolls_back_whole_transaction(mem, ev):
    a, b, r = _setup(mem, ev)
    rev_before = len(mem.nodes.history(a.id))
    # 用触发器强制 UPDATE 失败，验证修订记录/状态/关系挂起一起回滚
    with mem.db.transaction() as conn:
        conn.execute("""CREATE TRIGGER abort_deprecate BEFORE UPDATE ON knowledge_nodes
                        WHEN NEW.status='DEPRECATED' BEGIN SELECT RAISE(ABORT,'boom'); END;""")
    with pytest.raises(sqlite3.IntegrityError):
        mem.nodes.deprecate(a.id, "强制失败")
    assert mem.repo.get_node(a.id).status == "VALIDATED"
    assert mem.repo.get_relation(r.id).status == "ACTIVE"
    assert len(mem.nodes.history(a.id)) == rev_before
    assert not any(e.event_type == "NODE_DEPRECATED" for e in mem.repo.list_events(a.id))
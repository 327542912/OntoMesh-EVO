"""M6-A2：统一读取实现、兼容门面、五态优先级、多命中冲突、tokenize 迁移与只读边界。"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest

from assistant.runtime import tokenize as runtime_tokenize
from cognitive.memory_port import AnswerDecision, MemoryQueryRequest
from cognitive.memory_reader import MemoryReader
from cognitive.memory_reader_adapter import MemoryReaderAdapter
from cognitive.service import OntoMeshMemory
from core.config import Config
from core.text import tokenize as shared_tokenize
from core.types import NodeStatus
from memory.database import Database
from memory.repository import Repository

ROOT = Path(__file__).resolve().parent.parent
REAL_DB = ROOT / "data" / "ontomesh_evo.db"


def _mem(tmp_path):
    return OntoMeshMemory(Config(db_path=tmp_path / "m.db", confidence_threshold=0.60))


def _ev(mem, ref="doc://a", excerpt="e"):
    return mem.nodes.add_evidence("DOCUMENT", ref, excerpt=excerpt, license="internal")


def _node(mem, ev, title, content, confidence=0.9):
    return mem.nodes.create_node("FACT", title, content, confidence, [ev.id])


def test_port_five_methods_implemented(tmp_path):
    mem = _mem(tmp_path)
    ev = _ev(mem)
    n = _node(mem, ev, "统一读取接口测试", "统一读取接口返回节点与证据")
    adapter = MemoryReaderAdapter(mem)
    result = adapter.lookup(MemoryQueryRequest("统一读取接口测试"))
    assert result.decision == AnswerDecision.ANSWERABLE
    hit = adapter.get_node(n.id)
    assert hit.node_id == n.id and hit.admitted and hit.evidence[0].evidence_id == ev.id
    hist = adapter.revision_history(n.id)
    assert hist.node.node_id == n.id and hist.revisions == ()
    assert adapter.find_conflicts(n.id) == ()
    refs = adapter.get_evidence([ev.id, "ev_missing"])
    assert refs[0].evidence_id == ev.id and refs[0].missing is False
    assert refs[1].missing is True and refs[1].evidence_id == "ev_missing"
    assert {type(adapter)} == {MemoryReaderAdapter}


def test_memory_reader_is_facade_and_old_entries_consistent(tmp_path):
    mem = _mem(tmp_path); reader = MemoryReader(mem); adapter = MemoryReaderAdapter(mem)
    ev = _ev(mem)
    n = _node(mem, ev, "退货结转周期", "退货结转周期为 7 天")
    legacy_hits = reader.lookup("退货结转周期是几天")
    port_result = adapter.lookup(MemoryQueryRequest("退货结转周期是几天"))
    assert [h["id"] for h in legacy_hits] == [h.node_id for h in port_result.hits]
    assert [h["score"] for h in legacy_hits] == [h.score for h in port_result.hits]
    ans_hits = reader.answer("退货结转周期是几天")["hits"]
    assert [h["id"] for h in ans_hits] == [h["id"] for h in legacy_hits]
    assert [h["score"] for h in ans_hits] == [h["score"] for h in legacy_hits]
    view = reader.node_view(n.id)
    assert view["id"] == n.id and view["admitted"] is True
    assert view["evidence"][0]["id"] == ev.id
    assert "score" not in view  # 旧 node_view 不注入 score
    # 兼容层不得保留第二套读取/准入/冲突逻辑
    src = (ROOT / "cognitive" / "memory_reader.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported.extend(a.name for a in node.names)
    assert not any(name.startswith("assistant") for name in imported)
    assert "ADMITTED = " not in src
    assert "def _evidence(" not in src and "def _conflicts(" not in src
    assert "list_relations" not in src and "find_nodes" not in src


def test_admission_states_only_admitted_are_current_facts(tmp_path):
    mem = _mem(tmp_path); adapter = MemoryReaderAdapter(mem)
    ev = _ev(mem)
    valid = _node(mem, ev, "状态准入测试甲", "状态准入测试甲正文")
    ready = _node(mem, ev, "状态准入测试乙", "状态准入测试乙正文")
    consolidated = _node(mem, ev, "状态准入测试丙", "状态准入测试丙正文")
    mem.nodes.transition(ready.id, NodeStatus.CONSOLIDATION_READY)
    mem.nodes.transition(consolidated.id, NodeStatus.CONSOLIDATION_READY)
    mem.nodes.transition(consolidated.id, NodeStatus.CONSOLIDATED)
    candidate = _node(mem, ev, "状态准入测试候选", "状态准入测试候选正文", confidence=0.3)
    revised = _node(mem, ev, "状态准入测试修订", "状态准入测试修订正文")
    mem.nodes.revise(revised.id, {"content": "状态准入测试修订正文 v2"}, "修订", evidence_ids=[ev.id])
    deprecated = _node(mem, ev, "状态准入测试废弃", "状态准入测试废弃正文")
    mem.nodes.deprecate(deprecated.id, "测试")
    result = adapter.lookup(MemoryQueryRequest("状态准入测试", top_k=10, include_history=True))
    assert result.decision == AnswerDecision.ANSWERABLE
    assert {h.node_id for h in result.hits} == {valid.id, ready.id, consolidated.id}
    assert all(h.admitted for h in result.hits)
    assert {h.node_id for h in result.inactive_hits} == {candidate.id, revised.id, deprecated.id}
    assert all(not h.admitted for h in result.inactive_hits)
    # 候选不能成为 hits；只有候选时分别得到 NOT_ADMITTED / unknown
    cand_ev = _ev(mem, "doc://cand", "候选")
    cand2 = _node(mem, cand_ev, "蓝鲸火箭", "蓝鲸火箭唯一候选内容", confidence=0.3)
    only_candidate = adapter.lookup(MemoryQueryRequest("蓝鲸火箭", include_history=True))
    assert only_candidate.decision == AnswerDecision.NOT_ADMITTED
    assert only_candidate.hits == () and [h.node_id for h in only_candidate.inactive_hits] == [cand2.id]
    assert adapter.lookup(MemoryQueryRequest("蓝鲸火箭")).decision == AnswerDecision.NOT_FOUND
    assert MemoryReader(mem).answer("蓝鲸火箭")["status"] == "inactive_only"
    # 真正没有任何命中才是 NOT_FOUND
    none = adapter.lookup(MemoryQueryRequest("完全不存在的事实通道", include_history=True))
    assert none.decision == AnswerDecision.NOT_FOUND
    assert MemoryReader(mem).answer("完全不存在的事实通道")["status"] == "unknown"


def test_multi_hit_conflicts_are_all_reported(tmp_path):
    mem = _mem(tmp_path); reader = MemoryReader(mem); adapter = MemoryReaderAdapter(mem)
    ev = _ev(mem)
    a = _node(mem, ev, "多命中冲突测试甲", "多命中冲突测试甲 1")
    b = _node(mem, ev, "多命中冲突测试乙", "多命中冲突测试乙 2")
    c = _node(mem, ev, "多命中冲突测试丙", "多命中冲突测试丙 3")
    d = _node(mem, ev, "多命中冲突测试丁", "多命中冲突测试丁 4")
    r_ab = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev.id])
    r_ac = mem.relations.add_relation(a.id, c.id, "CONTRADICTS", [ev.id])
    r_bd = mem.relations.add_relation(b.id, d.id, "CONTRADICTS", [ev.id])
    result = adapter.lookup(MemoryQueryRequest("多命中冲突测试", top_k=4, include_history=True))
    assert result.decision == AnswerDecision.CONFLICT
    assert {h.node_id for h in result.hits} == {a.id, b.id, c.id, d.id}
    assert {c.relation_id for c in result.conflicts} == {r_ab.id, r_ac.id, r_bd.id}
    # 每个命中节点的 conflicts 都包含其所有相关有效冲突
    by_id = {h.node_id: h for h in result.hits}
    assert {c.relation_id for c in by_id[a.id].conflicts} == {r_ab.id, r_ac.id}
    assert {c.relation_id for c in by_id[b.id].conflicts} == {r_ab.id, r_bd.id}
    assert {c.relation_id for c in by_id[c.id].conflicts} == {r_ac.id}
    assert {c.relation_id for c in by_id[d.id].conflicts} == {r_bd.id}
    # 兼容 answer 也必须覆盖全部冲突双方，而不是只看 primary
    ans = reader.answer("多命中冲突测试", top_k=4)
    assert ans["status"] == "conflict" and ans["conflict"] is True
    assert {x["relation_id"] for x in ans["conflict_details"]} == {r_ab.id, r_ac.id, r_bd.id}
    for n in (a, b, c, d):
        assert n.id in ans["answer"]


def test_conflict_with_unadmitted_other_is_not_current_fact(tmp_path):
    mem = _mem(tmp_path); reader = MemoryReader(mem); adapter = MemoryReaderAdapter(mem)
    ev = _ev(mem)
    a = _node(mem, ev, "边界冲突测试甲", "边界冲突测试甲值 1")
    b = _node(mem, ev, "边界冲突测试乙", "边界冲突测试乙值 2")
    rel = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev.id])
    # 直接改状态模拟异常存量：关系仍 ACTIVE，但 b 已不在准入状态
    mem.repo.update_node(b.id, {"status": NodeStatus.CANDIDATE.value})
    result = adapter.lookup(MemoryQueryRequest("边界冲突测试", top_k=5, include_history=True))
    assert result.decision == AnswerDecision.ANSWERABLE
    assert [h.node_id for h in result.hits] == [a.id]
    assert result.conflicts == ()
    assert all(c.relation_id != rel.id for c in adapter.find_conflicts(a.id))
    assert [h.node_id for h in result.inactive_hits] == [b.id]
    ans = reader.answer("边界冲突测试", top_k=5)
    assert ans["status"] == "answered" and ans["conflict"] is False
    assert a.id in ans["answer"] and b.id not in ans["answer"]


def test_conflict_priority_and_insufficient_evidence(tmp_path):
    mem = _mem(tmp_path); reader = MemoryReader(mem); adapter = MemoryReaderAdapter(mem)
    ev1 = _ev(mem, "doc://p1", "一方完整")
    ev2 = _ev(mem, "doc://p2", "另一方")
    a = _node(mem, ev1, "优先级冲突测试甲", "优先级冲突测试甲值")
    b = _node(mem, ev2, "优先级冲突测试乙", "优先级冲突测试乙值")
    mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev1.id, ev2.id])
    # 让其中一方证据引用缺失：冲突优先级仍应高于证据完整性，绝非 ANSWERABLE
    mem.repo.update_node(b.id, {"evidence_ids": ["ev_missing_on_conflict"]})
    conflicted = adapter.lookup(MemoryQueryRequest("优先级冲突测试", top_k=3))
    assert conflicted.decision == AnswerDecision.CONFLICT
    assert conflicted.conflicts
    assert conflicted.evidence_complete is False
    assert any(e.missing for e in conflicted.citations)
    # 无冲突但证据缺失 -> INSUFFICIENT_EVIDENCE
    ev3 = _ev(mem, "doc://p3", "将失效")
    broken = _node(mem, ev3, "紫罗兰岛", "紫罗兰岛无证正文")
    mem.repo.update_node(broken.id, {"evidence_ids": ["ev_missing_on_answer"]})
    insufficient = adapter.lookup(MemoryQueryRequest("紫罗兰岛"))
    assert insufficient.decision == AnswerDecision.INSUFFICIENT_EVIDENCE
    assert insufficient.evidence_complete is False
    assert any(e.missing for e in insufficient.citations)
    assert reader.answer("紫罗兰岛")["status"] == "insufficient_evidence"
    # 证据为空同样不能 ANSWERABLE
    mem.repo.update_node(broken.id, {"evidence_ids": []})
    no_evidence = adapter.lookup(MemoryQueryRequest("紫罗兰岛"))
    assert no_evidence.decision == AnswerDecision.INSUFFICIENT_EVIDENCE


def test_revision_history_preserves_old_snapshot(tmp_path):
    mem = _mem(tmp_path); reader = MemoryReader(mem); adapter = MemoryReaderAdapter(mem)
    ev = _ev(mem)
    n = _node(mem, ev, "无冲突证据测试", "旧版本内容")
    mem.nodes.revise(n.id, {"content": "新版本内容"}, "政策修订", evidence_ids=[ev.id])
    mem.nodes.validate(n.id, actor="user")
    hist = adapter.revision_history(n.id)
    assert hist.node.version == 2 and hist.node.status == "VALIDATED"
    assert len(hist.revisions) == 1
    assert hist.revisions[0].snapshot["content"] == "旧版本内容"
    assert hist.revisions[0].version == 1
    assert len(hist.lineage) >= 1 and any(x.node_id == n.id for x in hist.lineage)
    legacy = reader.revision_history(n.id)
    assert legacy["version"] == 2 and legacy["revisions"][0]["snapshot"]["content"] == "旧版本内容"
    assert legacy["lineage"][0]["id"] == hist.lineage[0].node_id


def test_record_revision_returns_proposed_without_mutation(tmp_path):
    mem = _mem(tmp_path); reader = MemoryReader(mem)
    ev = _ev(mem)
    n = _node(mem, ev, "提议边界测试", "原内容 7 天")
    rel_ev = _ev(mem, "doc://rel", "关系")
    other = _node(mem, rel_ev, "提议边界测试乙", "另一内容")
    rel = mem.relations.add_relation(n.id, other.id, "RELATED_TO", [rel_ev.id])
    before_node = mem.repo.get_node(n.id).to_dict()
    with mem.db.cursor() as conn:
        events_before = conn.execute("SELECT COUNT(*) FROM knowledge_events").fetchone()[0]
        proposals_before = conn.execute("SELECT COUNT(*) FROM knowledge_proposals").fetchone()[0]
    with pytest.warns(DeprecationWarning):
        res = reader.record_revision(n.id, {"content": "新内容 10 天"}, "政策修订", [ev.id], actor="user")
    assert res["status"] == "PROPOSED" and res["persisted"] is False
    assert res["kind"] == "REVISE_NODE" and res["node_id"] == n.id
    assert res["changes"] == {"content": "新内容 10 天"}
    assert res["reason"] == "政策修订" and res["evidence_ids"] == [ev.id]
    assert res["evidence"][0]["evidence_id"] == ev.id
    after = mem.repo.get_node(n.id).to_dict()
    assert after["version"] == 1 and after["status"] == "VALIDATED"
    assert after["content"] == "原内容 7 天" and after == before_node
    assert mem.repo.list_revisions(n.id) == []
    assert mem.repo.get_relation(rel.id).status == "ACTIVE"
    with mem.db.cursor() as conn:
        assert conn.execute("SELECT COUNT(*) FROM knowledge_events").fetchone()[0] == events_before
        assert conn.execute("SELECT COUNT(*) FROM knowledge_proposals").fetchone()[0] == proposals_before
    with pytest.raises(PermissionError):
        reader.record_revision(n.id, {"content": "x"}, "x", [ev.id], actor="model:self")
    with pytest.raises(ValueError):
        reader.record_revision(n.id, {"content": "x"}, "", [ev.id], actor="user")
    with pytest.raises(ValueError):
        reader.record_revision(n.id, {"content": "x"}, "理由", [], actor="user")


def test_tokenize_migration_is_exact_and_layers_clean():
    assert runtime_tokenize is shared_tokenize
    cases = {
        "OntoMesh 的 v14-A val 5.9543 是什么": {
            "5", "5.9543", "9543", "ontomesh", "v14", "v14-a", "val", "么", "什", "是", "的"},
        "退货结转周期是几天": {
            "几", "几天", "周", "周期", "天", "是", "是几", "期", "期是", "结", "结转",
            "货", "货结", "转", "转周", "退", "退货"},
        "缓存上限是多少": {
            "上", "上限", "多", "多少", "存", "存上", "少", "是", "是多", "缓", "缓存", "限", "限是"},
        "苹果 水果": {"果", "果水", "水", "水果", "苹", "苹果"},
        "5\u3000天": {"5", "天"},
        "abc_def-1.2": {"1", "2", "abc", "abc_def-1.2", "def"},
        "": set(),
    }
    for text, expected in cases.items():
        assert shared_tokenize(text) == expected, text
        assert runtime_tokenize(text) == expected, text
    # cognitive 读层导入链不能反向拉入 assistant
    script = (
        "import sys; import cognitive.memory_reader, cognitive.memory_reader_adapter; "
        "assert 'assistant' not in sys.modules and 'assistant.runtime' not in sys.modules"
    )
    import subprocess, sys
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_real_readonly_database_query_preserves_hash():
    assert REAL_DB.exists()
    before = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    db = Database(REAL_DB, readonly=True)
    repo = Repository(db)
    class _Mem:
        pass
    mem = _Mem(); mem.repo = repo
    port = MemoryReaderAdapter(mem)
    reader = MemoryReader(mem)
    nodes = repo.find_nodes()
    if nodes:
        n = nodes[0]
        q = n.title[:4] or n.id
        port.get_node(n.id)
        port.revision_history(n.id)
        port.find_conflicts(n.id)
        if n.evidence_ids:
            port.get_evidence(n.evidence_ids)
    else:
        q = "不存在的查询"
    port.lookup(MemoryQueryRequest(q, top_k=2, include_history=True))
    reader.answer(q, top_k=2)
    after = hashlib.sha256(REAL_DB.read_bytes()).hexdigest()
    assert before == after
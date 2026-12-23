import pytest

from cognitive.structure_manager import ProposalError, content_fingerprint
from core.types import NodeStatus

GOOD = dict(node_type="FACT", title="OntoMesh v11 参数对齐后落后 baseM 0.82%",
            content="同一数据/tokenizer/seed 下 baseM bits/char 5.803，v11 5.851。", confidence=0.85)


def test_proposal_requires_known_kind_and_author(mem):
    with pytest.raises(ProposalError):
        mem.structure.propose_structure("DROP_TABLE", {}, "model:evo")
    with pytest.raises(ProposalError):
        mem.structure.propose_structure("CREATE_NODE", GOOD, "  ")


def test_apply_good_node_proposal(mem, ev):
    pid = mem.structure.propose_structure("CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "model:evo-0.5b")
    res = mem.structure.apply_structure(pid)
    assert res["status"] == "APPLIED" and res["node_status"] == NodeStatus.VALIDATED.value
    # 同一提议不能重复应用
    with pytest.raises(ProposalError):
        mem.structure.apply_structure(pid)


def test_bad_proposal_kept_as_candidate_not_promoted(mem):
    # 模型编造了一个不存在的证据 id
    pid = mem.structure.propose_structure(
        "CREATE_NODE", {**GOOD, "evidence_ids": ["ev_fabricated"]}, "model:evo-0.5b")
    res = mem.structure.apply_structure(pid)
    assert res["status"] == "APPLIED"                      # 提议被处理
    assert res["node_status"] == NodeStatus.CANDIDATE.value  # 但节点未获准入
    codes = [i["code"] for i in res["validation"]["issues"]]
    assert "unknown_evidence" in codes


def test_duplicate_detection_ignores_whitespace(mem, ev):
    mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    pid = mem.structure.propose_structure(
        "CREATE_NODE", {**GOOD, "content": " " + GOOD["content"].replace(" ", "  ") + "\n",
                        "evidence_ids": [ev.id]}, "model:evo")
    res = mem.structure.apply_structure(pid)
    assert res["node_status"] == NodeStatus.CANDIDATE.value
    assert "duplicate_content" in [i["code"] for i in res["validation"]["issues"]]


def test_revise_proposal_rejected_leaves_node_untouched(mem, ev):
    n = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    pid = mem.structure.propose_structure(
        "REVISE_NODE", {"node_id": n.id, "changes": {"title": ""}, "reason": "模型清空标题"},
        "model:evo-0.5b")
    res = mem.structure.apply_structure(pid)
    assert res["status"] == "REJECTED"
    after = mem.repo.get_node(n.id)
    assert after.title == GOOD["title"] and after.version == 1
    assert after.status == NodeStatus.VALIDATED.value


def test_revise_proposal_accepted_marks_revised(mem, ev):
    n = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    pid = mem.structure.propose_structure(
        "REVISE_NODE", {"node_id": n.id, "changes": {"confidence": 0.9}, "reason": "补充复现实验"},
        "model:evo-0.5b")
    res = mem.structure.apply_structure(pid)
    assert res["status"] == "APPLIED" and res["node_status"] == NodeStatus.REVISED.value
    assert mem.repo.get_node(n.id).version == 2


def test_analyze_and_find_related(mem, ev):
    a = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    b = mem.nodes.create_node(node_type="CONCEPT", title="Base-Matched", content="参数对齐的 vanilla 对照",
                              confidence=0.9, evidence_ids=[ev.id])
    mem.relations.add_relation(a.id, b.id, "RELATED_TO", [ev.id])
    info = mem.structure.analyze(a.id)
    assert info["validation"]["passed"] is True and info["relation_count"] == 1
    assert mem.structure.find_related(a.id) == [b.id]


def test_fingerprint_stable():
    assert content_fingerprint("A  B", "x\n y") == content_fingerprint("a b", "x y")
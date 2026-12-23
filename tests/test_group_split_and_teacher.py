"""GPT 审阅问题 1（来源级 Group Split）与问题 2（Teacher 独立验证通道）。"""
import pytest

from core.types import SampleStatus, TrainingSample
from learning.data_filter import DataFilter
from learning.dataset_builder import DatasetBuilder
from learning.dataset_registry import DatasetRegistry, compute_source_groups


def _approved_dataset(mem, ev):
    """三个互不共享节点的来源组：G1={a1,a2}, G2={b1,b2}, G3={c1,c2}（每组两个相连节点）。"""
    groups = []
    for name in ("alpha", "beta", "gamma"):
        n1 = mem.nodes.create_node(node_type="FACT", title=f"{name}-1 事实", content=f"{name} 的第一条事实内容。",
                                   confidence=0.9, evidence_ids=[ev.id])
        n2 = mem.nodes.create_node(node_type="FACT", title=f"{name}-2 事实", content=f"{name} 的第二条事实内容。",
                                   confidence=0.9, evidence_ids=[ev.id])
        groups.append((n1, n2))
    return groups


def test_samples_sharing_a_node_always_land_in_same_split(mem, ev):
    _approved_dataset(mem, ev)
    b, flt, reg = DatasetBuilder(mem), DataFilter(mem), DatasetRegistry(mem)
    samples = b.build_all()
    flt.run(samples)
    groups = compute_source_groups(mem, [mem.repo.get_training_sample(s.id) for s in samples])
    ids = [flt.review(s.id, True, "user").id for s in samples]
    ds = reg.create("gsplit", "v0.1", ids, seed=7)
    split_by_item = {i["sample_id"]: (i["split"], i["group_id"]) for i in ds["items"]}
    # 同组样本必须同划分
    by_group: dict[str, set[str]] = {}
    for sid, (sp, gid) in split_by_item.items():
        by_group.setdefault(gid, set()).add(sp)
    assert all(len(v) == 1 for v in by_group.values())
    assert ds["stats"]["val"] >= 1 and ds["stats"]["test"] >= 1 and ds["stats"]["train"] >= 1
    assert ds["stats"]["groups"] == len(by_group)
    assert reg.verify(ds["id"]) == []


def test_verify_detects_source_level_leakage(mem, ev):
    a = mem.nodes.create_node(node_type="FACT", title="共享节点", content="被两个划分同时引用的知识。", confidence=0.9, evidence_ids=[ev.id])
    s1 = TrainingSample(id="ts_l1", sample_type="fact_qa", messages=[{"role": "user", "content": "q1"}],
                        source_ids=[a.id], expected_answer="a1", status="APPROVED")
    s2 = TrainingSample(id="ts_l2", sample_type="fact_qa", messages=[{"role": "user", "content": "q2"}],
                        source_ids=[a.id], expected_answer="a2", status="APPROVED")
    mem.repo.insert_training_sample(s1); mem.repo.insert_training_sample(s2)
    mem.repo.insert_dataset("ds_fake", "fake", "v0", "m", {}, "", [("ts_l1", "train", "g1"), ("ts_l2", "val", "g2")])
    problems = DatasetRegistry(mem).verify("ds_fake")
    assert any(p.startswith(f"source_leakage:{a.id}") for p in problems)


def test_too_few_groups_rejected(mem, ev):
    n = mem.nodes.create_node(node_type="FACT", title="唯一来源", content="只有一个节点的知识。", confidence=0.9, evidence_ids=[ev.id])
    b, flt, reg = DatasetBuilder(mem), DataFilter(mem), DatasetRegistry(mem)
    samples = b.build_all(); flt.run(samples)
    ids = [flt.review(s.id, True, "user").id for s in samples]
    with pytest.raises(ValueError):
        reg.create("tiny", "v0", ids)          # 只有 1 个来源组


def test_teacher_sample_requires_independent_verification(mem, ev):
    evid = mem.nodes.create_node(node_type="FACT", title="依据节点", content="真实知识内容。", confidence=0.9, evidence_ids=[ev.id])
    flt = DataFilter(mem)
    teacher = TrainingSample(id="ts_t", sample_type="fact_qa", messages=[{"role": "user", "content": "q"}],
                             source_ids=[evid.id], expected_answer="teacher 答案", created_by="teacher:demo-model",
                             status="PENDING_REVIEW", license="demo", source_type="TEACHER_OUTPUT",
                             source_version="v", source_hash="h", transformation_version="0.1",
                             verification_status="FILTER_PASSED")
    mem.repo.insert_training_sample(teacher)
    with pytest.raises(PermissionError):                      # 没有独立验证 → 不能批准
        flt.review("ts_t", True, reviewer="user")
    with pytest.raises(PermissionError):                      # 自己不能验证自己
        flt.add_verification("ts_t", "EVIDENCE_CHECK", "teacher:demo-model", True, "答案正确", evid.id, "自证")
    with pytest.raises(ValueError):                           # 必须写明主张与依据，不能只打通过标签
        flt.add_verification("ts_t", "EVIDENCE_CHECK", "verifier:independent", True, "", evid.id)
    flt.add_verification("ts_t", "EVIDENCE_CHECK", "verifier:independent", False, "答案与节点正文一致", evid.id, "证据不一致")
    with pytest.raises(PermissionError):                      # 验证未通过不解锁
        flt.review("ts_t", True, reviewer="user")
    flt.add_verification("ts_t", "EVIDENCE_CHECK", "verifier:independent", True, "答案与节点正文一致", evid.id, "比对一致")
    s = mem.repo.get_training_sample("ts_t")
    assert s.verification_status == "EVIDENCE_VERIFIED"
    with pytest.raises(PermissionError):                      # auto 仍不能批
        flt.review("ts_t", True, reviewer="auto")
    assert flt.review("ts_t", True, reviewer="user").status == "APPROVED"
    assert [v["verification_type"] for v in mem.repo.list_verifications("ts_t")] == ["EVIDENCE_CHECK", "EVIDENCE_CHECK"]


def test_model_sample_cannot_self_certify_either(mem, ev):
    evid = mem.nodes.create_node(node_type="FACT", title="依据2", content="内容2。", confidence=0.9, evidence_ids=[ev.id])
    flt = DataFilter(mem)
    s = TrainingSample(id="ts_m", sample_type="fact_qa", messages=[{"role": "user", "content": "q"}],
                       source_ids=[evid.id], expected_answer="model 答案", created_by="model:evo-0.5b",
                       status="PENDING_REVIEW", license="internal", source_type="MODEL_OUTPUT",
                       source_version="v", source_hash="h", transformation_version="0.1")
    mem.repo.insert_training_sample(s)
    with pytest.raises(PermissionError):
        flt.add_verification("ts_m", "PROGRAM_TEST", "model:evo-0.5b", True, "答案正确", evid.id)
    with pytest.raises(ValueError):                           # 缺依据不解锁
        flt.add_verification("ts_m", "PROGRAM_TEST", "program:unit-test", True, "答案正确", "")
    flt.add_verification("ts_m", "PROGRAM_TEST", "program:unit-test", True, "答案与节点正文一致", "test:fact_qa_equality", "测试通过")
    assert flt.review("ts_m", True, reviewer="user").status == "APPROVED"

def test_union_includes_both_endpoints_and_all_multi_sources(mem, ev):
    """GPT 要求的两个边界：关系两端都参与 union；一样本多来源全部连通。"""
    a = mem.nodes.create_node(node_type="FACT", title="A", content="甲内容", confidence=0.9, evidence_ids=[ev.id])
    b = mem.nodes.create_node(node_type="FACT", title="B", content="乙内容", confidence=0.9, evidence_ids=[ev.id])
    c = mem.nodes.create_node(node_type="FACT", title="C", content="丙内容", confidence=0.9, evidence_ids=[ev.id])
    rel = mem.relations.add_relation(a.id, b.id, "RELATED_TO", [ev.id])
    s_rel = TrainingSample(id="s_rel", sample_type="relation_id", messages=[{"role": "user", "content": "q"}],
                           source_ids=[a.id, b.id, rel.id], expected_answer="RELATED_TO", source_type="KNOWLEDGE_GRAPH")
    s_only_b = TrainingSample(id="s_b", sample_type="fact_qa", messages=[{"role": "user", "content": "q"}],
                              source_ids=[b.id], expected_answer="乙内容")
    s_only_c = TrainingSample(id="s_c", sample_type="fact_qa", messages=[{"role": "user", "content": "q"}],
                              source_ids=[c.id], expected_answer="丙内容")
    s_multi = TrainingSample(id="s_multi", sample_type="fact_qa", messages=[{"role": "user", "content": "q"}],
                             source_ids=[b.id, c.id, ev.id], expected_answer="x")
    g = compute_source_groups(mem, [s_rel, s_only_b, s_only_c, s_multi])
    assert g["s_rel"] == g["s_b"] == g["s_c"] == g["s_multi"]   # 关系两端 + 多来源全部连通


def test_revised_node_makes_old_sample_stale(mem, ev):
    n = mem.nodes.create_node(node_type="FACT", title="会被修订的事实", content="原内容 v1。", confidence=0.9, evidence_ids=[ev.id])
    samples = DatasetBuilder(mem).build_all()
    flt = DataFilter(mem)
    flt.run(samples)
    target = next(s for s in samples if n.id in s.source_ids)
    assert flt.check(target) == []
    mem.nodes.revise(n.id, {"content": "修订后的内容 v2。"}, reason="更正")
    mem.nodes.validate(n.id)          # 重新准入（version=2）
    assert "stale_source_hash" in flt.check(target)

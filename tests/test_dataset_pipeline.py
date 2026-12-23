import pytest

from core.types import SampleStatus, TrainingSample
from learning.data_filter import DataFilter, dedupe_hash
from learning.dataset_builder import BUILD_VERSION, DatasetBuilder
from learning.dataset_registry import DatasetRegistry


def _fixture(mem, ev):
    fact = mem.nodes.create_node(node_type="FACT", title="OntoMesh v11 参数量", content="v11 参数量 1.3569M。",
                                 confidence=0.9, evidence_ids=[ev.id])
    concept = mem.nodes.create_node(node_type="CONCEPT", title="参数量匹配", content="在相同总参数量下比较两个模型结构的对照方法。",
                                    confidence=0.9, evidence_ids=[ev.id])
    hyp = mem.nodes.create_node(node_type="HYPOTHESIS", title="三通道可改善长程依赖", content="三通道结构可能改善长程依赖。",
                                confidence=0.8, evidence_ids=[ev.id])
    exp = mem.nodes.create_node(node_type="EXPERIMENT", title="v14-A 验证实验", content="v14-A 的 bits/char 5.920 劣于基线 5.803。",
                                confidence=0.9, evidence_ids=[ev.id])
    rel = mem.relations.add_relation(exp.id, hyp.id, "CONTRADICTS", [ev.id])
    mem.nodes.create_node(node_type="FACT", title="未准入的传闻", content="三通道一定有效。", confidence=0.2, evidence_ids=[ev.id])
    return dict(fact=fact, concept=concept, hyp=hyp, exp=exp, rel=rel)


def test_builder_never_turns_hypothesis_into_fact(mem, ev):
    f = _fixture(mem, ev)
    samples = DatasetBuilder(mem).build_all()
    types = {s.sample_type for s in samples}
    assert {"fact_qa", "concept_classify", "hypothesis_judge", "experiment_analysis", "relation_id", "correction"} <= types
    for s in samples:
        if s.sample_type == "fact_qa":
            assert f["hyp"].id not in s.source_ids and f["exp"].id not in s.source_ids
            assert "三通道" not in s.messages[-1]["content"]
    hj = next(s for s in samples if s.sample_type == "hypothesis_judge")
    assert hj.source_ids[0] == f["hyp"].id and "未验证假设" in hj.expected_answer
    assert "已验证事实" in hj.messages[0]["content"]
    # 未准入节点（CANDIDATE）不参与任何样本
    assert all("未准入" not in s.messages[-1]["content"] for s in samples)


def test_builder_correction_and_real_contradicts(mem, ev):
    f = _fixture(mem, ev)
    samples = DatasetBuilder(mem).build_all()
    corr = next(s for s in samples if s.sample_type == "correction")
    assert "不能直接当作结论" in corr.expected_answer and "5.920" in corr.expected_answer
    assert set([f["hyp"].id, f["exp"].id, f["rel"].id]) <= set(corr.source_ids)
    # 关系撤回 → correction / relation_id 立刻消失（关系生命周期生效）
    mem.relations.retract_relation(f["rel"].id, "撤回")
    types = [s.sample_type for s in DatasetBuilder(mem).build_all()]
    assert "correction" not in types and "relation_id" not in types


def test_builder_lineage_expected_answer_determinism(mem, ev):
    _fixture(mem, ev)
    b = DatasetBuilder(mem)
    s1, s2 = b.build_all(), DatasetBuilder(mem).build_all()
    assert [s.id for s in s1] == [s.id for s in s2]                    # 确定性 id
    assert b.save(s1)["new"] == len(s1) and b.save(s1)["existing"] == len(s1)
    for s in s1:
        assert s.expected_answer.strip()
        assert s.transformation_version == BUILD_VERSION
        assert s.source_hash and s.source_version.startswith("schema") and s.source_type and s.license == "internal"
        assert s.status == SampleStatus.DRAFT.value


def test_builder_multistep_chain(mem, ev):
    a = mem.nodes.create_node(node_type="CONCEPT", title="节点A", content="A 描述", confidence=0.9, evidence_ids=[ev.id])
    b = mem.nodes.create_node(node_type="CONCEPT", title="节点B", content="B 描述", confidence=0.9, evidence_ids=[ev.id])
    c = mem.nodes.create_node(node_type="CONCEPT", title="节点C", content="C 描述", confidence=0.9, evidence_ids=[ev.id])
    mem.relations.add_relation(a.id, b.id, "PART_OF", [ev.id])
    mem.relations.add_relation(b.id, c.id, "PART_OF", [ev.id])
    ms = [s for s in DatasetBuilder(mem).build_all() if s.sample_type == "multi_step"]
    assert len(ms) == 1 and ms[0].expected_answer == "节点B"
    assert {a.id, b.id, c.id} <= set(ms[0].source_ids)


def test_filter_pipeline_and_review_permissions(mem, ev):
    _fixture(mem, ev)
    builder, flt = DatasetBuilder(mem), DataFilter(mem)
    samples = builder.build_all()
    res = flt.run(samples)
    assert res["pending_review"] == len(samples) and res["rejected"] == 0
    assert all(s.status == "PENDING_REVIEW" and s.verification_status == "FILTER_PASSED" for s in samples)

    # 重复样本（同批）
    dup = TrainingSample(**{**samples[0].__dict__, "id": "ts_dup"})
    r = flt.run([samples[0], dup], persist=False)
    assert r["rejected"] == 1 and "duplicate_sample" in r["results"][1].issues

    # Teacher 产出：没有血缘/许可 → 过滤拒绝；就算伪造齐全也不能被"自动"批准
    teacher = TrainingSample(id="ts_teacher", sample_type="fact_qa", messages=samples[0].messages,
                             source_ids=samples[0].source_ids, expected_answer="教师答案",
                             created_by="teacher:demo", license="demo")
    assert "missing_lineage:source_hash" in flt.check(teacher)
    mem.repo.insert_training_sample(TrainingSample(**{**teacher.__dict__, "status": "PENDING_REVIEW"}))
    with pytest.raises(PermissionError):
        flt.review("ts_teacher", True, reviewer="auto")
    with pytest.raises(PermissionError):
        flt.review("ts_teacher", True, reviewer="user")       # created_by 是 teacher，任何人都不能批准

    # 正常样本：非人工不能批；人工批准 / 拒绝
    s0 = samples[0]
    with pytest.raises(PermissionError):
        flt.review(s0.id, True, reviewer="teacher")
    assert flt.review(s0.id, True, reviewer="user").status == "APPROVED"
    s1 = samples[1]
    assert flt.review(s1.id, False, reviewer="user").status == "REJECTED"
    with pytest.raises(ValueError):
        flt.review(s1.id, True, reviewer="user")              # REJECTED 不可逆


def test_filter_blocks_source_after_node_deprecated(mem, ev):
    f = _fixture(mem, ev)
    flt = DataFilter(mem)
    samples = DatasetBuilder(mem).build_all()
    mem.nodes.deprecate(f["fact"].id, "发现错误")
    fact_samples = [s for s in samples if f["fact"].id in s.source_ids]
    assert fact_samples
    for s in fact_samples:
        issues = flt.check(s)
        assert any(i.startswith("source_not_admitted") for i in issues)


def test_filter_rejects_type_mismatch(mem, ev):
    f = _fixture(mem, ev)
    fake = TrainingSample(id="ts_fake", sample_type="fact_qa",
                          messages=[{"role": "user", "content": "三通道结构能改善长程依赖吗？"}],
                          source_ids=[f["hyp"].id], expected_answer="能。", source_type="KNOWLEDGE_NODE",
                          source_version="v", source_hash="h", transformation_version="0.1", license="internal")
    issues = DataFilter(mem).check(fake)
    assert any(i.startswith("type_source_mismatch") for i in issues)


def test_registry_deterministic_split_export_and_trace(mem, ev):
    _fixture(mem, ev)
    builder, flt, reg = DatasetBuilder(mem), DataFilter(mem), DatasetRegistry(mem)
    samples = builder.build_all()
    flt.run(samples)
    approved = [flt.review(s.id, True, "user").id for s in samples]
    ds = reg.create("ontomesh-seed", "v0.1", approved, seed=7)
    assert ds["stats"]["total"] == len(approved) and ds["stats"]["train"] + ds["stats"]["val"] + ds["stats"]["test"] == len(approved)
    assert ds["stats"]["val"] >= 1 and ds["stats"]["test"] >= 1
    # 同输入 → 同 manifest / 同划分
    reg2 = DatasetRegistry(mem)
    ds_again = reg2.create("ontomesh-seed", "v0.1", list(reversed(approved)), seed=7)
    assert ds_again["id"] == ds["id"] and ds_again["manifest_hash"] == ds["manifest_hash"]
    # 导出逐字节确定
    e1, e2 = reg.export(ds["id"]), reg.export(ds["id"])
    assert reg.export_digest(e1) == reg.export_digest(e2)
    assert reg.verify(ds["id"]) == []
    # 训练轮含 expected_answer 作为 assistant
    first = e1["splits"]["train"][0]
    assert first["messages"][-1]["role"] == "assistant" and first["messages"][-1]["content"]
    # 未批准样本不能进数据集
    mem.repo.insert_training_sample(TrainingSample(id="ts_pending", sample_type="fact_qa", messages=[{"role": "user", "content": "x"}],
                                                   source_ids=approved[:1], expected_answer="y", status="PENDING_REVIEW"))
    with pytest.raises(ValueError):
        reg.create("bad", "v1", approved + ["ts_pending"])
    # 回溯：修改某原始节点 → 找到受影响样本与数据集
    tr = reg.trace_source(ev.id)
    assert tr["affected_samples"] and tr["datasets"][0]["dataset_id"] == ds["id"]
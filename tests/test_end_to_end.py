"""端到端：模拟一条实验记录 → 知识对象 → 校验 → 修订 → 导出（M1 DoD 的冒烟闭环）。"""
import json

from core.types import NodeStatus, TrainingSample


def test_experiment_record_to_digest(mem):
    ev = mem.nodes.add_evidence("EXPERIMENT_LOG", "ontomesh/v14a.log",
                                excerpt="val=5.9543 bits=5.920", license="internal")
    hyp = mem.nodes.create_node(
        node_type="HYPOTHESIS", title="理通道读取象数可提升表征",
        content="把理的 Q 改为来自 hr、K/V 来自同层 concat(ho,hn)，预期带来增益。",
        confidence=0.7, evidence_ids=[ev.id], tags=["ontomesh", "v14"], actor="user")
    res = mem.nodes.create_node(
        node_type="EXPERIMENT", title="v14-A 结果",
        content="val 5.9543 / bits 5.920，比 v11 差 1.2%，比 baseM 差 2.0%；假设未获支持。",
        confidence=0.9, evidence_ids=[ev.id], tags=["ontomesh", "v14"], actor="user")
    assert hyp.status == res.status == NodeStatus.VALIDATED.value

    mem.relations.add_relation(res.id, hyp.id, "CONTRADICTS", [ev.id])
    # 修订：结论需要补充"失败原因归属"的限定
    mem.nodes.revise(res.id, {"content": "val 5.9543；假设未获支持，但结论仅限 v14-A 设计（理读象数导致理失去自身历史）。"},
                     reason="补充归因限定", actor="user")
    assert mem.nodes.validate(res.id).passed

    # 模型提议一个合规的后续假设 → 允许入库
    pid = mem.structure.propose_structure(
        "CREATE_NODE",
        {"node_type": "HYPOTHESIS", "title": "v14-A+ 保留理自身自注意力",
         "content": "Q_r=W_Q·h_r，K/V=W_KV·[h_r;h_o;h_n]，需 GPU 阶段验证。",
         "confidence": 0.65, "evidence_ids": [ev.id]},
        "model:evo-0.5b")
    out = mem.structure.apply_structure(pid)
    assert out["node_status"] == NodeStatus.VALIDATED.value

    # 从知识节点导出可溯源训练样本
    sample = TrainingSample(
        id="ts_demo", sample_type="correction",
        messages=[{"role": "user", "content": "v14-A 的结论是什么？"},
                  {"role": "assistant", "content": res.content}],
        source_ids=[res.id, ev.id], status="PENDING_REVIEW", created_by="dataset_builder")
    mem.repo.insert_training_sample(sample)

    d = mem.digest()
    assert d["counts"]["knowledge_nodes"] == 3
    assert d["counts"]["knowledge_relations"] == 1
    assert len(mem.repo.list_revisions(res.id)) == 1
    json.dumps(d, ensure_ascii=False)  # 可序列化导出
    assert mem.repo.list_training_samples()[0].source_ids == [res.id, ev.id]
"""B 阶段前冻结 Teacher 基准题库：题面不含答案、不可覆盖、可校验。"""
import json
from pathlib import Path

import pytest

from learning.data_filter import DataFilter
from learning.dataset_builder import DatasetBuilder
from learning.dataset_registry import DatasetRegistry
import scripts.freeze_benchmark as fb


def _dataset_with_facts(mem, ev, n=8):
    for i in range(n):
        mem.nodes.create_node(node_type="FACT", title=f"事实{i} 标题", content=f"事实{i} 的唯一内容，仅用于来源组 {i}。",
                              confidence=0.9, evidence_ids=[ev.id])
    b, flt, reg = DatasetBuilder(mem), DataFilter(mem), DatasetRegistry(mem)
    samples = b.build_all()
    flt.run(samples)
    ids = [flt.review(s.id, True, "user").id for s in samples]
    return reg.create("bench-src", "v0.1", ids, seed=7)


def test_freeze_exports_questions_without_answers_and_is_immutable(mem, ev, tmp_path):
    ds = _dataset_with_facts(mem, ev)
    out_root = tmp_path / "benchmarks"
    m = fb.freeze(mem, dataset_name="bench-src", dataset_version="v0.1",
                  benchmark="tb", benchmark_version="v0.1", out_root=out_root, quota={"fact_qa": 3})
    bdir = out_root / "tb-v0.1"
    assert m["counts"]["total"] == 3 and m["immutable"] is True
    q = json.loads((bdir / "tb-v0.1.questions.json").read_text(encoding="utf-8"))
    k = json.loads((bdir / "tb-v0.1.answer_key.json").read_text(encoding="utf-8"))
    qtext = (bdir / "tb-v0.1.questions.json").read_text(encoding="utf-8")
    assert "expected_answer" not in qtext and "reference_answer" not in qtext
    for it in q["items"]:
        assert [x["role"] for x in it["messages"]] == ["system", "user"]
        assert it["item_id"] in k["items"] and "expected_answer" not in it
    # 只取 train 划分
    train_ids = {i["sample_id"] for i in ds["items"] if i["split"] == "train"}
    assert all(v["original_sample_id"] in train_ids and v["split"] == "train" for v in k["items"].values())
    assert fb.verify(bdir) == []
    # 不可覆盖
    with pytest.raises(FileExistsError):
        fb.freeze(mem, dataset_name="bench-src", dataset_version="v0.1",
                  benchmark="tb", benchmark_version="v0.1", out_root=out_root, quota={"fact_qa": 3})


def test_verify_detects_tampering_and_answer_leak(mem, ev, tmp_path):
    _dataset_with_facts(mem, ev)
    out_root = tmp_path / "benchmarks"
    fb.freeze(mem, dataset_name="bench-src", dataset_version="v0.1",
              benchmark="tb", benchmark_version="v0.1", out_root=out_root, quota={"fact_qa": 2})
    bdir = out_root / "tb-v0.1"
    qp = bdir / "tb-v0.1.questions.json"
    # 篡改题面 → 哈希不一致
    q = json.loads(qp.read_text(encoding="utf-8")); q["items"][0]["messages"][1]["content"] += " 改"
    qp.write_text(json.dumps(q, ensure_ascii=False), encoding="utf-8")
    problems = fb.verify(bdir)
    assert any("sha256" in p for p in problems)
    # 即使重写 manifest 哈希，泄漏答案字段也必须被识破
    m = json.loads((bdir / "tb-v0.1.manifest.json").read_text(encoding="utf-8"))
    m["files"]["questions"]["sha256"] = fb._sha256_file(qp)
    q["items"][0]["expected_answer"] = "泄漏"
    qp.write_text(json.dumps(q, ensure_ascii=False), encoding="utf-8")
    m["files"]["questions"]["sha256"] = fb._sha256_file(qp)
    (bdir / "tb-v0.1.manifest.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    assert any("答案" in p for p in fb.verify(bdir))
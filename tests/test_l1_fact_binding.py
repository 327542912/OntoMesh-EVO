"""L1 Fact Binding Validation v0.1：预注册、控制 A/B、配对结果与决策门槛。"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data/l1_fact_binding_v0.1"
PREREG = DIR / "preregistration.json"
REPORT = DIR / "report.json"


def test_l1_preregistration_and_templates():
    p = json.loads(PREREG.read_text(encoding="utf-8"))
    assert p["name"] == "Tiny GPT L1 Fact Binding Validation v0.1"
    assert p["status"] == "PREREGISTERED_BEFORE_RUN"
    assert p["model_config"] == "149k" and p["params"] == 149184
    assert p["lr"] == 1e-3 and p["steps"] == 600 and p["batch"] == 4
    assert p["seeds"] == [7, 13, 29]
    assert len(p["facts"]) == 8
    assert len({f["value"] for f in p["facts"]}) == 8  # 8 个不重复值
    assert len(p["train_templates"]) == 2 and len(p["test_templates"]) == 3
    assert p["train_items"] == 16 and p["heldout_items"] == 24
    # 训练/测试模板无字面重叠
    train_p = {t.format(id=f["id"]) for t in p["train_templates"] for f in p["facts"]}
    test_p = {t.format(id=f["id"]) for t in p["test_templates"] for f in p["facts"]}
    assert train_p.isdisjoint(test_p)
    assert p["decision_rules"]["proceed_to_hidden_state_only_if"] == "stable_high"


def test_l1_controls_a_and_b():
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    ca = r["control_a_lookup_baseline"]
    assert set(ca) == {"original_mapping", "permuted_seed7", "permuted_seed13", "permuted_seed29"}
    for v in ca.values():
        assert v["train"] == v["train_total"] == 16
        assert v["heldout"] == v["heldout_total"] == 24
    cb = r["control_b_same_template"]
    assert cb["original"] == {str(s): {"passed": 16, "total": 16} for s in (7, 13, 29)}
    assert cb["permuted"] == {str(s): {"passed": 16, "total": 16} for s in (7, 13, 29)}
    # 6 个 run：original/permuted ×3 seeds，全部真实 149,184 参数、固定 lr=1e-3
    runs = r["runs"]
    assert len(runs) == 6
    assert all(x["params"] == 149184 and x["lr"] == 1e-3 and x["steps"] == 600 for x in runs)
    assert [x["params"] for x in runs] == [149184] * 6


def test_l1_paired_results_and_decision_guard():
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    d = r["decision"]
    orig = [x for x in r["runs"] if x["tag"] == "original"]
    perm = [x for x in r["runs"] if x["tag"] == "permuted"]
    assert [x["seed"] for x in orig] == [7, 13, 29]
    assert [x["seed"] for x in perm] == [7, 13, 29]
    assert [x["final"]["heldout_passed"] for x in orig] == [2, 3, 7]
    assert [x["final"]["heldout_passed"] for x in perm] == [1, 1, 3]
    assert [x["final"]["train_passed"] for x in orig] == [16, 16, 16]
    assert [x["final"]["train_passed"] for x in perm] == [16, 16, 16]
    assert d["original_heldout_rate"] == 0.1667
    assert d["permuted_heldout_rate"] == 0.0694
    assert d["control_a_ok"] is True
    assert d["same_template_stable"] is True
    assert d["template_dependent"] is True
    assert d["binding_above_control"] is True
    # 三个 seed 原值都高于置换，但仍远低于 ≥0.50 且 gap ≥0.25 的推进门槛
    assert all(o > p for o, p in zip(d["original_heldout"], d["permuted_heldout"]))
    assert d["stable_high"] is False
    assert d["decision"] == "WEAK_SIGNAL_ABOVE_CONTROL_NEEDS_REPLICATION"
    assert "TEMPLATE_DEPENDENT" in d["labels"]
    assert d["allowed_to_proceed_to_hidden_state"] is False
    assert [p["delta"] for p in d["paired_by_seed"]] == [1 / 24, 2 / 24, 4 / 24]
    # 逐事实配对结果完整
    assert all(len(x["per_fact"]) == 8 for x in r["runs"])
    for x in orig:
        assert sum(f["heldout_passed"] for f in x["per_fact"]) == x["final"]["heldout_passed"]
        assert all(f["heldout_total"] == 3 and f["train_total"] == 2 for f in x["per_fact"])
    # 保留 late checkpoint 回落：同模板 fit 200 步已满，但 heldout 在 seed7/13 后期下降
    o7 = next(x for x in orig if x["seed"] == 7)
    o13 = next(x for x in orig if x["seed"] == 13)
    assert o7["checkpoints"]["200"]["train_passed"] == 16
    assert o7["checkpoints"]["200"]["heldout_passed"] == 3 and o7["checkpoints"]["600"]["heldout_passed"] == 2
    assert o13["checkpoints"]["200"]["heldout_passed"] == 6 and o13["checkpoints"]["600"]["heldout_passed"] == 3
    # 后验输出形态：原值跨模板一致输出 6/24 事实-seed 对，置换 0/24；仅作调试线索
    ph = r["posthoc_output_diagnostics"]
    assert ph["original"]["fact_seed_pairs"] == 24
    assert ph["permuted"]["fact_seed_pairs"] == 24
    assert ph["original"]["all3_identical_norm"] == 6
    assert ph["permuted"]["all3_identical_norm"] == 0
    assert ph["original"]["any_subsequence_near"] == 14
    assert ph["permuted"]["any_subsequence_near"] == 11
    assert ph["original"]["facts_with_any_exact"] == 6
    assert ph["permuted"]["facts_with_any_exact"] == 4
    # 典型近截断：seed13 的 F2/F3/F6 三条模板分别稳定输出 3作日/5作日/签日
    o13_facts = {f["fact_id"]: f for f in o13["per_fact"]}
    assert [o["raw_output"] for o in o13_facts["F2"]["heldout_outputs"]] == ["3作日", "3作日", "3作日"]
    assert [o["raw_output"] for o in o13_facts["F3"]["heldout_outputs"]] == ["5作日", "5作日", "5作日"]
    assert [o["raw_output"] for o in o13_facts["F6"]["heldout_outputs"]] == ["签日", "签日", "签日"]
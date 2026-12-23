"""Tiny GPT 参数学习与认知一致性实验 v0.2 报告完整性 + 预注册探针结构。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "data/param_learning_v0.2/report.json"


def test_v02_report_covers_configs_seeds_groups_and_consistency():
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    assert r["version"] == "v0.2" and len(r["runs"]) == 6
    assert {(x["config"], x["seed"]) for x in r["runs"]} == {(c, s) for c in ("149k", "694k") for s in (7, 13, 29)}
    for run in r["runs"]:
        assert set(run["groups"]) == {"A_no_training", "B_new_facts_only", "C_new_facts_plus_correction"}
        for g in ("B_new_facts_only", "C_new_facts_plus_correction"):
            gd = run["groups"][g]
            assert set(gd["consistency"]) >= {"old_version_traceable", "new_fact_adoption", "stale_fact_leakage", "cross_system_disagreement"}
            assert gd["rollback"]["memory_still_v2"] is True
            assert gd["correction_eval"]["total"] == 1
        assert run["memory_f1"]["old_version_traceable"] is True
        assert run["conflict_detection"]["passed"] is True
    s = r["summary_by_config"]
    for cfg in ("149k", "694k"):
        assert s[cfg]["n_seeds"] == 3
        assert s[cfg]["B_new_fact_adoption_rate"] == 1.0 and s[cfg]["C_new_fact_adoption_rate"] == 1.0
        assert s[cfg]["B_correction_probe_mean"] == 0.0 and s[cfg]["C_correction_probe_mean"] == 1.0
        assert s[cfg]["B_rewrite_mean"] == 0.0 and s[cfg]["B_composition_mean"] == 0.0
    assert (ROOT / "TinyGPT参数学习与认知一致性实验_v0.2.md").exists()


def test_probe_prompts_not_used_as_training_standard_questions():
    probes = json.loads((ROOT / "data/param_learning_v0.1/capability-probes-prereg-v0.1.json").read_text(encoding="utf-8"))["probes"]
    from training.param_learning_v2 import FACTS, NOISE
    train_q = {q for _, q, _, _ in FACTS} | {q for _, q, _ in NOISE}
    rewrite_comp = [p for p in probes if p["group"] in ("rewrite", "composition")]
    assert len(rewrite_comp) == 12
    assert not [p["id"] for p in rewrite_comp if p["prompt"] in train_q]

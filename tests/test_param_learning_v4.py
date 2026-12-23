"""v0.4-A 回放/干扰预算与 v0.4-B 事实版本/条件监督：数据冻结、预算一致性与报告完整性。"""
import json
from pathlib import Path

from training.param_learning_v3 import PROBES_FILE, score_probe

ROOT = Path(__file__).resolve().parent.parent
A_REPORT = ROOT / "data/param_learning_v0.4/replay-budget/report.json"
B_REPORT = ROOT / "data/param_learning_v0.4/version-condition/report.json"
B_TRAIN = ROOT / "data/param_learning_v0.4/version-condition/train-samples-v0.4.json"
B_HELD = ROOT / "data/param_learning_v0.4/version-condition/heldout-probes-v0.4.json"


def _load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_v04b_datasets_are_independent_and_preregistered():
    tr = _load(B_TRAIN); he = _load(B_HELD)
    assert tr["purpose"] == "training_only" and len(tr["samples"]) == 31
    assert tr["type_counts"] == {"current": 8, "stale_negation": 8, "condition_change": 8, "version_compare": 7}
    assert he["status"] == "PREREGISTERED_NOT_RUN" and len(he["probes"]) == 31
    assert he["counts"] == {"current": 8, "stale_negation": 8, "condition_change": 8, "version_compare": 7}
    tq = {s["prompt"] for s in tr["samples"]}; hq = {p["prompt"] for p in he["probes"]}
    assert not (tq & hq)
    assert all(len({p["kind"] for p in he["probes"]}) == 4 for _ in [0])
    # 三类永久负基线仍来自冻结 v0.3 探针文件
    v3 = _load(PROBES_FILE)
    assert v3["status"] == "PREREGISTERED_NOT_RUN" and len(v3["probes"]) == 32


def test_v04_strict_scorer_rejects_contradictory_combination_answer():
    p = {p["id"]: p for p in _load(PROBES_FILE)["probes"]}
    assert score_probe(p["v3p_031"], "超过") is True
    assert score_probe(p["v3p_031"], "未超过") is False
    assert score_probe(p["v3p_031"], "在期限内超过") is False  # 自相矛盾输出不得借“超过”关键词通过


def test_v04a_replay_budget_report_structure_and_equal_tokens():
    r = _load(A_REPORT)
    assert r["version"] == "v0.4-A" and r["status"] == "EXPLORATORY_MULTI_SEED"
    assert r["budget_check_all_equal"] is True
    assert r["design"]["phase_processed_tokens_expected"] == (480 + 60) * 4 * 104 == 224640
    assert len(r["runs"]) == 6 and len(r["arms"]) == 5
    assert {(x["config"], x["seed"]) for x in r["runs"]} == {(c, s) for c in ("149k", "694k") for s in (7, 13, 29)}
    expected_base_tokens = {"149k": 480 * 4 * 104, "694k": 700 * 4 * 104}
    for run in r["runs"]:
        assert run["base_old_retention"]["passed"] == 6
        assert run["base_train"]["processed_tokens"] == expected_base_tokens[run["config"]]
        assert run["rollback"]["param_f1"]["rows"][0]["raw_output"] == "7天"
        arm_names = {a["name"] for a in r["arms"]}
        assert set(run["arms"]) == arm_names
        phase_totals = set()
        for name, a in run["arms"].items():
            assert a["budget"]["processed_tokens_new"] == 480 * 4 * 104
            assert a["budget"]["processed_tokens_interference"] == 60 * 4 * 104
            phase_totals.add(a["budget"]["processed_tokens_phases_total"])
            assert a["after_new_phase"]["old_retention_F2_F6"]["total"] == 5
            assert a["after_new_phase"]["new_facts"]["total"] == 3
            assert a["after_interference"]["old_retention_F2_F6"]["total"] == 5
            assert a["after_interference"]["new_facts"]["total"] == 3
            assert (a["negative_baselines"]["by_kind"]["paraphrase"]["total"],
                    a["negative_baselines"]["by_kind"]["confusion"]["total"],
                    a["negative_baselines"]["by_kind"]["combination"]["total"]) == (16, 8, 8)
            c = a["memory_consistency"]["consistency"]
            assert c["rollback_restores_state"] is True and c["stale_fact_leakage"] is False
            assert c["old_version_traceable"] is True and c["conflict_detection"] is True
        assert phase_totals == {224640}  # 同 seed 所有臂 processed token 严格一致


def test_v04a_replay_budget_results_show_continuous_vs_remediation_split():
    r = _load(A_REPORT); s = r["summary_by_config"]
    for cfg in ("149k", "694k"):
        arms = s[cfg]["arms"]
        # 新知识阶段：A–D 25%回放保持旧事实 1.0；E 0%回放旧事实 0（随后靠干扰阶段补救）
        for n in ("A_25new_then_noise_only", "B_25new_then_10old_replay", "C_25new_then_25old_replay", "D_25new_then_25mixed_replay"):
            assert arms[n]["old_retention_after_new_phase_mean"] == 1.0
            assert arms[n]["new_facts_after_new_phase_mean"] == 1.0
        assert arms["E_0new_then_25old_replay"]["old_retention_after_new_phase_mean"] == 0.0
        assert arms["E_0new_then_25old_replay"]["new_facts_after_new_phase_mean"] == 1.0
        # 干扰阶段纯噪声：旧/新事实基本归零
        assert arms["A_25new_then_noise_only"]["old_retention_final_mean"] <= 0.1
        assert arms["A_25new_then_noise_only"]["new_facts_final_mean"] == 0.0
        # 少量保护仍不足；25% 旧回放显著好于纯噪声但不完美
        assert arms["B_25new_then_10old_replay"]["old_retention_final_mean"] < 0.65
        assert arms["B_25new_then_10old_replay"]["new_facts_final_mean"] == 0.0
        assert arms["C_25new_then_25old_replay"]["old_retention_final_mean"] >= 0.8
        assert arms["C_25new_then_25old_replay"]["new_facts_final_mean"] <= 0.12
        # 混合回放：旧保持不如 C 的 694k，但唯一同时保住大部分新事实（D 新事实 ≥0.88）
        assert arms["D_25new_then_25mixed_replay"]["old_retention_final_mean"] >= 0.73
        assert arms["D_25new_then_25mixed_replay"]["new_facts_final_mean"] >= 0.888
        # E 事后补救：旧事实从 0 恢复到 0.6/0.93，但新事实没有回放→全丢；不等于持续保护
        assert arms["E_0new_then_25old_replay"]["old_retention_final_mean"] >= 0.6
        assert arms["E_0new_then_25old_replay"]["new_facts_final_mean"] == 0.0
        assert arms["D_25new_then_25mixed_replay"]["memory_new_adoption_rate"] == 1.0
        # 永久负基线：条件混淆/组合在全部臂均为 0，改写保持低位
        for n, v in arms.items():
            assert v["negative_confusion_mean"] == 0.0 and v["negative_combination_mean"] == 0.0
            assert v["negative_paraphrase_mean"] <= 0.1
    assert s["694k"]["arms"]["C_25new_then_25old_replay"]["memory_new_adoption_rate"] == round(1 / 3, 4)
    assert s["694k"]["arms"]["E_0new_then_25old_replay"]["memory_new_adoption_rate"] == 0.0


def test_v04b_report_structure_budget_and_independence():
    r = _load(B_REPORT)
    assert r["version"] == "v0.4-B" and r["status"] == "EXPLORATORY_MULTI_SEED"
    assert r["budget_check_all_equal"] is True and r["design"]["processed_tokens_per_arm_expected"] == 480 * 4 * 104 == 199680
    assert len(r["runs"]) == 6 and len(r["arms"]) == 2
    ind = r["probe_independence"]
    assert ind["exact_prompt_overlap"] == 0 and ind["max"] <= 0.35
    assert r["heldout_status_in_file"] == "PREREGISTERED_NOT_RUN"
    assert r["heldout_counts"] == {"current": 8, "stale_negation": 8, "condition_change": 8, "version_compare": 7}
    for run in r["runs"]:
        assert run["base_old_retention"]["passed"] == 6
        assert run["rollback"]["param_f1"]["rows"][0]["raw_output"] == "7天"
        totals = set()
        for name, a in run["arms"].items():
            assert a["budget"]["processed_tokens"] == 199680
            totals.add(a["budget"]["processed_tokens"])
            assert a["supervision_prompt_fit"]["total"] == 31 and a["heldout"]["total"] == 31
            assert a["negative_baselines"]["total"] == 32
            c = a["memory_consistency"]["consistency"]
            assert c["rollback_restores_state"] is True and c["stale_fact_leakage"] is False
            assert c["old_version_traceable"] is True and c["conflict_detection"] is True
        assert totals == {199680}


def test_v04b_results_are_honest_negative_transfer():
    r = _load(B_REPORT); s = r["summary_by_config"]
    for cfg in ("149k", "694k"):
        g0 = s[cfg]["arms"]["G0_current_only"]; g1 = s[cfg]["arms"]["G1_four_type"]
        assert g0["heldout_total_mean"] == 0.0                 # 简单当前事实训练完全不能迁移到独立四类问法
        assert g1["heldout_total_mean"] <= 0.1                 # 四类监督的保留测试仍很低
        assert g1["fit_current_mean"] >= 0.79 and g1["fit_stale_negation_mean"] == 1.0
        assert g1["fit_condition_change_mean"] >= 0.70 and g1["fit_version_compare_mean"] >= 0.80
        assert g0["fit_current_mean"] == 1.0 and g0["fit_stale_negation_mean"] == 0.0
        assert g1["heldout_current_mean"] == 0.0
        # 三类永久负基线不因新监督而改善：混淆/组合均为 0
        for v in (g0, g1):
            assert v["negative_confusion_mean"] == 0.0 and v["negative_combination_mean"] == 0.0
            assert v["negative_paraphrase_mean"] <= 0.11
    # 规模差异：694k G1 的训练问法拟合与新事实吸收都出现退化（不是“监督越多越好”）
    assert s["694k"]["arms"]["G1_four_type"]["standard_new_facts_mean"] == round(2 / 3, 4)
    assert s["694k"]["arms"]["G1_four_type"]["memory_new_adoption_rate"] == round(2 / 3, 4)
    assert s["149k"]["arms"]["G1_four_type"]["standard_new_facts_mean"] == 1.0
    assert s["694k"]["arms"]["G0_current_only"]["standard_new_facts_mean"] == 1.0
    assert s["694k"]["arms"]["G1_four_type"]["heldout_condition_change_mean"] == round(1 / 6, 4)
    assert s["149k"]["arms"]["G1_four_type"]["heldout_version_compare_mean"] == round(4 / 21, 4)

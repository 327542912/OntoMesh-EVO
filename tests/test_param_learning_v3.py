"""Tiny GPT 参数持续学习与抗遗忘实验 v0.3：预注册探针、严格评分与报告完整性。"""
import json
from pathlib import Path
import pytest

from training.param_learning_v3 import (
    PROBES_FILE, ARMS, OLD_REPLAY, NEW_POOL, NOISE, CORRECTION,
    score_probe, classify_failure, regrade_report,
)

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "data/param_learning_v0.3/report.json"


def _probes():
    return json.loads(PROBES_FILE.read_text(encoding="utf-8"))


def _by_id():
    return {p["id"]: p for p in _probes()["probes"]}


def test_v03_prereg_probe_set_is_frozen_and_disjoint_from_training():
    d = _probes()
    assert d["status"] == "PREREGISTERED_NOT_RUN"
    ps = d["probes"]
    assert len(ps) == 32 and len({p["id"] for p in ps}) == 32
    kinds = {k: sum(1 for p in ps if p["kind"] == k) for k in ("paraphrase", "confusion", "combination")}
    assert kinds == {"paraphrase": 16, "confusion": 8, "combination": 8}
    train_q = {q for _, q, _, _ in OLD_REPLAY + NEW_POOL + NOISE + [CORRECTION]}
    assert not ({p["prompt"] for p in ps} & train_q)
    assert {f for f, *_ in OLD_REPLAY} == {"F2", "F3", "F4", "F5", "F6"}  # 已过时 F1 v1 不入回放池


@pytest.mark.parametrize("pid,raw,expected_pass", [
    ("v3p_026", "8个工作日", True),
    ("v3p_026", "80天", False),          # 旧宽松关键词会把 80天 当成 8 命中
    ("v3p_026", "8点", False),           # 单字数字须精确，单位错不通过
    ("v3p_028", "5天", True),
    ("v3p_028", "125天", False),         # 左侧数字边界防 5天 命中
    ("v3p_028", "5\u3000天", True),
    ("v3p_024", "不能", False),          # 旧 rubric 裸“不”误判“不能”
    ("v3p_024", "不覆盖", True),
    ("v3p_029", "是", True),
    ("v3p_029", "不是", False),
    ("v3p_031", "超过", True),
    ("v3p_031", "未超过", False),        # “未超过”不得命中“超过”
    ("v3p_030", "未超过", True),
    ("v3p_002", "10\u8d1d", False),      # 乱码不得通过
])
def test_v03_scoring_rejects_old_false_positives(pid, raw, expected_pass):
    assert score_probe(_by_id()[pid], raw) is expected_pass


def test_v03_failure_taxonomy_is_one_of_five_and_parroting_vs_wrong_fact():
    p = _by_id()
    cats = {"correct", "empty", "trained_answer_parroting_off_topic", "seen_answer_wrong_fact", "fabricated_or_other"}
    assert classify_failure(p["v3p_026"], "8个工作日") == "correct"
    assert classify_failure(p["v3p_026"], "") == "empty"
    assert classify_failure(p["v3p_026"], "8个工作日 ") == "correct"
    assert classify_failure(p["v3p_026"], "10天") == "seen_answer_wrong_fact"   # 其他事实的训练答案
    assert classify_failure(p["v3p_028"], "15天") == "trained_answer_parroting_off_topic"  # 自己事实的标准答案但答非所问
    assert classify_failure(p["v3p_026"], "80天") == "fabricated_or_other"
    assert cats >= {"correct", "empty", "seen_answer_wrong_fact", "trained_answer_parroting_off_topic", "fabricated_or_other"}


def test_v03_report_shape_and_no_single_total_score():
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    assert r["version"] == "v0.3" and r["status"] == "EXPLORATORY_MULTI_SEED" and len(r["runs"]) == 6
    assert len(ARMS) == 5 and [round(a["replay_ratio"], 2) for a in r["arms"]] == [0.0, 0.1, 0.25, 0.5, 0.25]
    assert [a["name"] for a in r["arms"]] == [a[0] for a in ARMS]
    assert {(x["config"], x["seed"]) for x in r["runs"]} == {(c, s) for c in ("149k", "694k") for s in (7, 13, 29)}
    assert "total_score" not in json.dumps(r["summary_by_config"])
    for run in r["runs"]:
        assert run["base_old_retention"]["passed"] == 6
        assert run["memory_f1"]["old_version_traceable"] is True and run["memory_f1"]["version"] == 2
        assert run["conflict_detection"]["passed"] is True
        assert set(run["arms"]) == {a["name"] for a in r["arms"]}
        for arm in run["arms"].values():
            assert (arm["paraphrase"]["total"], arm["confusion"]["total"], arm["combination"]["total"]) == (16, 8, 8)
            assert set(arm["consistency"]) >= {"old_version_traceable", "new_fact_adoption", "stale_fact_leakage",
                                               "rollback_restores_state", "conflict_detection", "cross_system_disagreement"}
            assert arm["consistency"]["stale_fact_leakage"] is False
            assert arm["consistency"]["rollback_restores_state"] is True
            assert arm["correction_eval"]["total"] == 1
            for kind in ("paraphrase", "confusion", "combination"):
                for row in arm[kind]["rows"]:
                    assert {"id", "prompt", "expected", "raw_output", "passed", "failure_type"} <= set(row)
                    assert row["failure_type"] in {"correct", "empty", "trained_answer_parroting_off_topic",
                                                   "seen_answer_wrong_fact", "fabricated_or_other"}


def test_v03_report_metric_planes_are_separate_and_negative_results_preserved():
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    s = r["summary_by_config"]
    for cfg in ("149k", "694k"):
        assert s[cfg]["n_seeds"] == 3 and s[cfg]["seeds"] == [7, 13, 29]
        arms = s[cfg]["arms"]
        # 回放 0%：连续学习阶段旧事实保持率 0
        assert arms["A_replay_0"]["replay_retention_mean"] == 0.0
        # 有回放：连续学习混合流阶段旧事实保持率大幅保持（但 694k 10% 非完美，不写成稳定规律）
        for name in ("C_replay_10", "B_replay_25", "B50_replay_50", "D_replay_25_correction"):
            assert arms[name]["replay_retention_mean"] >= 0.86
        # 回放没有阻止“后续纯噪声 60 步”的二次遗忘：全部 ≤ 1/3
        for name, v in arms.items():
            assert v["noise_robustness_mean"] <= 1 / 3 + 1e-9
        # 泛化：改写极低，条件混淆与组合全部为 0
        for name, v in arms.items():
            assert v["paraphrase_generalization_mean"] <= 0.11
            assert v["combination_generalization_mean"] == 0.0
        assert s[cfg]["arms"]["D_replay_25_correction"]["correction_probe_mean"] == 1.0
        assert s[cfg]["arms"]["B_replay_25"]["correction_probe_mean"] == 0.0
        assert arms["B50_replay_50"]["new_fact_adoption_rate"] <= 1.0
    # 694k 50% 回放出现 1 个 seed 新事实吸收 8/9（非满值），显示回放并非越高越好
    assert s["694k"]["arms"]["B50_replay_50"]["new_fact_adoption_rate"] == round(8 / 9, 4)
    assert s["694k"]["arms"]["C_replay_10"]["replay_retention_mean"] == round(13 / 15, 4)


def test_v03_regrade_is_idempotent_and_rejects_false_positive_correction():
    """已落盘报告按同一严格评测器重评应保持不变，防止宽/严两套口径混用。"""
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    before = json.dumps([{a: {k: v["passed"] for k, v in arm.items() if isinstance(v, dict) and "passed" in v}
                          for a, arm in run["arms"].items()} for run in r["runs"]], sort_keys=True)
    again = regrade_report(r, _probes()["probes"])
    after = json.dumps([{a: {k: v["passed"] for k, v in arm.items() if isinstance(v, dict) and "passed" in v}
                         for a, arm in run["arms"].items()} for run in again["runs"]], sort_keys=True)
    assert before == after

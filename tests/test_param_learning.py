"""Tiny GPT 参数学习机制实验 v0.1：版本化样本保护 + T0–T3 可复现。"""
import pytest

from training.param_learning_experiment import FACTS, make_samples, run_experiment


def test_training_samples_keep_versions_separate():
    s1 = make_samples("T1", {fid: (f["v1"], "v1") for fid, f in FACTS.items()})
    assert all(x["knowledge_version"] == "v1" for x in s1)
    s2 = make_samples("T2", {fid: ((f["v2"] if fid == "f1" else f["v1"]),
                                   ("v2" if fid == "f1" else "v1")) for fid, f in FACTS.items()})
    current_f1 = [x["answer"] for x in s2 if x["fact_id"] == "f1"
                  and x["usage"] in ("initial_learning", "current_fact")]
    assert current_f1 == ["10天"]  # 当前事实中不再混入 v1=7天
    assert any(x["usage"] == "correction_learning" and x["knowledge_version"] == "v2" for x in s2)


def test_param_learning_experiment_t0_to_t3(tmp_path):
    r = run_experiment(tmp_path)
    s = r["summary"]
    assert s["t0_param_exact_match"] == 0.0
    assert s["t1_param_exact_match"] == 1.0
    assert s["t2_f1_adoption"] is True and s["t2_stale_leakage"] is False
    assert s["t3_rollback_restored_t1"] is True and s["t3_memory_still_v2"] is True
    assert s["conflict_detection"] is True and s["old_version_traceable"] is True
    # 修订前与回滚后均触发跨系统分歧；外部记忆与参数分别报告
    t2 = r["stages"]["T2_revision_forgetting"]
    assert t2["consistency_before_t2"]["cross_system_disagreement"] is True
    assert t2["consistency_before_t2"]["stale_fact_leakage"] is True
    assert r["stages"]["T3_rollback"]["consistency"]["cross_system_disagreement"] is True
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "checkpoints/t1.pt").exists() and (tmp_path / "checkpoints/t2.pt").exists()

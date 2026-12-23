"""v0.6 监督 token 预算匹配 + 模板隔离实验：数据隔离、预算审计、负结果与 v0.5 稳定性诊断。"""
from __future__ import annotations
import json
from pathlib import Path

from training.budget_template_v6 import (
    OUT_ROOT, D_TRAIN_FILE, D_PROBES_FILE, A_TARGET_SUP,
    train_stage_token_budget, encode_padded_v6,
)
from training.param_learning_v5_common import OUT_ROOT as V5_ROOT, TRAIN_SEQ_LEN, BATCH
from training.representation_v5 import build_old_retention_items
from training.tokenizer import ByteTokenizer

REPORT = OUT_ROOT / "report.json"
STABILITY = V5_ROOT / "stability-v0.5-694k.json"


def test_v6_d_data_and_probe_template_isolation():
    train = json.loads(D_TRAIN_FILE.read_text(encoding="utf-8"))
    probes = json.loads(D_PROBES_FILE.read_text(encoding="utf-8"))
    assert len(train["facts"]) == 8 and len(train["noise"]) == 6
    assert [f["fact_id"] for f in train["facts"]] == ["F1", "F2", "F3", "F4", "F5", "F6", "N1", "N2"]
    for f in train["facts"]:
        assert f["train_prompt"] and f["q_target"] and f["s_target"]
        assert f["q_target"] != f["s_target"]
    # D 探针冻结：8 事实 × 3 个完全未见模板
    assert probes["status"] == "PREREGISTERED_NOT_RUN"
    assert len(probes["probes"]) == 24
    assert probes["counts"] == {"cloze": 8, "manual": 8, "note": 8}
    assert {p["fact_id"] for p in probes["probes"]} == {f["fact_id"] for f in train["facts"]}
    train_prompts = {f["train_prompt"] for f in train["facts"]}
    assert all(p["prompt"] not in train_prompts for p in probes["probes"])
    ind = probes["probe_independence"]
    assert ind["exact_prompt_overlap"] == 0
    assert ind["template_frame_max_char_trigram_jaccard"] == 0.0
    assert ind["full_prompt_max_char_trigram_jaccard"] < 0.20
    # 训练长度守卫 T=128
    tok = ByteTokenizer()
    for f in train["facts"]:
        for key in ("q_target", "s_target"):
            n = len(tok.encode(f["train_prompt"] + "\n答：")) + len(tok.encode(f[key])) + 1
            assert n <= TRAIN_SEQ_LEN
    # encode_padded_v6 只对答案算监督 token
    x, y = encode_padded_v6("问题", "答案", tok, 64)
    assert int((y[0] != -100).sum()) == len(tok.encode("答案")) + 1
    assert x.shape == y.shape == (1, 64)


def test_v6_stability_diagnostic_preserves_instability_and_matches_v5():
    r5 = json.loads((V5_ROOT / "report.json").read_text(encoding="utf-8"))
    diag = json.loads(STABILITY.read_text(encoding="utf-8"))
    assert diag["status"] == "DIAGNOSTIC_REPLAY_OF_FROZEN_V05"
    assert [r["seed"] for r in diag["runs"]] == [7, 13, 29]
    assert len(diag["runs"]) == 3
    has_non_monotonic_fit = False
    for run in diag["runs"]:
        seed = run["seed"]
        r5run = next(x for x in r5["runs"] if x["config"] == "694k" and x["seed"] == seed)
        assert set(run["arms"]) == {"Q_plain_qa", "S_structured_fact"}
        for arm_name, a in run["arms"].items():
            # 复现结果必须与 v0.5 报告逐 seed 最终 fit 一致
            assert a["checkpoints"]["800"]["fit_passed"] == r5run["arms"][arm_name]["train_fit"]["passed"]
            assert a["checkpoints"]["800"]["old_passed"] == r5run["arms"][arm_name]["old_retention_F2_F6"]["passed"]
            assert a["train"]["steps"] == 800
            assert a["train"]["supervised_answer_tokens"] == r5run["arms"][arm_name]["budget"]["supervised_answer_tokens_phase"]
            assert set(a["checkpoints"]) == {"0", "100", "200", "300", "400", "500", "600", "700", "800"}
            for c in a["checkpoints"].values():
                assert c["fit_total"] == 31 and c["old_total"] == 5
                for ev in c["garbled_events"]:
                    assert ev["char_positions"] and all(i >= 0 for i in ev["char_positions"])
            for h in a["hit_table"].values():
                assert h["first_hit_step"] is None or (100 <= h["first_hit_step"] <= 800 and h["first_hit_step"] % 100 == 0)
                assert h["last_hit_step"] is None or h["last_hit_step"] % 100 == 0
            fits = [a["checkpoints"][str(s)]["fit_passed"] for s in range(0, 801, 100)]
            if max(fits) > fits[-1]:
                has_non_monotonic_fit = True
            # 初始/最终 loss 与梯度范数有记录且有限
            t = a["train"]
            assert t["loss_initial_step"] == t["loss_initial_step"] and t["loss_final_step"] == t["loss_final_step"]
            assert t["grad_norm"]["max"] > 10.0
    # 必须保留“后期 fit 回落/非单调”的负证据（如 694k Q seed7 600步29/31→800步24/31）
    assert has_non_monotonic_fit is True
    q7 = next(r for r in diag["runs"] if r["seed"] == 7)["arms"]["Q_plain_qa"]
    assert q7["checkpoints"]["600"]["fit_passed"] == 29
    assert q7["checkpoints"]["800"]["fit_passed"] == 24
    s13 = next(r for r in diag["runs"] if r["seed"] == 13)["arms"]["S_structured_fact"]
    assert s13["checkpoints"]["600"]["fit_passed"] == 25
    assert s13["checkpoints"]["800"]["fit_passed"] == 24


def test_v6_report_a_budget_and_results():
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    assert r["version"] == "v0.6" and r["status"] == "EXPLORATORY_MULTI_SEED"
    A = r["modules"]["A_supervised_token_matched"]
    audit = A["budget_audit"]
    assert audit["target_supervised_answer_tokens"] == A_TARGET_SUP == 127000
    assert audit["matched_within_one_batch"] is True
    assert audit["max_rel_supervised_diff"] < 0.002
    assert len(audit["pairs"]) == 6
    for p in audit["pairs"]:
        assert p["abs_diff"] == abs(p["Q"] - p["S"]) <= 114
        # A 只匹配 supervised token；Q 步数/processed token 约为 S 的 4.2 倍，必须单列
        assert p["steps_Q"] > 3300 and p["steps_S"] < 850
        assert p["processed_Q"] > 4 * p["processed_S"]
    assert len(A["runs"]) == 6
    for run in A["runs"]:
        assert run["base_old_retention"]["passed"] == 6
        assert run["rollback"]["param_f1_is_7tian"] is True
        for name, a in run["arms"].items():
            assert a["train_fit"]["total"] == 31
            assert a["probes"]["total"] == 66
            assert a["old_retention_F2_F6"]["total"] == 5
            assert a["permanent_negative_v3"]["total"] == 32
            assert a["budget"]["supervised_answer_tokens_phase"] >= A_TARGET_SUP
            cons = a["memory_consistency"]["consistency"]
            assert cons["old_version_traceable"] is True
            assert cons["stale_fact_leakage"] is False
            assert cons["rollback_restores_state"] is True
            assert cons["conflict_detection"] is True
            for k in ("confusion", "combination"):
                assert a["permanent_negative_v3"]["by_kind"][k]["passed"] == 0
    # 保留 694k seed13 S 拟合崩坏/新事实未吸收的负结果
    s13 = next(x for x in A["runs"] if x["config"] == "694k" and x["seed"] == 13)["arms"]["S_structured_fact"]
    assert s13["train_fit"]["passed"] == 16
    assert s13["memory_consistency"]["consistency"]["new_fact_adoption"] is False
    summ = A["summary_by_config"]
    # 匹配 supervised token 后 S 没有一致迁移优势；694k S 全面低于 Q（step/暴露也更少）
    assert summ["149k"]["arms"]["Q_plain_qa"]["reading_paraphrase_mean"] == 0.0
    assert summ["149k"]["arms"]["S_structured_fact"]["reading_paraphrase_mean"] == 0.0
    assert summ["694k"]["arms"]["S_structured_fact"]["reading_paraphrase_mean"] == 0.0
    assert summ["694k"]["arms"]["S_structured_fact"]["fit_total_mean"] < summ["694k"]["arms"]["Q_plain_qa"]["fit_total_mean"]
    assert summ["694k"]["S_minus_Q"]["version"] == -0.2916
    assert summ["694k"]["arms"]["Q_plain_qa"]["version_mean"] == 0.4583
    assert summ["694k"]["arms"]["S_structured_fact"]["version_mean"] == 0.1667


def test_v6_report_d_template_isolation_and_negatives():
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    D = r["modules"]["D_template_isolation"]
    assert D["probe_independence"]["template_frame_max_char_trigram_jaccard"] == 0.0
    assert D["probe_independence"]["full_prompt_max_char_trigram_jaccard"] < 0.20
    assert len(D["runs"]) == 6
    d_hits_149k_q = 0
    old_prompts = {x["prompt"] for x in build_old_retention_items()}
    train = json.loads(D_TRAIN_FILE.read_text(encoding="utf-8"))
    assert old_prompts <= {f["train_prompt"] for f in train["facts"]}  # D “旧保持”实为 F2–F6 训练同题，不是抗遗忘
    for run in D["runs"]:
        assert run["rollback"]["param_f1_is_7tian"] is True
        assert run["rollback"]["param_f1_raw"] == "7天"
        for name, a in run["arms"].items():
            st = a["train"]
            assert st["steps"] == 600 and st["processed_tokens"] == 600 * BATCH * TRAIN_SEQ_LEN
            assert a["train_fit"]["total"] == 8
            assert a["d_probes"]["total"] == 24
            assert a["v5_probes"]["total"] == 66
            assert a["permanent_negative_v3"]["total"] == 32
            for t in ("cloze", "manual", "note"):
                assert a["d_by_template"][t]["total"] == 8
            for k in ("confusion", "combination"):
                assert a["permanent_negative_v3"]["by_kind"][k]["passed"] == 0
            cons = a["memory_consistency"]["consistency"]
            assert cons["rollback_restores_state"] is True
            assert cons["conflict_detection"] is True
            assert cons["stale_fact_leakage"] is False
            if run["config"] == "149k" and name == "Q_plain_qa":
                d_hits_149k_q += a["d_probes"]["passed"]
    assert d_hits_149k_q == 6
    # 694k S 拟合也不稳：seed7 4/8、seed13 6/8、seed29 8/8；Q 全 8/8
    s_fits = {run["seed"]: run["arms"]["S_structured_fact"]["train_fit"]["passed"]
              for run in D["runs"] if run["config"] == "694k"}
    assert s_fits == {7: 4, 13: 6, 29: 8}
    for run in D["runs"]:
        assert run["arms"]["Q_plain_qa"]["train_fit"]["passed"] == 8
    summ = D["summary_by_config"]
    assert summ["149k"]["arms"]["Q_plain_qa"]["d_total_mean"] == 0.0833
    assert summ["149k"]["arms"]["S_structured_fact"]["d_total_mean"] == 0.0
    assert summ["694k"]["arms"]["Q_plain_qa"]["d_total_mean"] == 0.0
    assert summ["694k"]["arms"]["S_structured_fact"]["d_total_mean"] == 0.0
    assert summ["149k"]["arms"]["S_structured_fact"]["structured_format_rate"] == 0.8889
    assert summ["694k"]["arms"]["S_structured_fact"]["structured_format_rate"] == 0.6944
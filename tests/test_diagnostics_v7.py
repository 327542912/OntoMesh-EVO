"""v0.7 三项诊断：L1–L3/tokenizer 对照、独立 validation 学习率对照与负结果保全。"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V7 = ROOT / "data/diagnostics_v0.7"
LAYERS = V7 / "fact-layers-report.json"
OPT = V7 / "optim-lr-report.json"
VAL = V7 / "stability-val-v0.7.json"


def test_v7_validation_freeze_isolation():
    v = json.loads(VAL.read_text(encoding="utf-8"))
    assert v["status"] == "USED_FOR_VALIDATION_SELECTION_ONLY"
    assert v["count_per_arm"] == 16
    assert set(v["items_by_arm"]) == {"Q_plain_qa", "S_structured_fact"}
    assert v["isolation"] == {"exact_overlap_with_train": 0, "exact_overlap_with_v5_test_probes": 0}
    prompts = [x["prompt"] for arm in v["items_by_arm"].values() for x in arm]
    assert len(prompts) == 32 and len(set(prompts)) == 16
    # 8 条事实 ×2 新模板，结构自洽
    assert all(any(f["attr"] in p for f in __import__("training.diagnostics_v7_common", fromlist=["FACTS"]).FACTS) for p in prompts)


def test_v7_fact_layers_and_tokenizer_report():
    r = json.loads(LAYERS.read_text(encoding="utf-8"))
    assert r["version"] == "v0.7_diag_layers_tokenizer"
    assert r["status"] == "DIAGNOSTIC_EXPLORATORY"
    assert len(r["runs"]) == 45
    main = [x for x in r["runs"] if not x["permuted"]]
    ctrl = [x for x in r["runs"] if x["permuted"]]
    assert len(main) == 36 and len(ctrl) == 9
    assert all(x["train_fit"]["total"] == 16 and x["heldout_test"]["total"] == 24 for x in r["runs"])
    # 保留全部系统×层×seed 的结果；不抹掉负结果
    s = r["summary"]
    assert s["byte_149k"]["L1"]["heldout_test_mean"] == 0.0972
    assert s["byte_149k"]["L1"]["heldout_test_passed"] == [3, 4, 0]
    # 置换控制 L1 高于原 149k L1：说明 heldout 不是稳定语义读取
    assert r["control_permuted"]["L1"]["heldout_test_mean"] > s["byte_149k"]["L1"]["heldout_test_mean"]
    assert r["control_permuted"]["L1"]["train_fit_mean"] == 1.0
    # 694k 在 300 步 L1 高乱码、0/24：保留优化失稳负证据
    assert s["byte_694k"]["L1"]["heldout_test_mean"] == 0.0
    assert s["byte_694k"]["L1"]["garble_rate_mean"] > 0.8
    assert s["byte_694k"]["L1"]["train_fit_passed"] == [16, 12, 16]
    # qwen tokenizer 仅部分模板更好，L3 近 0；embedding 占 99.78%
    assert s["qwen_small"]["L1"]["heldout_test_mean"] == 0.3194
    assert s["qwen_small"]["L2"]["heldout_test_mean"] == 0.2361
    assert s["qwen_small"]["L3"]["heldout_test_mean"] == 0.0278
    assert s["qwen_small"]["L1"]["params"]["total_parameters"] == 4864064
    assert s["qwen_small"]["L1"]["params"]["embedding_share"] == 0.9978
    # 参数量口径披露：reduced-pos，不冒充冻结 149k/694k
    pd = r["parameter_disclosure"]
    assert pd["v0.7_total_parameters"]["byte_149k"] == 91840
    assert pd["v0.7_total_parameters"]["byte_694k"] == 579712
    assert pd["frozen_baseline_total_parameters"] == {"byte_149k": 149184, "byte_694k": 694400}
    assert s["byte_small"]["L1"]["params"]["total_parameters"] == 18944
    # 后验退化指标与累计等价字节补充存在
    assert "summary_posthoc" in r and "heldout_degenerate_rate_posthoc_mean" in r["summary_posthoc"]["qwen_small"]["L3"]
    assert r["summary_posthoc"]["byte_149k"]["L1"]["processed_utf8_bytes_total_estimate"] == 27300.0
    # tokenizer 审计：Qwen 将词级中文合并、10天仍数字逐位
    ta = r["tokenizer_audit"]
    assert ta["qwen_vocab_size"] == 151669
    assert ta["term_tokenization"]["退货申请期限"]["qwen_pieces"] == ["退货", "申请", "期限"]
    assert ta["term_tokenization"]["10天"]["qwen_pieces"] == ["1", "0", "天"]
    assert ta["term_tokenization"]["退货申请期限是多少天？"]["qwen_n_tokens"] < ta["term_tokenization"]["退货申请期限是多少天？"]["byte_n_tokens"]


def test_v7_optim_lr_report_and_selection_guard():
    r = json.loads(OPT.read_text(encoding="utf-8"))
    assert r["version"] == "v0.7_diag_optim_lr"
    assert len(r["runs"]) == 18
    assert set(r["summary"]) == {"Q_plain_qa", "S_structured_fact"}
    # 全为冻结 694k 参数量，未扩参
    assert all(x["params"] == 694400 for x in r["runs"])
    assert r["parameter_disclosure"]["params_seen"] == [694400]
    # 独立 validation loss 选型，两臂都选 low_1e-3；test 不参与
    sel = r["design"]["selection_rule"]
    assert sel["Q_plain_qa"]["selected_lr_tag"] == "low_1e-3"
    assert sel["S_structured_fact"]["selected_lr_tag"] == "low_1e-3"
    assert r["validation_guard"]["selection_uses_test_probes"] is False
    # 复现 v0.5 694k 基线失稳：Q seed7 600步29/31→800步24/31
    runs = r["runs"]
    q7b = next(x for x in runs if x["arm"] == "Q_plain_qa" and x["lr_tag"] == "baseline_3e-3" and x["seed"] == 7)
    ck = q7b["train"]["checkpoints"]
    assert ck["600"]["train_fit_passed"] == 29 and ck["800"]["train_fit_passed"] == 24
    assert q7b["test_probes"]["total"] == 66
    # lr=1e-3 改善最终优化稳定性：Q 3 seeds fit 31/31, old 5/5, new adopt 全 True
    qlow = [x for x in runs if x["arm"] == "Q_plain_qa" and x["lr_tag"] == "low_1e-3"]
    assert [x["train"]["checkpoints"]["800"]["train_fit_passed"] for x in qlow] == [31, 31, 31]
    assert all(x["train"]["checkpoints"]["800"]["old_retention_passed"] == 5 for x in qlow)
    assert all(x["train"]["checkpoints"]["800"]["new_fact_adoption"] is True for x in qlow)
    # S 臂 1e-3 也达到 old 5/5、new adopt 全 True，但 train fit 非全满（保留 29/31 负结果）
    slow = [x for x in runs if x["arm"] == "S_structured_fact" and x["lr_tag"] == "low_1e-3"]
    assert [x["train"]["checkpoints"]["800"]["train_fit_passed"] for x in slow] == [29, 31, 31]
    assert all(x["train"]["checkpoints"]["800"]["old_retention_passed"] == 5 for x in slow)
    assert all(x["train"]["checkpoints"]["800"]["new_fact_adoption"] is True for x in slow)
    # 早期旧知识仍被回放覆盖：S 1e-3 / 3e-4 在 200 步 old 保持 <=2/5，之后才恢复
    for x in slow:
        assert x["train"]["checkpoints"]["200"]["old_retention_passed"] <= 2
    # 稳定性提升但 test 迁移仍低：低乱码不等于 test 探针能力；3e-4 Q test 均值略高但不能按 test 选 LR
    qsumm = r["summary"]["Q_plain_qa"]
    assert qsumm["low_1e-3"]["final_train_fit_mean"] == 1.0
    assert qsumm["low_1e-3"]["test_probe_accuracy_mean"] < 0.15
    assert qsumm["lower_3e-4"]["test_probe_accuracy_mean"] > qsumm["low_1e-3"]["test_probe_accuracy_mean"]
    assert qsumm["lower_3e-4"]["final_val_loss_mean"] > qsumm["low_1e-3"]["final_val_loss_mean"]
    assert qsumm["low_1e-3"]["test_probe_accuracy_mean"] < 0.15
    # 所有测试族均未出现稳定可迁移读取：Q 仅 1/48 reading 偶中，output_form 0/24；S reading 0/48
    assert qsumm["low_1e-3"]["test_reading_paraphrase_mean"] == 0.0208
    assert qsumm["low_1e-3"]["test_output_form_mean"] == 0.0
    assert r["summary"]["S_structured_fact"]["low_1e-3"]["test_reading_paraphrase_mean"] == 0.0
    assert r["summary"]["S_structured_fact"]["low_1e-3"]["test_output_form_mean"] == 0.0
    # 18 个 run 复现 base 回滚
    bases = r["bases"]
    assert all(bases[str(s)]["base_old_retention_passed"] == 6 for s in (7, 13, 29))
    assert all(bases[str(s)]["rollback_f1_is_7tian"] is True for s in (7, 13, 29))
    assert all(bases[str(s)]["rollback_f1_raw"] == "7天" for s in (7, 13, 29))
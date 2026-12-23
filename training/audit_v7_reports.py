"""v0.7 报告后审计补丁：不重训，仅从原始输出行与预算账本补充派生字段。

补充：
- 参数口径披露（byte_149k/694k 为 reduced-pos 变体 91,840 / 579,712，不是冻结基线 149,184 / 694,400）；
- processed_utf8_bytes 累计等价字节（由每 epoch 原始字节 × steps×batch / 样本数 推得）；
- 仅作后验诊断的 output_degeneration（重复字符/超长/空输出），弥补 Qwen tokenizer 下 U+FFFD 乱码率恒为 0 的盲区。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V7 = ROOT / "data/diagnostics_v0.7"
LAYERS = V7 / "fact-layers-report.json"
OPT = V7 / "optim-lr-report.json"


def is_degenerate(raw: str, expected: str) -> bool:
    if not raw:
        return True
    if len(raw) > max(24, 3 * len(expected)):
        return True
    # 任一字符连续重复 >= 8 次
    run = 1
    for i in range(1, len(raw)):
        run = run + 1 if raw[i] == raw[i - 1] else 1
        if run >= 8:
            return True
    return False


def augment_layers():
    r = json.loads(LAYERS.read_text(encoding="utf-8"))
    runs = r["runs"]
    for x in runs:
        b = x["budget"]
        n_train = b["train_samples"]
        draws = x["steps"] * x["batch"]
        per_draw = b["processed_bytes"] / n_train
        b["processed_utf8_bytes_per_sample_mean"] = round(per_draw, 4)
        b["processed_utf8_bytes_total_estimate"] = round(per_draw * draws, 2)
        degen = [is_degenerate(row["raw_output"], row["expected"]) for row in x["heldout_test"]["rows"]]
        x["heldout_test"]["degenerate_output_count"] = sum(degen)
        x["heldout_test"]["degenerate_output_rate_posthoc"] = round(sum(degen) / len(degen), 4)
    summary = {}
    for sysname in ["byte_149k", "byte_694k", "byte_small", "qwen_small"]:
        summary[sysname] = {}
        for lv in ["L1", "L2", "L3"]:
            rs = [x for x in runs if x["system"] == sysname and x["level"] == lv and not x["permuted"]]
            summary[sysname][lv] = {
                "heldout_degenerate_rate_posthoc_mean": round(sum(x["heldout_test"]["degenerate_output_rate_posthoc"] for x in rs) / len(rs), 4),
                "processed_utf8_bytes_total_estimate": rs[0]["budget"]["processed_utf8_bytes_total_estimate"],
                "processed_tokens": rs[0]["budget"]["processed_tokens"],
                "supervised_answer_tokens": [x["budget"]["supervised_answer_tokens"] for x in rs],
                "processed_utf8_bytes_note": "按 steps×batch×平均样本UTF-8字节估算的累计等价字节，不是分词器精确消费字节计数；与 processed_tokens 并列，不混为同一口径。",
            }
    r["summary_posthoc"] = summary
    ctrl = {}
    for lv in ["L1", "L2", "L3"]:
        xs = [x for x in runs if x["permuted"] and x["level"] == lv]
        ctrl[lv] = {
            "heldout_degenerate_rate_posthoc_mean": round(sum(x["heldout_test"]["degenerate_output_rate_posthoc"] for x in xs) / len(xs), 4),
            "processed_utf8_bytes_total_estimate": xs[0]["budget"]["processed_utf8_bytes_total_estimate"],
            "processed_tokens": xs[0]["budget"]["processed_tokens"],
        }
    r["control_permuted_posthoc"] = ctrl
    r["parameter_disclosure"] = {
        "frozen_baseline_total_parameters": {"byte_149k": 149184, "byte_694k": 694400},
        "v0.7_total_parameters": {"byte_149k": 91840, "byte_694k": 579712, "byte_small": 18944, "qwen_small": 4864064},
        "difference": {"byte_149k": 57344, "byte_694k": 114688},
        "reason": "v0.7 model_config 将 byte_149k/694k 的 max_seq_len 设为 128（v0.5 基线为 1024），减少的是未使用区间的可学习位置 embedding；有效序列 ≤128 的前向计算路径一致，但总参数量不是冻结基线 149,184/694,400，命名仅表示沿用其 d_model/n_layers/ffn 骨干。",
        "qwen_small_note": "qwen_small 与 byte_small 同为 d32/1层/ffn64 骨干，但 vocab 151,669 使 embedding（与 lm_head 绑定）占总参数 99.78%，4,864,064 参数，不可与 byte_small 18,944 当作等参数对照。",
    }
    LAYERS.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print("layers augmented; runs", len(runs))
    print("summary_posthoc", json.dumps(summary, ensure_ascii=False)[:1200])
    print("control_posthoc", ctrl)


def augment_optim():
    if not OPT.exists():
        print("optim report not ready")
        return
    r = json.loads(OPT.read_text(encoding="utf-8"))
    params = sorted({x["params"] for x in r["runs"]})
    r["parameter_disclosure"] = {
        "params_seen": params,
        "frozen_694k_baseline": 694400,
        "note": "optimization_lr_v7 直接复用 param_learning_v3 的 694k CONFIGS（max_seq_len=1024），参数量应为冻结基线 694,400；未扩大参数。"
    }
    r["validation_guard"] = {
        "selection_uses_test_probes": False,
        "selected_by": {arm: r["design"]["selection_rule"][arm]["selected_lr_tag"] for arm in r["summary"]},
        "note": "test 66 条只用于最终评估记录，不参与 LR 选择；validation 16 条为独立新模板。",
    }
    OPT.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print("optim augmented; params", params)


if __name__ == "__main__":
    augment_layers()
    augment_optim()
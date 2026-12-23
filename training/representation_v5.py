"""Tiny GPT 事实表示与参数更新机制实验 v0.5（CPU-only，149k/694k × 3 seeds × 2 arms）。

核心对照（相同自然输入、相同 processed-token 预算、相同旧事实基座）：
- Q_plain_qa：目标为普通答案；
- S_structured_fact：目标为结构化事实记录（字段/值/版/状态；判断；差值）。
使用独立冻结的 66 条探针（事实改写/输出形式/条件/信息顺序/版本/旧值否定/版本冲突）
+ 冻结 v0.3 的 32 条永久负基线；先训练问法拟合、后独立探针分开报告，不合成总分。
"""
from __future__ import annotations

import copy, json, time
from pathlib import Path
import torch

from training.param_learning_v5_common import (
    OUT_ROOT, TRAIN_SEQ_LEN, BATCH, LR, BASE_STEPS, ARM_STEPS, CURRENT_FACTS, OLD_RETENTION,
    encode_padded, train_stage, gen, eval_items_v5, split_eval, save_ckpt, memory_consistency_v5,
    load_json, load_v3_probes, score_probe_v5, norm,
)
from training.param_learning_v4_common import PROBES_FILE
from training.param_learning_v3 import OLD_INIT, CONFIGS, make_model, count_parameters
from training.tokenizer import ByteTokenizer, EOS_ID
from training.tiny_gpt import TinyGPT, TinyGPTConfig

DATA_DIR = OUT_ROOT
TRAIN_FILE = DATA_DIR / "train-samples-v0.5.json"
PROBES_FILE_V5 = DATA_DIR / "probes-v0.5.json"
ARMS = [
    {"name": "Q_plain_qa", "role": "plain_natural_qa_supervision", "target_key": "q_target"},
    {"name": "S_structured_fact", "role": "structured_fact_supervision", "target_key": "s_target"},
]
NON_VERBATIM_FAMILIES = [
    "reading_paraphrase", "output_form", "condition", "info_order",
    "version", "stale_negation", "conflict_current",
]


def fact_probe(pid, family, fid, prompt, expected, basis=""):
    return {"id": pid, "family": family, "fact_id": fid, "prompt": prompt,
            "expected": expected, "basis": basis, "rubric_keywords": None}


def build_fit_items(train_rows, arm):
    items = []
    for row in train_rows:
        target = row[arm["target_key"]]
        items.append({
            "id": row["id"], "family": row["type"], "fact_id": row["fact_id"],
            "prompt": row["prompt"], "expected": row["q_target"],
            "target_for_eval": target, "basis": "training prompt fit (not generalization)",
            "rubric_keywords": None,
        })
    return items


def build_old_retention_items():
    return [fact_probe(f"old_{fid}", "old_retention", fid, q, a, "F2-F6 未修订旧事实")
            for fid, q, a in OLD_RETENTION]


def build_v3_items():
    out = []
    for p in load_v3_probes():
        q = dict(p)
        q["family"] = p["kind"]  # paraphrase / confusion / combination
        out.append(q)
    return out


def arm_draw(arm, train_doc):
    rows = train_doc["samples"]
    noise = train_doc["noise"]
    old = train_doc["old_replay"]
    key = arm["target_key"]
    pool = rows + noise
    noise_start = len(rows)

    def draw(rng):
        if rng.random() < 0.25:
            row = old[rng.randrange(len(old))]
            return row["prompt"], row[key], "old_replay"
        idx = rng.randrange(len(pool))
        row = pool[idx]
        group = "noise" if idx >= noise_start else row["type"]
        return row["prompt"], row[key], group
    return draw


def run_seed(cfg: str, seed: int, out_dir: Path, train_doc: dict, probe_doc: dict, v3_items: list):
    tok = ByteTokenizer()
    torch.manual_seed(seed + 11)
    base = make_model(CONFIGS[cfg], seed)
    base_items = [fact_probe(f"base_{fid}", "base_old", fid, q, a, "v1 初始旧事实")
                  for fid, q, a, _ in OLD_INIT]
    base_train = train_stage(
        base,
        lambda rng: (lambda row: (row[1], row[2], "old_base"))(OLD_INIT[rng.randrange(len(OLD_INIT))]),
        BASE_STEPS[cfg], seed, tok, desc="old_v1_base_plain",
    )
    base_eval = eval_items_v5(base, tok, base_items)
    ckpt_dir = out_dir / "checkpoints"
    base_ckpt = ckpt_dir / f"{cfg}_seed{seed}_base.pt"
    save_ckpt(base, base_ckpt, {"stage": "old_v1_base", "seed": seed, "config": cfg,
                               "seq_len": TRAIN_SEQ_LEN, "version": "v0.5"})
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    rolled = TinyGPT(TinyGPTConfig(**ck["model_config"]))
    rolled.load_state_dict(ck["model_state"])
    rolled.eval()
    rollback_raw = gen(rolled, tok, "退货申请期限是多少天？")
    rollback_ok = score_probe_v5({"id": "rollback_f1", "expected": "7天", "rubric_keywords": None}, rollback_raw)

    old_items = build_old_retention_items()
    probes = probe_doc["probes"]
    run = {
        "config": cfg, "seed": seed, "params": count_parameters(base),
        "base_train": base_train, "base_old_retention": base_eval,
        "rollback": {"checkpoint": base_ckpt.name, "param_f1_raw": rollback_raw, "param_f1_is_7tian": rollback_ok},
        "arms": {},
    }
    for arm in ARMS:
        t0 = time.perf_counter()
        model = copy.deepcopy(base)
        stage = train_stage(model, arm_draw(arm, train_doc), ARM_STEPS, seed + 100, tok,
                            desc=f"{arm['name']}_supervision")
        fit_eval = eval_items_v5(model, tok, build_fit_items(train_doc["samples"], arm))
        fit_by_type = split_eval(fit_eval)
        probes_eval = eval_items_v5(model, tok, probes)
        probe_families = split_eval(probes_eval)
        old_eval = eval_items_v5(model, tok, old_items)
        neg_eval = eval_items_v5(model, tok, v3_items)
        neg_by_kind = split_eval(neg_eval)
        final_f1_raw = next(r["raw_output"] for r in fit_eval["rows"] if r["id"] == "tr_curr_01")
        mem = memory_consistency_v5(final_f1_raw, rollback_raw)
        budget = {
            "processed_tokens_phase": stage["processed_tokens"],
            "processed_tokens_with_base": stage["processed_tokens"] + base_train["processed_tokens"],
            "supervised_answer_tokens_phase": stage["supervised_answer_tokens"],
            "base_supervised_answer_tokens": base_train["supervised_answer_tokens"],
        }
        run["arms"][arm["name"]] = {
            "arm": arm, "train": stage, "budget": budget,
            "train_fit": fit_eval, "fit_by_type": fit_by_type,
            "probes": probes_eval, "probe_families": probe_families,
            "old_retention_F2_F6": old_eval,
            "permanent_negative_v3": {"passed": neg_eval["passed"], "total": neg_eval["total"],
                                      "accuracy": neg_eval["accuracy"], "by_kind": neg_by_kind,
                                      "failure_taxonomy": neg_eval["failure_taxonomy"]},
            "memory_consistency": mem,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        print(f"done {cfg} seed{seed} {arm['name']}: fit={fit_eval['passed']}/31 "
              f"read={probe_families['reading_paraphrase']['passed']}/16 "
              f"cond={probe_families['condition']['passed']}/10 "
              f"order={probe_families['info_order']['passed']}/8 "
              f"ver={probe_families['version']['passed']}/8 "
              f"stale={probe_families['stale_negation']['passed']}/8 "
              f"conf={probe_families['conflict_current']['passed']}/8 "
              f"negP={neg_by_kind.get('paraphrase',{}).get('passed',0)}/16 "
              f"{run['arms'][arm['name']]['elapsed_seconds']}s", flush=True)
    return run


def _mean(rs, arm_name, fn):
    return round(sum(fn(r["arms"][arm_name]) for r in rs) / len(rs), 4)


def summarize(runs):
    out = {}
    for cfg in ("149k", "694k"):
        rs = [r for r in runs if r["config"] == cfg]
        if not rs:
            continue
        arms = {}
        for arm in ARMS:
            name = arm["name"]
            def fam(f):
                return _mean(rs, name, lambda a: a["probe_families"].get(f, {}).get("accuracy", 0.0))
            summary = {
                "role": arm["role"],
                "fit_total_mean": _mean(rs, name, lambda a: a["train_fit"]["accuracy"]),
                "fit_current_mean": _mean(rs, name, lambda a: a["fit_by_type"]["current"]["accuracy"]),
                "fit_stale_negation_mean": _mean(rs, name, lambda a: a["fit_by_type"]["stale_negation"]["accuracy"]),
                "fit_condition_change_mean": _mean(rs, name, lambda a: a["fit_by_type"]["condition_change"]["accuracy"]),
                "fit_version_compare_mean": _mean(rs, name, lambda a: a["fit_by_type"]["version_compare"]["accuracy"]),
            }
            for f in NON_VERBATIM_FAMILIES:
                summary[f"{f}_mean"] = fam(f)
            summary.update({
                "old_retention_F2_F6_mean": _mean(rs, name, lambda a: a["old_retention_F2_F6"]["accuracy"]),
                "negative_paraphrase_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("paraphrase", {}).get("accuracy", 0.0)),
                "negative_confusion_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("confusion", {}).get("accuracy", 0.0)),
                "negative_combination_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("combination", {}).get("accuracy", 0.0)),
                "structured_format_rate": _mean(rs, name, lambda a: a["probes"]["structured_format_rate"] or 0.0),
                "fit_exact_target_rate": _mean(rs, name, lambda a: a["train_fit"]["exact_target_rate"] or 0.0),
                "memory_new_adoption_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["new_fact_adoption"])),
                "stale_leakage_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["stale_fact_leakage"])),
                "rollback_restores_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["rollback_restores_state"])),
                "conflict_detection_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["conflict_detection"])),
            })
            summary["hypothesis_verdict"] = verdict(summary)
            arms[name] = summary
        # arm 间差值 S-Q（逐族，正值=结构化监督更好）
        diff = {}
        for f in NON_VERBATIM_FAMILIES:
            diff[f] = round(arms["S_structured_fact"][f"{f}_mean"] - arms["Q_plain_qa"][f"{f}_mean"], 4)
        diff["fit_total"] = round(arms["S_structured_fact"]["fit_total_mean"] - arms["Q_plain_qa"]["fit_total_mean"], 4)
        out[cfg] = {"seeds": [r["seed"] for r in rs], "n_seeds": len(rs), "arms": arms, "S_minus_Q": diff}
    return out


def verdict(s: dict) -> str:
    """按冻结在 probes-v0.5.json 的规则判读；只作探索性标签，不替代分维度数字。"""
    fit = s["fit_total_mean"]
    vals = [s[f"{f}_mean"] for f in NON_VERBATIM_FAMILIES]
    reading = s["reading_paraphrase_mean"]
    if fit >= 0.80 and max(vals) >= 0.30 and reading < 0.50:
        return "H1_partial_representation_supported"
    if fit >= 0.80 and all(v <= 0.10 for v in vals):
        return "H2_surface_mapping_supported"
    return "MIXED_INCONCLUSIVE"


def budget_audit(runs):
    vals = []
    for r in runs:
        for a in r["arms"].values():
            vals.append(a["budget"]["processed_tokens_phase"])
    expected = ARM_STEPS * BATCH * TRAIN_SEQ_LEN
    return {"processed_tokens_per_arm_expected": expected,
            "all_equal": all(v == expected for v in vals), "observed": vals}


def run_experiment(out_dir: Path = OUT_ROOT, seeds=(7, 13, 29), configs=("149k", "694k")):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    train_doc = load_json(TRAIN_FILE)
    probe_doc = load_json(PROBES_FILE_V5)
    v3_items = build_v3_items()
    runs = []
    for cfg in configs:
        for seed in seeds:
            t0 = time.perf_counter()
            r = run_seed(cfg, seed, out_dir, train_doc, probe_doc, v3_items)
            r["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            runs.append(r)
            print(f"finished {cfg} seed{seed} in {r['elapsed_seconds']}s", flush=True)
    audit = budget_audit(runs)
    if not audit["all_equal"]:
        raise AssertionError(f"processed token budget mismatch: {audit}")
    summary = summarize(runs)
    report = {
        "version": "v0.5", "status": "EXPLORATORY_MULTI_SEED",
        "scope": "Tiny GPT 事实表示与参数更新机制实验：149k/694k × seeds 7/13/29 × Q_plain_qa / S_structured_fact；仅机制实验；CPU-only；不写真实库",
        "design": {
            "train_seq_len": TRAIN_SEQ_LEN, "batch": BATCH, "lr": LR,
            "base_steps": BASE_STEPS, "arm_steps": ARM_STEPS,
            "arm_processed_tokens_expected": ARM_STEPS * BATCH * TRAIN_SEQ_LEN,
            "base_processed_tokens": {k: v * BATCH * TRAIN_SEQ_LEN for k, v in BASE_STEPS.items()},
            "note": "每臂实验阶段 processed token = steps×batch×seq_len，含 padding，严格一致；supervised answer token 因 Q/S 目标形式不同而不同，单独记录。输入题面 Q/S 逐字相同。",
        },
        "arms": ARMS,
        "probe_file": PROBES_FILE_V5.name,
        "probe_status_in_file": probe_doc["status"],
        "probe_independence": probe_doc["probe_independence"],
        "decision_rules": probe_doc["decision_rules"],
        "budget_audit": audit,
        "budget_check_all_equal": audit["all_equal"],
        "runs": runs,
        "summary_by_config": summary,
        "notes": [
            "Q=普通问答监督，S=结构化事实监督；两者使用完全相同的自然问法输入，仅训练目标输出形式不同（Q 普通答案；S 字段/值/版/状态、判断、差值）。",
            "先训练问法拟合（31 题，训练集内，不能当泛化），再独立探针（66 题，冻结于 probes-v0.5.json，PREREGISTERED_NOT_RUN；作者自编内部机制测试，不是公开/专家基准）。",
            "输出形式族单独报告但不作为事实表示证据；必须同时看输入措辞、条件与信息顺序等语义保持变换。",
            "永久负基线保留 v0.3 冻结的 32 题（改写16/条件混淆8/组合8）；v5 评分器对结构化输出取字段值后按同一冻结 rubric 评分，不修改原探针。",
            "F1 v1=7天只用于旧知识回放/否定探针，不作为当前事实；Q/S 均含 25% 旧 F2–F6 回放 + 6 条噪声以隔离“多看了旧事实”的混淆。",
            "只有 3 seeds，每族题量小；结论仅限本合成规则/字节级微型模型，不外推到 Qwen 或真实部署。",
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_experiment()
    print(json.dumps(r["summary_by_config"], ensure_ascii=False, indent=2))
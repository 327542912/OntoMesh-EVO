"""v0.4-B 事实版本与条件监督实验（CPU-only，149k/694k × 3 seeds, G0/G1）。

G0_current_only：新知识混合流 = 8 条当前事实标准问答 + 6 条噪声，25% 旧事实回放。
G1_four_type：新知识混合流 = 四类监督样本（当前事实8/过时事实否定8/条件变化8/版本比较7）+ 6 条噪声，25% 旧事实回放。
两臂固定 480 步、batch=4、训练序列定长 104 → processed token 均为 199,680；同 seed 共享旧知识基座。
保留测试 31 题（四类）在独立 JSON 中冻结，书写上与训练问法不同（字符 trigram Jaccard 最大约 0.33，零逐字重合）；
v0.3 的改写/条件混淆/跨事实组合 32 题作为永久负基线保留并单独报告。
"""
from __future__ import annotations
import copy, json, os, re, time
from pathlib import Path
import torch

from training.param_learning_v4_common import (
    OUT_ROOT, TRAIN_SEQ_LEN, BATCH, LR, BASE_STEPS, ROOT, PROBES_FILE,
    train_stage, eval_items, split_eval, seen_answer_map, save_ckpt, memory_consistency, load_probes,
)
from training.param_learning_v3 import OLD_INIT, NEW_POOL, NOISE, OLD_REPLAY, CORRECTION, CONFIGS, make_model, count_parameters
from training.tokenizer import ByteTokenizer

OUT_DIR = OUT_ROOT / "version-condition"
TRAIN_FILE = OUT_DIR / "train-samples-v0.4.json"
HELDOUT_FILE = OUT_DIR / "heldout-probes-v0.4.json"
TRAIN_STEPS = 480
REPLAY_RATIO = 0.25
ARMS = [
    {"name": "G0_current_only", "description": "8 current-fact Q&A + 6 noise; 25% old replay; no version/condition supervision"},
    {"name": "G1_four_type", "description": "4-type supervision (current 8 + stale negation 8 + condition change 8 + version compare 7) + 6 noise; 25% old replay"},
]


def trigrams(s):
    return {s[i:i + 3] for i in range(max(1, len(s) - 2))}


def jaccard(a, b):
    A, B = trigrams(a), trigrams(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def probe_independence(train_samples, held_probes):
    tqs = [s["prompt"] for s in train_samples]
    sims = [max(jaccard(p["prompt"], tq) for tq in tqs) for p in held_probes]
    return {"metric": "char_trigram_jaccard_max_against_train_prompts",
            "max": round(max(sims), 4) if sims else None, "mean": round(sum(sims) / len(sims), 4) if sims else None,
            "exact_prompt_overlap": len(set(tqs) & {p["prompt"] for p in held_probes}),
            "n_train_prompts": len(tqs), "n_heldout": len(held_probes),
            "note": "作者自编内部探针，独立书写；低词面重合是防表面匹配的保守设置，不代表外部效度"}


def standard_items(facts):
    return [{"id": fid, "kind": "standard", "fact_id": fid, "prompt": q, "expected": a} for fid, q, a in facts]


def build_mix(arm_name: str, train_samples):
    current = [s for s in train_samples if s["type"] == "current"]
    stream = current if arm_name == "G0_current_only" else train_samples
    new_stream = [(s["prompt"], s["expected"], s["type"], s["fact_id"]) for s in stream] + \
                 [(q, a, "noise", "noise") for _, q, a, _ in NOISE]
    old_pool = [(q, a, "old_replay", fid) for fid, q, a, _ in OLD_REPLAY]
    def draw(rng):
        if rng.random() < REPLAY_RATIO:
            q, a, g, _ = old_pool[rng.randrange(len(old_pool))]
            return q, a, g
        q, a, g, _ = new_stream[rng.randrange(len(new_stream))]
        return q, a, g
    return draw, new_stream, old_pool


def seen_map_for(arm_name, train_samples):
    rows = [(fid, q, a) for fid, q, a, _ in OLD_INIT + NEW_POOL + NOISE + [CORRECTION]]
    current = [s for s in train_samples if s["type"] == "current"]
    use = current if arm_name == "G0_current_only" else train_samples
    rows += [(s["fact_id"], s["prompt"], s["expected"]) for s in use]
    return seen_answer_map(rows)


def run_seed(cfg: str, seed: int, base_ckpt_dir: Path, train_samples, held_probes, probes_v3):
    tok = ByteTokenizer()
    base = make_model(CONFIGS[cfg], seed)
    old_items = standard_items([(fid, q, a) for fid, q, a, _ in OLD_INIT])
    base_stage = train_stage(base, lambda rng: (*rng.choice([(q, a) for _, q, a, _ in OLD_INIT]), "old_base"),
                             BASE_STEPS[cfg], seed, tok, desc="old_v1_base")
    base_eval = eval_items(base, tok, old_items, seen_map_for("G0_current_only", train_samples))
    base_ckpt = base_ckpt_dir / f"{cfg}_seed{seed}_base.pt"
    save_ckpt(base, base_ckpt, {"stage": "old_v1_base", "seed": seed, "config": cfg, "seq_len": TRAIN_SEQ_LEN})
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    from training.tiny_gpt import TinyGPT, TinyGPTConfig
    rolled = TinyGPT(TinyGPTConfig(**ck["model_config"])); rolled.load_state_dict(ck["model_state"]); rolled.eval()
    rb_f1 = eval_items(rolled, tok, standard_items([("F1", "退货申请期限是多少天？", "10天")]),
                       seen_map_for("G0_current_only", train_samples))
    rollback_raw = rb_f1["rows"][0]["raw_output"]
    fit_items = [{"id": s["id"], "kind": s["type"], "fact_id": s["fact_id"], "prompt": s["prompt"], "expected": s["expected"]} for s in train_samples]
    new_items = standard_items([(fid, q, a) for fid, q, a, _ in NEW_POOL])
    old_now_items = standard_items([(fid, q, a) for fid, q, a, _ in OLD_REPLAY])
    run = {"config": cfg, "seed": seed, "params": count_parameters(base), "base_train": base_stage,
           "base_old_retention": base_eval, "rollback": {"checkpoint": base_ckpt.name, "param_f1": rb_f1},
           "arms": {}}
    for arm in ARMS:
        name = arm["name"]; t0 = time.perf_counter()
        model = copy.deepcopy(base); draw, new_stream, old_pool = build_mix(name, train_samples)
        stage = train_stage(model, draw, TRAIN_STEPS, seed + 300, tok, desc="mixed_new_phase")
        seen = seen_map_for(name, train_samples)
        fit_eval = eval_items(model, tok, fit_items, seen); fit_by = split_eval(fit_eval)
        held_eval = eval_items(model, tok, held_probes, seen); held_by = split_eval(held_eval)
        neg_eval = eval_items(model, tok, probes_v3, seen); neg_by = split_eval(neg_eval)
        std_new = eval_items(model, tok, new_items, seen)
        std_old = eval_items(model, tok, old_now_items, seen)
        f1_raw = std_new["rows"][0]["raw_output"]
        mem = memory_consistency(f1_raw, rollback_raw)
        budget = {"processed_tokens": stage["processed_tokens"], "supervised_answer_tokens": stage["supervised_answer_tokens"],
                  "expected_processed_tokens": TRAIN_STEPS * BATCH * TRAIN_SEQ_LEN}
        run["arms"][name] = {
            "arm": arm, "train": stage, "budget": budget,
            "mix_stream_counts": {"n_supervision_stream": len(new_stream) - len(NOISE), "n_noise": len(NOISE), "n_old_replay_pool": len(old_pool)},
            "supervision_prompt_fit": {"passed": fit_eval["passed"], "total": fit_eval["total"], "by_type": fit_by},
            "heldout": {"passed": held_eval["passed"], "total": held_eval["total"], "accuracy": held_eval["accuracy"], "by_type": held_by},
            "negative_baselines": {"passed": neg_eval["passed"], "total": neg_eval["total"], "by_kind": neg_by},
            "standard_current_new_facts": std_new, "standard_old_retention_F2_F6": std_old,
            "memory_consistency": mem, "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        print(f"done {cfg} seed{seed} {name}: heldout={held_eval['passed']}/31 fit={fit_eval['passed']}/31 "
              f"new={std_new['passed']}/3 old={std_old['passed']}/5 fitByType=" +
              ",".join(f"{k}:{v['passed']}/{v['total']}" for k, v in fit_by.items()) + " heldByType=" +
              ",".join(f"{k}:{v['passed']}/{v['total']}" for k, v in held_by.items()) + f" {run['arms'][name]['elapsed_seconds']}s", flush=True)
    return run


def summarize(runs):
    out = {}
    types_h = ("current", "stale_negation", "condition_change", "version_compare")
    types_fit = ("current", "stale_negation", "condition_change", "version_compare")
    negs = ("paraphrase", "confusion", "combination")
    for cfg in ("149k", "694k"):
        rs = [r for r in runs if r["config"] == cfg]
        if not rs: continue
        arms = {}
        for arm in ARMS:
            name = arm["name"]
            def mean(fn): return round(sum(fn(r["arms"][name]) for r in rs) / len(rs), 4)
            arms[name] = {"description": arm["description"],
                "heldout_total_mean": mean(lambda a: a["heldout"]["accuracy"]),
                **{f"heldout_{t}_mean": mean(lambda a, t=t: a["heldout"]["by_type"][t]["accuracy"]) for t in types_h},
                **{f"fit_{t}_mean": mean(lambda a, t=t: a["supervision_prompt_fit"]["by_type"][t]["accuracy"]) for t in types_fit},
                **{f"negative_{k}_mean": mean(lambda a, k=k: a["negative_baselines"]["by_kind"].get(k, {}).get("accuracy", 0.0)) for k in negs},
                "standard_new_facts_mean": mean(lambda a: a["standard_current_new_facts"]["accuracy"]),
                "standard_old_retention_mean": mean(lambda a: a["standard_old_retention_F2_F6"]["accuracy"]),
                "memory_new_adoption_rate": mean(lambda a: float(a["memory_consistency"]["consistency"]["new_fact_adoption"])),
                "stale_leakage_rate": mean(lambda a: float(a["memory_consistency"]["consistency"]["stale_fact_leakage"])),
                "rollback_restores_rate": mean(lambda a: float(a["memory_consistency"]["consistency"]["rollback_restores_state"])),
                "conflict_detection_rate": mean(lambda a: float(a["memory_consistency"]["consistency"]["conflict_detection"])),
            }
        out[cfg] = {"seeds": [r["seed"] for r in rs], "n_seeds": len(rs), "arms": arms}
    return out


def run_experiment(out_dir: Path = OUT_DIR, seeds=(7, 13, 29), configs=("149k", "694k")):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    train_doc = json.loads(TRAIN_FILE.read_text(encoding="utf-8"))
    held_doc = json.loads(HELDOUT_FILE.read_text(encoding="utf-8"))
    train_samples = train_doc["samples"]; held_probes = held_doc["probes"]
    probes_v3 = load_probes(PROBES_FILE)
    assert len(train_samples) == 31 and len(held_probes) == 31
    assert not ({s["prompt"] for s in train_samples} & {p["prompt"] for p in held_probes})
    indep = probe_independence(train_samples, held_probes)
    runs = []
    for cfg in configs:
        for seed in seeds:
            t0 = time.perf_counter(); r = run_seed(cfg, seed, out_dir / "checkpoints", train_samples, held_probes, probes_v3)
            r["elapsed_seconds"] = round(time.perf_counter() - t0, 2); runs.append(r)
            print(f"finished {cfg} seed{seed} in {r['elapsed_seconds']}s", flush=True)
    budget_ok = all(
        len({a["budget"]["processed_tokens"] for a in r["arms"].values()}) == 1 and
        all(a["budget"]["processed_tokens"] == TRAIN_STEPS * BATCH * TRAIN_SEQ_LEN for a in r["arms"].values())
        for r in runs)
    if not budget_ok:
        raise AssertionError("processed token budget mismatch")
    report = {
        "version": "v0.4-B", "status": "EXPLORATORY_MULTI_SEED",
        "scope": "事实版本与条件监督实验：149k/694k × 3 seeds × G0/G1；四类独立训练与保留测试；永久保留三类负基线；CPU-only；不写真实库",
        "design": {"train_seq_len": TRAIN_SEQ_LEN, "batch": BATCH, "lr": LR, "base_steps": BASE_STEPS,
                   "train_steps": TRAIN_STEPS, "replay_ratio_old_F2_F6": REPLAY_RATIO,
                   "processed_tokens_per_arm_expected": TRAIN_STEPS * BATCH * TRAIN_SEQ_LEN,
                   "note": "processed token 含 padding，全臂严格一致；supervised answer token 随抽取样本记录。",
                   "g0_new_stream": "8 current-fact Q&A + 6 noise; 25% old replay",
                   "g1_new_stream": "四类监督 31 条（current8/stale_negation8/condition_change8/version_compare7）+6 noise; 25% old replay"},
        "train_file": TRAIN_FILE.relative_to(ROOT).as_posix(), "train_counts": train_doc["type_counts"],
        "heldout_file": HELDOUT_FILE.relative_to(ROOT).as_posix(), "heldout_status_in_file": held_doc["status"],
        "heldout_counts": held_doc["counts"], "probe_independence": indep,
        "arms": ARMS, "budget_check_all_equal": budget_ok, "runs": runs, "summary_by_config": summarize(runs),
        "notes": [
            "四类监督训练样本与保留测试问法分别书写、互不重合；保留测试未进入训练集，评测前状态 PREREGISTERED_NOT_RUN。",
            "F2–F6 的旧版数值与条件/版本比较数值是为实验构造的对照规则，不是真实公司政策史；结果仅机制探索。",
            "G0 也看到全部 8 条当前事实标准问答，避免把 G1 的收益混入“多看了旧事实”这一混杂因素；两臂仅差是否加入过时否定/条件变化/版本比较三类监督。",
            "永久负基线 = v0.3 冻结 32 题（改写16/条件混淆8/组合8），不因实验成绩变化而删除或改写。",
            "严格单线程、固定步数与定长 padding；旧知识基座 loss/保持率先验收。",
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_experiment()
    print(json.dumps(r["summary_by_config"], ensure_ascii=False, indent=2))

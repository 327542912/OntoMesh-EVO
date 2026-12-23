"""v0.6：A 监督 token 预算匹配 + D 训练/测试模板彻底隔离（CPU-only）。

v0.5 已答“相同 processed token / 相同步数下结构化监督是否有优势”（无一致优势），
但 S 的 supervised answer token 约为 Q 的 4 倍。v0.6 按用户评审先只做 A、D：
- A：Q/S 在相同 supervised answer token 目标（120,000，±单批 overshoot）下重新训练；
     stopped at different steps/processed tokens, fact exposure separately recorded；
- D：只用 8 条事实的单条 canonical 训练模板训练，在 24 条 3 种完全未见模板上测试；
     永久保留 v0.3 32 题与 v0.5 66 题探针。
不扩大模型、不下载 Qwen、不启 GPU、不写真实库。
"""
from __future__ import annotations

import copy, json, random, time
from collections import Counter
from pathlib import Path
import torch

from training.param_learning_v5_common import (
    TRAIN_SEQ_LEN, BATCH, LR, BASE_STEPS, OUT_ROOT as OUT_ROOT_V5,
    train_stage, gen, eval_items_v5, split_eval, memory_consistency_v5,
    load_json, score_probe_v5, norm,
)
from training.representation_v5 import (
    TRAIN_FILE, PROBES_FILE_V5, ARMS, build_fit_items, build_old_retention_items,
    build_v3_items, arm_draw,
)
from training.param_learning_v3 import OLD_INIT, CONFIGS, OLD_REPLAY, make_model, count_parameters
from training.tokenizer import ByteTokenizer, EOS_ID
from training.tiny_gpt import TinyGPT, TinyGPTConfig

OUT_ROOT = Path(__file__).resolve().parent.parent / "data/param_learning_v0.6"
D_TRAIN_FILE = OUT_ROOT / "d-train-v0.6.json"
D_PROBES_FILE = OUT_ROOT / "d-probes-v0.6.json"
A_TARGET_SUP = 127_000
D_STEPS = 600
A_MAX_STEPS = 6000


def train_stage_token_budget(model, draw_fn, target_supervised_tokens: int, seed: int, tok: ByteTokenizer,
                             max_steps: int = A_MAX_STEPS, lr: float = LR, seq_len: int = TRAIN_SEQ_LEN,
                             desc: str = ""):
    """与 v5 train_stage 同构造，但按 supervised answer token 总量停止，而非固定步数。"""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    cache = {}
    counts = Counter()
    losses = []
    grad_norms = []
    proc = 0
    sup = 0
    steps = 0
    model.train()
    while sup < target_supervised_tokens and steps < max_steps:
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(BATCH):
            q, a, group = draw_fn(rng)
            counts[group] += 1
            key = (q, a)
            if key not in cache:
                cache[key] = encode_padded_v6(q, a, tok, seq_len)
            x, y = cache[key]
            _, loss = model(x[:, :-1], y[:, 1:])
            (loss / BATCH).backward()
            step_loss += float(loss.detach()) / BATCH
            sup += int((y[0] != -100).sum().item())
            proc += seq_len
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        steps += 1
        losses.append(step_loss)
        grad_norms.append(gn)
    model.eval()
    total = sum(counts.values())
    return {
        "stage": desc, "steps": steps, "batch": BATCH, "seq_len": seq_len,
        "processed_tokens": proc, "supervised_answer_tokens": sup,
        "target_supervised_answer_tokens": target_supervised_tokens,
        "supervised_overshoot": sup - target_supervised_tokens,
        "max_steps_reached": steps >= max_steps and sup < target_supervised_tokens,
        "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
        "loss_last20_mean": round(sum(losses[-20:]) / len(losses[-20:]), 4),
        "draw_counts": dict(counts),
        "draw_share_pct": {k: round(v / total * 100, 2) for k, v in counts.items()},
    }


def encode_padded_v6(prompt, answer, tok, seq_len):
    p = tok.encode(prompt + "\n答：")
    a = tok.encode(answer) + [EOS_ID]
    ids = p + a
    labels = ([-100] * len(p)) + a
    assert len(ids) <= seq_len, (len(ids), prompt, answer)
    pad = seq_len - len(ids)
    return torch.tensor([ids + [0] * pad]), torch.tensor([labels + [-100] * pad])


# ---------------- A: supervised-token matched Q/S ----------------

def run_a_seed(cfg: str, seed: int, train_doc: dict, probe_doc: dict, v3_items: list):
    tok = ByteTokenizer()
    torch.manual_seed(seed + 11)
    base = make_model(CONFIGS[cfg], seed)
    base_items = [{"id": f"base_{fid}", "family": "base_old", "fact_id": fid, "prompt": q, "expected": a, "rubric_keywords": None}
                  for fid, q, a, _ in OLD_INIT]
    base_train = train_stage(
        base, lambda rng: (lambda row: (row[1], row[2], "old_base"))(OLD_INIT[rng.randrange(len(OLD_INIT))]),
        BASE_STEPS[cfg], seed, tok, desc="old_v1_base_plain",
    )
    base_eval = eval_items_v5(base, tok, base_items)
    rollback_raw = gen(base, tok, "退货申请期限是多少天？")
    old_items = build_old_retention_items()
    probes = probe_doc["probes"]
    run = {"config": cfg, "seed": seed, "params": count_parameters(base),
           "base_train": base_train, "base_old_retention": base_eval,
           "rollback": {"source": "in_memory_base_after_plain_old_training", "param_f1_raw": rollback_raw,
                        "param_f1_is_7tian": score_probe_v5({"id": "rb", "expected": "7天", "rubric_keywords": None}, rollback_raw)},
           "arms": {}}
    for arm in ARMS:
        t0 = time.perf_counter()
        model = copy.deepcopy(base)
        stage = train_stage_token_budget(model, arm_draw(arm, train_doc), A_TARGET_SUP, seed + 100, tok,
                                         desc=f"A_{arm['name']}_supervised_token_budget")
        fit_eval = eval_items_v5(model, tok, build_fit_items(train_doc["samples"], arm))
        fit_by_type = split_eval(fit_eval)
        probes_eval = eval_items_v5(model, tok, probes)
        probe_families = split_eval(probes_eval)
        old_eval = eval_items_v5(model, tok, old_items)
        neg_eval = eval_items_v5(model, tok, v3_items)
        neg_by_kind = split_eval(neg_eval)
        final_f1_raw = next(r["raw_output"] for r in fit_eval["rows"] if r["id"] == "tr_curr_01")
        mem = memory_consistency_v5(final_f1_raw, rollback_raw)
        run["arms"][arm["name"]] = {
            "arm": arm, "train": stage,
            "budget": {
                "target_supervised_answer_tokens": A_TARGET_SUP,
                "supervised_answer_tokens_phase": stage["supervised_answer_tokens"],
                "supervised_overshoot": stage["supervised_overshoot"],
                "steps": stage["steps"], "processed_tokens_phase": stage["processed_tokens"],
                "processed_tokens_with_base": stage["processed_tokens"] + base_train["processed_tokens"],
                "base_processed_tokens": base_train["processed_tokens"],
            },
            "train_fit": fit_eval, "fit_by_type": fit_by_type,
            "probes": probes_eval, "probe_families": probe_families,
            "old_retention_F2_F6": old_eval,
            "permanent_negative_v3": {"passed": neg_eval["passed"], "total": neg_eval["total"], "accuracy": neg_eval["accuracy"],
                                      "by_kind": neg_by_kind, "failure_taxonomy": neg_eval["failure_taxonomy"]},
            "memory_consistency": mem,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        print(f"A done {cfg} seed{seed} {arm['name']}: steps={stage['steps']} sup={stage['supervised_answer_tokens']} "
              f"fit={fit_eval['passed']}/31 read={probe_families['reading_paraphrase']['passed']}/16 "
              f"cond={probe_families['condition']['passed']}/10 ver={probe_families['version']['passed']}/8 "
              f"{run['arms'][arm['name']]['elapsed_seconds']}s", flush=True)
    return run


def _mean(rs, arm_name, fn):
    return round(sum(fn(r["arms"][arm_name]) for r in rs) / len(rs), 4)


def summarize_a(runs):
    out = {}
    fams = ["reading_paraphrase", "output_form", "condition", "info_order", "version", "stale_negation", "conflict_current"]
    for cfg in ("149k", "694k"):
        rs = [r for r in runs if r["config"] == cfg]
        if not rs:
            continue
        arms = {}
        for arm in ARMS:
            name = arm["name"]
            s = {"role": arm["role"]}
            s["fit_total_mean"] = _mean(rs, name, lambda a: a["train_fit"]["accuracy"])
            s["steps_mean"] = round(sum(r["arms"][name]["budget"]["steps"] for r in rs) / len(rs), 1)
            s["processed_tokens_phase_mean"] = round(sum(r["arms"][name]["budget"]["processed_tokens_phase"] for r in rs) / len(rs), 1)
            s["supervised_answer_tokens_mean"] = round(sum(r["arms"][name]["budget"]["supervised_answer_tokens_phase"] for r in rs) / len(rs), 1)
            for f in fams:
                s[f"{f}_mean"] = _mean(rs, name, lambda a: a["probe_families"].get(f, {}).get("accuracy", 0.0))
            s.update({
                "old_retention_F2_F6_mean": _mean(rs, name, lambda a: a["old_retention_F2_F6"]["accuracy"]),
                "negative_paraphrase_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("paraphrase", {}).get("accuracy", 0.0)),
                "negative_confusion_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("confusion", {}).get("accuracy", 0.0)),
                "negative_combination_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("combination", {}).get("accuracy", 0.0)),
                "memory_new_adoption_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["new_fact_adoption"])),
                "stale_leakage_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["stale_fact_leakage"])),
                "rollback_restores_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["rollback_restores_state"])),
                "conflict_detection_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["conflict_detection"])),
            })
            arms[name] = s
        diff = {f: round(arms["S_structured_fact"][f"{f}_mean"] - arms["Q_plain_qa"][f"{f}_mean"], 4) for f in fams}
        diff["fit_total"] = round(arms["S_structured_fact"]["fit_total_mean"] - arms["Q_plain_qa"]["fit_total_mean"], 4)
        out[cfg] = {"seeds": [r["seed"] for r in rs], "n_seeds": len(rs), "arms": arms, "S_minus_Q": diff}
    return out


def budget_audit_a(runs):
    diffs = []
    max_abs = 0
    max_rel = 0.0
    for cfg in ("149k", "694k"):
        for seed in (7, 13, 29):
            rs = [r for r in runs if r["config"] == cfg and r["seed"] == seed]
            if not rs:
                continue
            q = rs[0]["arms"]["Q_plain_qa"]["budget"]["supervised_answer_tokens_phase"]
            s = rs[0]["arms"]["S_structured_fact"]["budget"]["supervised_answer_tokens_phase"]
            d = abs(q - s)
            diffs.append({"config": cfg, "seed": seed, "Q": q, "S": s, "abs_diff": d,
                          "steps_Q": rs[0]["arms"]["Q_plain_qa"]["budget"]["steps"],
                          "steps_S": rs[0]["arms"]["S_structured_fact"]["budget"]["steps"],
                          "processed_Q": rs[0]["arms"]["Q_plain_qa"]["budget"]["processed_tokens_phase"],
                          "processed_S": rs[0]["arms"]["S_structured_fact"]["budget"]["processed_tokens_phase"]})
            max_abs = max(max_abs, d); max_rel = max(max_rel, d / max(q, s))
    return {"target_supervised_answer_tokens": A_TARGET_SUP, "pairs": diffs,
            "max_abs_supervised_diff": max_abs, "max_rel_supervised_diff": round(max_rel, 6),
            "matched_within_one_batch": max_rel < 0.002,
            "note": "A 只匹配 supervised answer token；步数与 processed token 因 Q/S 目标长度不同而不同，已逐项记录，不宣称等步数/等 processed token。"}


# ---------------- D: template isolation ----------------

def d_fit_items(doc, arm):
    items = []
    for row in doc["facts"]:
        target = row["q_target"] if arm["name"] == "Q_plain_qa" else row["s_target"]
        items.append({"id": f"d_fit_{row['fact_id']}", "family": "current_fit", "fact_id": row["fact_id"],
                      "prompt": row["train_prompt"], "expected": row["value"], "target_for_eval": target,
                      "rubric_keywords": None})
    return items


def d_draw(doc, arm):
    pool = doc["facts"] + doc["noise"]
    key = "q_target" if arm["name"] == "Q_plain_qa" else "s_target"
    nfact = len(doc["facts"])

    def draw(rng):
        idx = rng.randrange(len(pool))
        row = pool[idx]
        group = "current_fact" if idx < nfact else "noise"
        return row["train_prompt"] if idx < nfact else row["prompt"], row[key], group
    return draw


def run_d_seed(cfg: str, seed: int, d_train: dict, d_probes_doc: dict, v5_probe_doc: dict, v3_items: list):
    tok = ByteTokenizer()
    torch.manual_seed(seed + 31)
    init = make_model(CONFIGS[cfg], seed)
    # rollback anchor from frozen v0.5 base checkpoint (plain old facts), if present
    rb_raw = None
    rb_path = OUT_ROOT_V5 / "checkpoints" / f"{cfg}_seed{seed}_base.pt"
    if rb_path.exists():
        ck = torch.load(rb_path, map_location="cpu", weights_only=False)
        rb_model = TinyGPT(TinyGPTConfig(**ck["model_config"])); rb_model.load_state_dict(ck["model_state"]); rb_model.eval()
        rb_raw = gen(rb_model, tok, "退货申请期限是多少天？")
    old_items = build_old_retention_items()
    d_probes = d_probes_doc["probes"]
    v5_probes = v5_probe_doc["probes"]
    run = {"config": cfg, "seed": seed, "params": count_parameters(init),
           "rollback": {"source": str(rb_path.relative_to(Path(__file__).resolve().parent.parent)) if rb_path.exists() else None,
                        "param_f1_raw": rb_raw,
                        "param_f1_is_7tian": bool(rb_raw is not None and score_probe_v5({"id": "rb", "expected": "7天", "rubric_keywords": None}, rb_raw))},
           "arms": {}}
    for arm in ARMS:
        t0 = time.perf_counter()
        model = copy.deepcopy(init)
        stage = train_stage(model, d_draw(d_train, arm), D_STEPS, seed + 200, tok, desc=f"D_{arm['name']}_template_isolation")
        fit_eval = eval_items_v5(model, tok, d_fit_items(d_train, arm))
        d_eval = eval_items_v5(model, tok, d_probes)
        d_by_template = split_eval(d_eval)
        v5_eval = eval_items_v5(model, tok, v5_probes)
        v5_by_family = split_eval(v5_eval)
        old_eval = eval_items_v5(model, tok, old_items)
        neg_eval = eval_items_v5(model, tok, v3_items)
        neg_by_kind = split_eval(neg_eval)
        final_f1_row = next(r for r in fit_eval["rows"] if r["fact_id"] == "F1")
        mem = memory_consistency_v5(final_f1_row["raw_output"], rb_raw if rb_raw is not None else "")
        run["arms"][arm["name"]] = {
            "arm": arm, "train": stage,
            "budget": {"processed_tokens_phase": stage["processed_tokens"], "steps": stage["steps"],
                       "supervised_answer_tokens_phase": stage["supervised_answer_tokens"]},
            "train_fit": fit_eval, "d_probes": d_eval, "d_by_template": d_by_template,
            "v5_probes": v5_eval, "v5_by_family": v5_by_family,
            "old_retention_F2_F6": old_eval,
            "permanent_negative_v3": {"passed": neg_eval["passed"], "total": neg_eval["total"], "accuracy": neg_eval["accuracy"],
                                      "by_kind": neg_by_kind, "failure_taxonomy": neg_eval["failure_taxonomy"]},
            "memory_consistency": mem,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        print(f"D done {cfg} seed{seed} {arm['name']}: fit={fit_eval['passed']}/8 d={d_eval['passed']}/24 "
              f"v5read={v5_by_family['reading_paraphrase']['passed']}/16 "
              f"{run['arms'][arm['name']]['elapsed_seconds']}s", flush=True)
    return run


def summarize_d(runs):
    out = {}
    templates = ["cloze", "manual", "note"]
    v5fams = ["reading_paraphrase", "output_form", "condition", "info_order", "version", "stale_negation", "conflict_current"]
    for cfg in ("149k", "694k"):
        rs = [r for r in runs if r["config"] == cfg]
        if not rs:
            continue
        arms = {}
        for arm in ARMS:
            name = arm["name"]
            s = {"role": arm["role"],
                 "fit_total_mean": _mean(rs, name, lambda a: a["train_fit"]["accuracy"]),
                 "supervised_answer_tokens_mean": round(sum(r["arms"][name]["budget"]["supervised_answer_tokens_phase"] for r in rs) / len(rs), 1),
                 "d_total_mean": _mean(rs, name, lambda a: a["d_probes"]["accuracy"]),
                 "old_retention_F2_F6_mean": _mean(rs, name, lambda a: a["old_retention_F2_F6"]["accuracy"]),
                 "negative_paraphrase_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("paraphrase", {}).get("accuracy", 0.0)),
                 "negative_confusion_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("confusion", {}).get("accuracy", 0.0)),
                 "negative_combination_mean": _mean(rs, name, lambda a: a["permanent_negative_v3"]["by_kind"].get("combination", {}).get("accuracy", 0.0)),
                 "memory_new_adoption_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["new_fact_adoption"])),
                 "stale_leakage_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["stale_fact_leakage"])),
                 "rollback_restores_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["rollback_restores_state"])),
                 "conflict_detection_rate": _mean(rs, name, lambda a: float(a["memory_consistency"]["consistency"]["conflict_detection"])),
                 "structured_format_rate": _mean(rs, name, lambda a: a["d_probes"]["structured_format_rate"] or 0.0)}
            for t in templates:
                s[f"d_{t}_mean"] = _mean(rs, name, lambda a: a["d_by_template"].get(t, {}).get("accuracy", 0.0))
            for f in v5fams:
                s[f"v5_{f}_mean"] = _mean(rs, name, lambda a: a["v5_by_family"].get(f, {}).get("accuracy", 0.0))
            arms[name] = s
        diff = {t: round(arms["S_structured_fact"][f"d_{t}_mean"] - arms["Q_plain_qa"][f"d_{t}_mean"], 4) for t in templates}
        diff["d_total"] = round(arms["S_structured_fact"]["d_total_mean"] - arms["Q_plain_qa"]["d_total_mean"], 4)
        out[cfg] = {"seeds": [r["seed"] for r in rs], "n_seeds": len(rs), "arms": arms, "S_minus_Q": diff}
    return out


def run_experiment(out_dir: Path = OUT_ROOT, seeds=(7, 13, 29), configs=("149k", "694k")):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    train_doc = load_json(TRAIN_FILE)
    probe_doc = load_json(PROBES_FILE_V5)
    v3_items = build_v3_items()
    d_train = load_json(D_TRAIN_FILE)
    d_probe_doc = load_json(D_PROBES_FILE)
    a_runs = []
    for cfg in configs:
        for seed in seeds:
            t0 = time.perf_counter()
            r = run_a_seed(cfg, seed, train_doc, probe_doc, v3_items)
            r["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            a_runs.append(r)
            print(f"A finished {cfg} seed{seed} in {r['elapsed_seconds']}s", flush=True)
    d_runs = []
    for cfg in configs:
        for seed in seeds:
            t0 = time.perf_counter()
            r = run_d_seed(cfg, seed, d_train, d_probe_doc, probe_doc, v3_items)
            r["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            d_runs.append(r)
            print(f"D finished {cfg} seed{seed} in {r['elapsed_seconds']}s", flush=True)
    a_audit = budget_audit_a(a_runs)
    if not a_audit["matched_within_one_batch"]:
        raise AssertionError(f"A supervised token budget not matched: {a_audit}")
    report = {
        "version": "v0.6", "status": "EXPLORATORY_MULTI_SEED",
        "scope": "v0.6 只做评审指定的 A（supervised token 预算匹配）与 D（训练/测试模板彻底隔离）；CPU-only；不扩大模型/不启 GPU/不写真实库",
        "modules": {
            "A_supervised_token_matched": {
                "design": {"target_supervised_answer_tokens": A_TARGET_SUP, "batch": BATCH, "seq_len": TRAIN_SEQ_LEN,
                           "lr": LR, "base_steps": BASE_STEPS, "max_steps": A_MAX_STEPS,
                           "note": "按每批 supervised answer token 累计达到目标即停；Q/S 步数与 processed token 不同，逐项记录，不作等量宣称。"},
                "budget_audit": a_audit, "runs": a_runs, "summary_by_config": summarize_a(a_runs),
            },
            "D_template_isolation": {
                "design": {"steps": D_STEPS, "batch": BATCH, "seq_len": TRAIN_SEQ_LEN, "lr": LR,
                           "train_facts": 8, "train_noise": 6, "probe_count": len(d_probe_doc["probes"]),
                           "note": "只用 8 条当前事实的单条 canonical 训练问法训练；测试为 3 种未见模板 ×8 事实。processed token 等量；supervised answer token 不等，单独记录。"},
                "probe_independence": d_probe_doc["probe_independence"],
                "runs": d_runs, "summary_by_config": summarize_d(d_runs),
            },
        },
        "notes": [
            "A 与 D 是独立实验：A 复用 v0.5 Q/S 的 31 条训练样本，固定 supervised token 预算；D 是新的模板隔离训练/探针，不与 A 合并总分。",
            "永久保留 v0.3 冻结负基线 32 题（改写16/混淆8/组合8）与 v0.5 冻结 66 条探针；A/D 均按原题干与 v5 统一严格评分器评估；不用新探针替换旧探针。",
            "A 的 Q/S supervised token 在单批 answer token 长度内匹配（见 budget_audit），但 Q 需要更多步、更多 processed token；D 的 Q/S processed token 等量但 supervised token 不等。两个模块回答不同问题，不能混为“完全等预算”。",
            "D 的模板框架（移除 {attr} 占位符）与训练模板框架字符 trigram 重叠为 0；完整 prompt 因共享事实实体词仍有 trigram 重叠（max 0.1786），报告同时给出，不宣称词面完全无关。",
            "D 只训练 8 条当前事实，条件/版本/旧值否定族按设计未训练，仅作为保留探针报告，不能当作 D 的能力结论；D 的核心指标是 24 条模板隔离探针。",
            "v0.5 仍为 FROZEN；v0.6 未启动 B/C 模块，避免在 A/D 尚未解释前扩大监督形式搜索。3 seeds 小样本探索性，不外推到 Qwen 或真实部署。",
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_experiment()
    print(json.dumps({"A": r["modules"]["A_supervised_token_matched"]["summary_by_config"],
                      "D": r["modules"]["D_template_isolation"]["summary_by_config"],
                      "A_budget": r["modules"]["A_supervised_token_matched"]["budget_audit"]},
                     ensure_ascii=False, indent=2))
"""Tiny GPT L1 Fact Binding Validation v0.1（CPU-only 最小闭环）。

只回答一个问题：模型能否稳定学到一个最简单的 ID→value 映射，并在未见过的键值模板上高于随机置换控制。
边界：不新增监督格式、不扩模型、不搜索学习率、不启动 Qwen/GPU；只做 byte_149k（真实 149,184 参数）× lr=1e-3 × 3 seeds。
控制 A：程序字典查表（验证探针格式无歧义）。
控制 B：用与训练完全相同的问法评估（区分基础映射学习 vs 模板依赖）。
主实验：2 个训练模板 → 3 个 held-out 模板；控制臂按 seed 对 8 个 value 做确定性置换。
"""
from __future__ import annotations

import json, random, re, resource, time
from collections import Counter
from pathlib import Path
import torch

from training.diagnostics_v7_common import FACTS, norm, generate_text
from training.param_learning_v3 import CONFIGS, make_model, count_parameters
from training.param_learning_v5_common import encode_padded
from training.tokenizer import ByteTokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "data/l1_fact_binding_v0.1"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
REPORT = OUT_ROOT / "report.json"
PREREG = OUT_ROOT / "preregistration.json"

MODEL_CONFIG = "149k"
LR = 1e-3
STEPS = 600
BATCH = 4
TRAIN_SEQ_LEN = 128
SEEDS = (7, 13, 29)
CHECKPOINTS = (0, 100, 200, 300, 400, 500, 600)
TRAIN_TEMPLATES = ["键：{id}", "[ID:{id}]"]
TEST_TEMPLATES = ["记录号：{id}", "请读取{id}的值", "{id} 对应什么？"]
FACT_IDS = [f["id"] for f in FACTS]


def make_slots(seed: int | None = None):
    """seed=None 为原值映射；否则按冻结 seed 规则打乱 8 个 value（ID 位置不变）。"""
    if seed is None:
        return [dict(f) for f in FACTS]
    values = [f["value"] for f in FACTS]
    random.Random(1000 + seed).shuffle(values)
    return [{**f, "value": values[i]} for i, f in enumerate(FACTS)]


def make_items(slots):
    train_items, test_items = [], []
    for f in slots:
        for i, tmpl in enumerate(TRAIN_TEMPLATES):
            train_items.append({"id": f"L1_train_{f['id']}_{i}", "fact_id": f["id"], "template": f"train{i}",
                                "prompt": tmpl.format(id=f["id"]), "expected": f["value"]})
        for i, tmpl in enumerate(TEST_TEMPLATES):
            test_items.append({"id": f"L1_test_{f['id']}_{i}", "fact_id": f["id"], "template": f"heldout{i}",
                               "prompt": tmpl.format(id=f["id"]), "expected": f["value"]})
    return train_items, test_items


def lookup_baseline(slots, items):
    """控制 A：不训练，只用程序字典按 prompt 里的 ID 查表；同时验证每条 prompt 能唯一解析出 fact_id。"""
    mapping = {f["id"]: f["value"] for f in slots}
    rows = []
    for it in items:
        m = re.search(r"(F[1-6]|N[12])", it["prompt"])
        parsed = m.group(1) if m else None
        raw = mapping.get(parsed) if parsed else None
        ok = parsed == it["fact_id"] and raw is not None and norm(raw) == norm(it["expected"])
        rows.append({"id": it["id"], "fact_id": it["fact_id"], "prompt": it["prompt"],
                     "parsed_fact_id": parsed, "raw_output": raw, "passed": bool(ok)})
    return {"total": len(rows), "passed": sum(r["passed"] for r in rows),
            "accuracy": round(sum(r["passed"] for r in rows) / len(rows), 4), "rows": rows}


def eval_items(model, tok, items):
    rows = []
    for it in items:
        raw = generate_text(model, tok, it["prompt"], max_new_tokens=64)
        ok = norm(raw) == norm(it["expected"])
        rows.append({"id": it["id"], "fact_id": it["fact_id"], "template": it["template"],
                     "prompt": it["prompt"], "expected": it["expected"], "raw_output": raw,
                     "passed": bool(ok), "garble": "\ufffd" in raw})
    return {"passed": sum(r["passed"] for r in rows), "total": len(rows),
            "accuracy": round(sum(r["passed"] for r in rows) / max(1, len(rows)), 4),
            "garble_count": sum(r["garble"] for r in rows), "rows": rows}


def per_fact_summary(slots, train_rows, held_rows):
    out = []
    for f in slots:
        fid = f["id"]
        tr = [r for r in train_rows if r["fact_id"] == fid]
        he = [r for r in held_rows if r["fact_id"] == fid]
        out.append({"fact_id": fid, "attr": f["attr"], "assigned_value": f["value"],
                    "train_passed": sum(r["passed"] for r in tr), "train_total": len(tr),
                    "heldout_passed": sum(r["passed"] for r in he), "heldout_total": len(he),
                    "heldout_outputs": [{"template": r["template"], "raw_output": r["raw_output"],
                                         "passed": r["passed"]} for r in he]})
    return out


def train_one(seed: int, slots, tag: str):
    torch.set_num_threads(1)
    tok = ByteTokenizer()
    model = make_model(CONFIGS[MODEL_CONFIG], seed)
    params = count_parameters(model)
    assert params == 149184, params
    train_items, test_items = make_items(slots)
    torch.manual_seed(seed + 100)
    rng = random.Random(seed + 100)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    cache = {}
    losses, grad_norms = [], []
    clip_hits = 0
    processed_tokens = 0
    supervised_answer_tokens = 0
    ckpts = {}
    t0 = time.perf_counter()

    def snapshot(step):
        model.eval()
        te = eval_items(model, tok, train_items)
        he = eval_items(model, tok, test_items)
        return {"step": step, "train_passed": te["passed"], "train_total": te["total"],
                "heldout_passed": he["passed"], "heldout_total": he["total"],
                "train_garble": te["garble_count"], "heldout_garble": he["garble_count"]}

    ckpts["0"] = snapshot(0)
    model.train()
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(BATCH):
            it = train_items[rng.randrange(len(train_items))]
            key = (it["prompt"], it["expected"])
            if key not in cache:
                cache[key] = encode_padded(it["prompt"], it["expected"], tok, TRAIN_SEQ_LEN)
            x, y = cache[key]
            _, loss = model(x[:, :-1], y[:, 1:])
            (loss / BATCH).backward()
            step_loss += float(loss.detach()) / BATCH
            supervised_answer_tokens += int((y[0] != -100).sum().item())
            processed_tokens += TRAIN_SEQ_LEN
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if gn > 1.0:
            clip_hits += 1
        opt.step()
        losses.append(step_loss)
        grad_norms.append(gn)
        if step in CHECKPOINTS:
            ckpts[str(step)] = snapshot(step)
            model.train()
    model.eval()
    final_train = eval_items(model, tok, train_items)
    final_held = eval_items(model, tok, test_items)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "tag": tag, "seed": seed, "model_config": MODEL_CONFIG, "params": params,
        "lr": LR, "steps": STEPS, "batch": BATCH, "seq_len": TRAIN_SEQ_LEN,
        "processed_tokens": processed_tokens, "supervised_answer_tokens": supervised_answer_tokens,
        "slots": slots,
        "train_templates": TRAIN_TEMPLATES, "test_templates": TEST_TEMPLATES,
        "train": {"loss_initial": round(losses[0], 4), "loss_final": round(losses[-1], 4),
                  "loss_last20_mean": round(sum(losses[-20:]) / 20, 4),
                  "grad_clip_ratio": round(clip_hits / STEPS, 4),
                  "grad_norm_max": round(max(grad_norms), 4),
                  "grad_norm_first": round(grad_norms[0], 4), "grad_norm_last": round(grad_norms[-1], 4)},
        "checkpoints": ckpts,
        "final": {"train_passed": final_train["passed"], "train_total": final_train["total"],
                  "train_accuracy": final_train["accuracy"],
                  "heldout_passed": final_held["passed"], "heldout_total": final_held["total"],
                  "heldout_accuracy": final_held["accuracy"],
                  "train_garble": final_train["garble_count"], "heldout_garble": final_held["garble_count"],
                  "train_rows": final_train["rows"], "heldout_rows": final_held["rows"]},
        "per_fact": per_fact_summary(slots, final_train["rows"], final_held["rows"]),
        "elapsed_seconds": elapsed,
    }


def make_decision(orig_runs, perm_runs, control_a):
    orig_fit = [r["final"]["train_passed"] for r in orig_runs]
    orig_held = [r["final"]["heldout_passed"] for r in orig_runs]
    perm_held = [r["final"]["heldout_passed"] for r in perm_runs]
    orig_rate = sum(orig_held) / (len(orig_runs) * 24)
    perm_rate = sum(perm_held) / (len(perm_runs) * 24)
    paired = [{"seed": o["seed"], "original": oh, "permuted": ph,
               "delta": (oh - ph) / 24,
               "per_fact_delta": {a["fact_id"]: a["heldout_passed"] - b["heldout_passed"]
                                  for a, b in zip(o["per_fact"], p["per_fact"])}}
              for o, p, oh, ph in zip(orig_runs, perm_runs, orig_held, perm_held)]
    control_a_ok = all(x[part]["passed"] == x[part]["total"]
                       for x in control_a.values() for part in ("train", "heldout"))
    same_template_stable = all(p >= 15 for p in orig_fit)  # 每 seed 至少 15/16
    binding_above_control = all(o > p for o, p in zip(orig_held, perm_held)) and orig_rate > perm_rate
    template_dependent = same_template_stable and orig_rate < 0.5
    stable_high = binding_above_control and orig_rate >= 0.5 and (orig_rate - perm_rate) >= 0.25
    labels = []
    if not control_a_ok:
        labels.append("PROBE_INVALID")
    if not same_template_stable:
        labels.append("BASIC_TRAINING_OR_OPTIMIZATION_UNRESOLVED")
    elif template_dependent:
        labels.append("TEMPLATE_DEPENDENT")
    if not binding_above_control:
        labels.append("FACT_BINDING_NOT_DEMONSTRATED")
    if stable_high:
        labels.append("INDEPENDENT_TEMPLATES_STABLY_ABOVE_PERMUTED_CONTROL")
    if not control_a_ok:
        decision = "PROBE_INVALID"
    elif not same_template_stable:
        decision = "BASIC_MAPPING_OR_OPTIMIZATION_UNRESOLVED"
    elif not binding_above_control:
        decision = "FACT_BINDING_NOT_DEMONSTRATED"
    elif not stable_high:
        decision = "WEAK_SIGNAL_ABOVE_CONTROL_NEEDS_REPLICATION"
    else:
        decision = "L1_BINDING_SUPPORTED_PROCEED_TO_HIDDEN_STATE"
    return {"decision": decision, "labels": labels, "control_a_ok": control_a_ok,
            "same_template_stable_rule": "all 3 seeds train_passed >= 15/16",
            "same_template_stable": same_template_stable,
            "template_dependent_rule": "same template stable and heldout_mean < 0.50",
            "template_dependent": template_dependent,
            "binding_above_control_rule": "all 3 seeds original_heldout > permuted_heldout and mean original > mean permuted",
            "binding_above_control": binding_above_control,
            "stable_high_rule": "binding above control and original heldout mean >= 0.50 and mean gap >= 0.25",
            "stable_high": stable_high,
            "original_train_fit": orig_fit, "original_heldout": orig_held, "permuted_heldout": perm_held,
            "original_heldout_rate": round(orig_rate, 4), "permuted_heldout_rate": round(perm_rate, 4),
            "paired_by_seed": paired,
            "allowed_to_proceed_to_hidden_state": bool(stable_high),
            "note": "判定规则在运行前冻结；仅用行为层，不做 hidden-state 探针。"}


def _is_subsequence(a: str, b: str) -> bool:
    it = iter(b)
    return all(ch in it for ch in a)


def posthoc_output_diagnostics(runs):
    """Run 后补充诊断（不参与预注册判定）：检查每条事实在三条 held-out 模板上的输出一致性/近似截断。

    只能说明输出形态，不替代 exact-match 判定，也不证明模型“知道”该值。
    """
    out = {"original": {"fact_seed_pairs": 0, "all3_identical_norm": 0, "any_subsequence_near": 0,
                        "facts_with_any_exact": 0, "per_run": {}},
           "permuted": {"fact_seed_pairs": 0, "all3_identical_norm": 0, "any_subsequence_near": 0,
                        "facts_with_any_exact": 0, "per_run": {}}}
    for x in runs:
        agg = out[x["tag"]]
        per = []
        for f in x["per_fact"]:
            outs = [o["raw_output"] for o in f["heldout_outputs"]]
            exp = norm(f["assigned_value"])
            same = len({norm(o) for o in outs}) == 1
            near = any(_is_subsequence(norm(o), exp) or _is_subsequence(exp, norm(o)) for o in outs)
            any_exact = f["heldout_passed"] > 0
            agg["fact_seed_pairs"] += 1
            agg["all3_identical_norm"] += int(same)
            agg["any_subsequence_near"] += int(near)
            agg["facts_with_any_exact"] += int(any_exact)
            per.append({"fact_id": f["fact_id"], "assigned_value": f["assigned_value"],
                        "outputs": outs, "all3_identical_norm": same,
                        "any_subsequence_near": near, "exact_passed": f["heldout_passed"]})
        agg["per_run"][str(x["seed"])] = per
    return {"note": "后验输出形态诊断：all3_identical_norm=同一事实三条未见模板输出相同(去空白)；any_subsequence_near=输出/期望互为字符子序列；facts_with_any_exact=该事实至少一条模板 exact 命中。仅作调试线索，不改变预注册 exact-match 判定。",
            "original": out["original"], "permuted": out["permuted"]}


def main():
    t0 = time.time()
    # 先写预注册（运行前）
    prereg = {
        "name": "Tiny GPT L1 Fact Binding Validation v0.1",
        "status": "PREREGISTERED_BEFORE_RUN",
        "scope": "只验证 L1 事实键值映射；不增加监督格式、不扩大模型、不搜索学习率、不启动 Qwen/GPU、不做 hidden-state",
        "model_config": MODEL_CONFIG, "params": 149184, "lr": LR, "steps": STEPS, "batch": BATCH,
        "train_seq_len": TRAIN_SEQ_LEN, "seeds": list(SEEDS),
        "facts": FACTS, "train_templates": TRAIN_TEMPLATES, "test_templates": TEST_TEMPLATES,
        "train_items": 16, "heldout_items": 24,
        "control_a": "程序字典按 prompt 中 ID 查表；必须 24/24 heldout 与 16/16 train 全对",
        "control_b": "用与训练完全相同的 16 条问法评估，检查同模板是否稳定",
        "permutation": "byte_149k 上按 seed 用 random.Random(1000+seed) 打乱 8 个 value，ID 原位置不变",
        "checkpoints": list(CHECKPOINTS),
        "decision_rules": {
            "same_template_stable": "all 3 seeds train_passed >= 15/16",
            "template_dependent": "same_template_stable and heldout_mean < 0.50",
            "binding_above_control": "all 3 seeds original_heldout > permuted_heldout and mean original > mean permuted",
            "stable_high": "binding_above_control and original heldout mean >= 0.50 and gap >= 0.25",
            "proceed_to_hidden_state_only_if": "stable_high"
        },
    }
    PREREG.write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")

    orig_slots = make_slots(None)
    train_items, test_items = make_items(orig_slots)
    control_a = {
        "original_mapping": {"train": lookup_baseline(orig_slots, train_items),
                             "heldout": lookup_baseline(orig_slots, test_items)}
    }
    for seed in SEEDS:
        ps = make_slots(seed)
        ptr, pte = make_items(ps)
        control_a[f"permuted_seed{seed}"] = {"train": lookup_baseline(ps, ptr),
                                             "heldout": lookup_baseline(ps, pte)}

    runs = []
    for seed in SEEDS:
        for tag, slots in (("original", orig_slots), ("permuted", make_slots(seed))):
            r = train_one(seed, slots, tag)
            runs.append(r)
            f = r["final"]
            print(f"l1 done {tag} seed{seed}: params={r['params']} train={f['train_passed']}/16 "
                  f"heldout={f['heldout_passed']}/24 loss={r['train']['loss_final']} "
                  f"{r['elapsed_seconds']}s", flush=True)

    orig_runs = [r for r in runs if r["tag"] == "original"]
    perm_runs = [r for r in runs if r["tag"] == "permuted"]
    decision = make_decision(orig_runs, perm_runs, control_a)

    report = {
        "version": "l1_fact_binding_v0.1",
        "status": "L1_DIAGNOSTIC_COMPLETE",
        "name": "Tiny GPT L1 Fact Binding Validation v0.1",
        "scope": prereg["scope"],
        "preregistration_file": str(PREREG.relative_to(ROOT)),
        "design": prereg,
        "control_a_lookup_baseline": {
            k: {"train": v["train"]["passed"], "train_total": v["train"]["total"],
                "heldout": v["heldout"]["passed"], "heldout_total": v["heldout"]["total"]}
            for k, v in control_a.items()
        },
        "control_b_same_template": {
            "rule": "原模型在完全相同的 16 条训练问法上逐 seed 评估；即各 run 的 final.train_passed/16",
            "original": {str(r["seed"]): {"passed": r["final"]["train_passed"], "total": r["final"]["train_total"]} for r in orig_runs},
            "permuted": {str(r["seed"]): {"passed": r["final"]["train_passed"], "total": r["final"]["train_total"]} for r in perm_runs},
        },
        "decision": decision,
        "posthoc_output_diagnostics": posthoc_output_diagnostics(runs),
        "runs": runs,
        "total_elapsed_seconds": round(time.time() - t0, 2),
        "process_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", REPORT, "decision", decision["decision"], "labels", decision["labels"], flush=True)
    return report


if __name__ == "__main__":
    main()
"""v0.7 诊断实验三：694k 优化稳定性独立诊断（学习率对照，validation 选型，test 最后评估）。

固定 v0.5 数据/模型结构/初始化/seeds；base 固定为原 3e-3/700 步并跨 LR 复用；
臂阶段 800 步，lr ∈ {3e-3 基线, 1e-3 较低, 3e-4 更低}，Q/S 两臂，seeds 7/13/29。
每 200 步 checkpoint 记录 train loss/val loss/train fit/garble/clip/旧保持/新吸收；
预注册 selection rule：每 arm 只按最终(800步) 3 seeds 平均独立 validation loss 选 LR；
test 66 条 v5 探针在选型后评估，不参与选择。
"""
from __future__ import annotations

import copy, json, random, resource, statistics, time
from collections import Counter
from pathlib import Path
import torch

from training.diagnostics_v7_common import V7_ROOT, FACTS, norm
from training.param_learning_v5_common import (
    OUT_ROOT as V5_ROOT, TRAIN_SEQ_LEN, BATCH, BASE_STEPS, GEN_MAX_NEW,
    encode_padded, train_stage, eval_items_v5, split_eval, load_json, score_probe_v5,
)
from training.representation_v5 import (
    TRAIN_FILE, PROBES_FILE_V5, ARMS, build_fit_items, build_old_retention_items, arm_draw,
)
from training.param_learning_v3 import CONFIGS, make_model, count_parameters
from training.tokenizer import ByteTokenizer

OUT = V7_ROOT / "optim-lr-report.json"
VAL_FILE = V7_ROOT / "stability-val-v0.7.json"
LRS = {"baseline_3e-3": 3e-3, "low_1e-3": 1e-3, "lower_3e-4": 3e-4}
SEEDS = (7, 13, 29)
STEPS = 800
CHECKPOINTS = [0, 200, 400, 600, 800]
CFG = "694k"


def build_validation():
    """独立 validation：8 当前事实 ×2 个新简单模板；不进入训练，不用于 test 探针。"""
    items = []
    for arm in ARMS:
        for f in FACTS:
            for j, tmpl in enumerate(["请告诉我{attr}。", "帮忙查一下：{attr}。"]):
                p = tmpl.format(attr=f["attr"])
                target = f["value"] if arm["name"] == "Q_plain_qa" else \
                    f"字段={f['attr']}；值={f['value']}；版=v2；状态=当前"
                items.append({"id": f"val_{arm['name']}_{f['id']}_{j}", "family": "validation",
                              "fact_id": f["id"], "prompt": p, "expected": f["value"],
                              "target_for_eval": target, "rubric_keywords": None})
    return items


def val_loss(model, tok, val_items):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for it in val_items:
            x, y = encode_padded(it["prompt"], it["target_for_eval"], tok, TRAIN_SEQ_LEN)
            _, loss = model(x[:, :-1], y[:, 1:])
            n = int((y[:, 1:] != -100).sum().item())
            total_loss += float(loss.item()) * n
            total_tokens += n
    return round(total_loss / max(1, total_tokens), 5)


def eval_checkpoint_v7(model, tok, fit_items, old_items, val_items):
    fit = eval_items_v5(model, tok, fit_items)
    old = eval_items_v5(model, tok, old_items)
    val = eval_items_v5(model, tok, val_items)
    rows_all = fit["rows"] + old["rows"] + val["rows"]
    garbled = [r for r in rows_all if "\ufffd" in r["raw_output"]]
    f1 = next(r for r in fit["rows"] if r["id"] == "tr_curr_01")
    return {
        "val_loss": val_loss(model, tok, val_items),
        "val_fit_passed": val["passed"], "val_fit_total": val["total"],
        "val_exact_target_rate": val["exact_target_rate"],
        "train_fit_passed": fit["passed"], "train_fit_total": fit["total"],
        "old_retention_passed": old["passed"], "old_retention_total": old["total"],
        "new_fact_adoption": bool(f1["passed"]), "f1_raw": f1["raw_output"],
        "garble_outputs": len(garbled), "outputs_checked": len(rows_all),
        "garble_rate": round(len(garbled) / len(rows_all), 4),
        "garble_ids": [r["id"] for r in garbled],
    }


def train_arm_with_ckpts(model, draw_fn, steps, seed, tok, fit_items, old_items, val_items, lr):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    cache = {}
    counts = Counter()
    losses, grad_norms = [], []
    clip_hits = 0
    proc = sup = 0
    ckpts = {}
    model.eval()
    ckpts["0"] = eval_checkpoint_v7(model, tok, fit_items, old_items, val_items)
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(BATCH):
            q, a, group = draw_fn(rng)
            counts[group] += 1
            key = (q, a)
            if key not in cache:
                cache[key] = encode_padded(q, a, tok, TRAIN_SEQ_LEN)
            x, y = cache[key]
            _, loss = model(x[:, :-1], y[:, 1:])
            (loss / BATCH).backward()
            step_loss += float(loss.detach()) / BATCH
            sup += int((y[0] != -100).sum().item())
            proc += TRAIN_SEQ_LEN
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if gn > 1.0:
            clip_hits += 1
        opt.step()
        losses.append(step_loss); grad_norms.append(gn)
        if step in CHECKPOINTS:
            model.eval()
            ckpts[str(step)] = eval_checkpoint_v7(model, tok, fit_items, old_items, val_items)
            model.train()
    model.eval()
    return {
        "steps": steps, "lr": lr, "processed_tokens": proc, "supervised_answer_tokens": sup,
        "draw_counts": dict(counts), "draw_share_pct": {k: round(v / sum(counts.values()) * 100, 2) for k, v in counts.items()},
        "loss_initial": round(losses[0], 4), "loss_final": round(losses[-1], 4),
        "loss_last20_mean": round(sum(losses[-20:]) / 20, 4),
        "grad_norm_first": round(grad_norms[0], 4), "grad_norm_last": round(grad_norms[-1], 4),
        "grad_norm_mean": round(sum(grad_norms) / len(grad_norms), 4),
        "grad_norm_max": round(max(grad_norms), 4),
        "grad_clip_ratio": round(clip_hits / steps, 4),
        "grad_norm_curve": [round(x, 4) for x in grad_norms],
        "train_loss_curve": [round(x, 4) for x in losses],
        "checkpoints": ckpts,
    }


def mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def main():
    torch.set_num_threads(1)
    t0 = time.time()
    tok = ByteTokenizer()
    train_doc = load_json(TRAIN_FILE)
    probe_doc = load_json(PROBES_FILE_V5)
    probes = probe_doc["probes"]
    old_items = build_old_retention_items()
    val_by_arm = {a["name"]: [it for it in build_validation() if a["name"] in it["id"]] for a in ARMS}
    fit_by_arm = {a["name"]: build_fit_items(train_doc["samples"], a) for a in ARMS}
    # 冻结 validation 与隔离审计（运行前写盘）
    all_val = [it for a in ARMS for it in val_by_arm[a["name"]]]
    train_prompts = {r["prompt"] for r in train_doc["samples"]} | {r["prompt"] for r in train_doc["old_replay"]} | {r["prompt"] for r in train_doc["noise"]}
    probe_prompts = {p["prompt"] for p in probes}
    val_prompts = {it["prompt"] for it in all_val}
    val_snapshot = {
        "version": "v0.7_stability_validation", "status": "PREREGISTERED_NOT_RUN",
        "count_per_arm": len(val_by_arm["Q_plain_qa"]),
        "templates": ["请告诉我{attr}。", "帮忙查一下：{attr}。"],
        "note": "独立 validation，仅用于学习率/checkpoint 选择；不来自 v5 66 条 test 探针，也不进入训练。",
        "isolation": {"exact_overlap_with_train": len(val_prompts & train_prompts),
                      "exact_overlap_with_v5_test_probes": len(val_prompts & probe_prompts)},
        "items_by_arm": val_by_arm,
    }
    VAL_FILE.write_text(json.dumps(val_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    # 固定 base：每 seed 训练一次（原 3e-3、700 步），所有 LR 共用同一 base
    bases = {}
    for seed in SEEDS:
        torch.manual_seed(seed + 11)
        base = make_model(CONFIGS[CFG], seed)
        base_items = [{"id": f"base_{fid}", "family": "base_old", "fact_id": fid, "prompt": q, "expected": a, "rubric_keywords": None}
                      for fid, q, a, _ in __import__("training.param_learning_v3", fromlist=["OLD_INIT"]).OLD_INIT]
        btrain = train_stage(base, lambda rng: (lambda row: (row[1], row[2], "old_base"))(
            __import__("training.param_learning_v3", fromlist=["OLD_INIT"]).OLD_INIT[rng.randrange(6)]),
            700, seed, tok, desc="old_v1_base_plain")
        base_eval = eval_items_v5(base, tok, base_items)
        rb = eval_items_v5(base, tok, [{"id": "rb", "family": "rollback", "fact_id": "F1", "prompt": "退货申请期限是多少天？", "expected": "7天", "rubric_keywords": None}])
        bases[seed] = {"model": base, "base_train": btrain, "base_old_retention": base_eval,
                       "rollback_f1_raw": rb["rows"][0]["raw_output"], "rollback_f1_is_7tian": rb["rows"][0]["passed"]}
        print(f"base done seed{seed}: old={base_eval['passed']}/6 rollback={rb['rows'][0]['raw_output']} {btrain['elapsed_seconds'] if 'elapsed_seconds' in btrain else round(btrain.get('elapsed_seconds',0),1)}", flush=True)

    runs = []
    for arm in ARMS:
        name = arm["name"]
        for lr_tag, lr in LRS.items():
            for seed in SEEDS:
                t1 = time.perf_counter()
                model = copy.deepcopy(bases[seed]["model"])
                tr = train_arm_with_ckpts(model, arm_draw(arm, train_doc), STEPS, seed + 100, tok,
                                          fit_by_arm[name], old_items, val_by_arm[name], lr)
                # test 探针：只记录，不参与 LR 选择
                probe_eval = eval_items_v5(model, tok, probes)
                probe_fam = split_eval(probe_eval)
                run = {"config": CFG, "seed": seed, "arm": name, "lr_tag": lr_tag, "lr": lr,
                       "params": count_parameters(model), "train": tr,
                       "test_probes": {"passed": probe_eval["passed"], "total": probe_eval["total"],
                                       "accuracy": probe_eval["accuracy"], "by_family": probe_fam},
                       "elapsed_seconds": round(time.perf_counter() - t1, 2)}
                runs.append(run)
                ck = tr["checkpoints"]
                print(f"opt done {name} {lr_tag} seed{seed}: loss {tr['loss_initial']}->{tr['loss_final']} "
                      f"val {ck['800']['val_loss']} fit {ck['800']['train_fit_passed']}/31 "
                      f"old {ck['800']['old_retention_passed']}/5 new {ck['800']['new_fact_adoption']} "
                      f"garble {ck['800']['garble_rate']} clip {tr['grad_clip_ratio']} {run['elapsed_seconds']}s", flush=True)

    # 预注册选择规则：每 arm 用最终 800 步 sigma validation loss 均值最低选 LR（不看 test）
    selected = {}
    for arm in ARMS:
        name = arm["name"]
        cand = []
        for lr_tag in LRS:
            rs = [r for r in runs if r["arm"] == name and r["lr_tag"] == lr_tag]
            cand.append((mean([r["train"]["checkpoints"]["800"]["val_loss"] for r in rs]), lr_tag))
        cand.sort()
        selected[name] = {"rule": "min mean final(800步) validation_loss across 3 seeds; test probes not used",
                          "selected_lr_tag": cand[0][1], "selected_lr": LRS[cand[0][1]],
                          "mean_final_val_loss": cand[0][0], "ranking": [{"lr_tag": t, "mean_final_val_loss": v} for v, t in cand]}

    summary = {}
    for arm in ARMS:
        name = arm["name"]
        summary[name] = {}
        for lr_tag in LRS:
            rs = [r for r in runs if r["arm"] == name and r["lr_tag"] == lr_tag]
            s = {"n_seeds": len(rs), "lr": LRS[lr_tag],
                 "final_val_loss_mean": mean([r["train"]["checkpoints"]["800"]["val_loss"] for r in rs]),
                 "final_val_fit_mean": mean([r["train"]["checkpoints"]["800"]["val_fit_passed"] / r["train"]["checkpoints"]["800"]["val_fit_total"] for r in rs]),
                 "final_train_fit_mean": mean([r["train"]["checkpoints"]["800"]["train_fit_passed"] / 31 for r in rs]),
                 "final_old_retention_mean": mean([r["train"]["checkpoints"]["800"]["old_retention_passed"] / 5 for r in rs]),
                 "final_new_fact_adoption_rate": mean([float(r["train"]["checkpoints"]["800"]["new_fact_adoption"]) for r in rs]),
                 "final_garble_rate_mean": mean([r["train"]["checkpoints"]["800"]["garble_rate"] for r in rs]),
                 "final_train_loss_mean": mean([r["train"]["loss_final"] for r in rs]),
                 "grad_clip_ratio_mean": mean([r["train"]["grad_clip_ratio"] for r in rs]),
                 "grad_norm_max_mean": mean([r["train"]["grad_norm_max"] for r in rs]),
                 "test_probe_accuracy_mean": mean([r["test_probes"]["accuracy"] for r in rs]),
                 "test_probe_passed": [r["test_probes"]["passed"] for r in rs],
                 "ckpt_train_fit_curves": [[r["train"]["checkpoints"][str(s)]["train_fit_passed"] for s in CHECKPOINTS] for r in rs],
                 "ckpt_val_loss_curves": [[r["train"]["checkpoints"][str(s)]["val_loss"] for s in CHECKPOINTS] for r in rs],
                 "ckpt_val_fit_curves": [[r["train"]["checkpoints"][str(s)]["val_fit_passed"] for s in CHECKPOINTS] for r in rs],
                 "ckpt_garble_curves": [[r["train"]["checkpoints"][str(s)]["garble_rate"] for s in CHECKPOINTS] for r in rs],
                 "ckpt_old_curves": [[r["train"]["checkpoints"][str(s)]["old_retention_passed"] for s in CHECKPOINTS] for r in rs],
                 "ckpt_new_curves": [[int(r["train"]["checkpoints"][str(s)]["new_fact_adoption"]) for s in CHECKPOINTS] for r in rs]}
            # test by family
            for fam in ["reading_paraphrase", "output_form", "condition", "info_order", "version", "stale_negation", "conflict_current"]:
                s[f"test_{fam}_mean"] = mean([r["test_probes"]["by_family"].get(fam, {}).get("accuracy") or 0.0 for r in rs])
            summary[name][lr_tag] = s

    report = {
        "version": "v0.7_diag_optim_lr",
        "status": "DIAGNOSTIC_EXPLORATORY",
        "scope": "694k 优化稳定性独立诊断：学习率对照（baseline 3e-3 / low 1e-3 / lower 3e-4），独立 validation 选型，test 最后评估；不按 test 选 lr，不扩大参数/不改架构/不启 GPU",
        "design": {"config": CFG, "steps": STEPS, "checkpoints": CHECKPOINTS, "batch": BATCH, "seq_len": TRAIN_SEQ_LEN,
                   "seeds": list(SEEDS), "arms": [a["name"] for a in ARMS], "lrs": LRS,
                   "base_steps": 700, "base_lr": 3e-3,
                   "validation_file": str(VAL_FILE.relative_to(V7_ROOT.parent.parent)),
                   "validation_isolation": val_snapshot["isolation"],
                   "selection_rule": selected,
                   "note": "base 固定 3e-3/700 步并跨 LR 复用；只改变臂阶段 lr；validation 由 8 事实 ×2 新模板组成，不来自 v5 test 探针。"},
        "summary": summary,
        "runs": runs,
        "bases": {str(seed): {"base_old_retention_passed": bases[seed]["base_old_retention"]["passed"],
                              "rollback_f1_raw": bases[seed]["rollback_f1_raw"],
                              "rollback_f1_is_7tian": bases[seed]["rollback_f1_is_7tian"]} for seed in SEEDS},
        "total_elapsed_seconds": round(time.time() - t0, 2),
        "process_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT, "elapsed", report["total_elapsed_seconds"], flush=True)
    return report


if __name__ == "__main__":
    main()
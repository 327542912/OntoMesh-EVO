"""v0.5 694k 训练稳定性诊断（不重写 v0.5 模型/报告，只复现同 seed 训练并记录诊断量）。

按用户评审要求记录：初始/最终 loss、梯度范数、每个训练事实首次/最终命中观测步（每100步采样）、
乱码输出出现位置、checkpoint 间指标变化。复现 v5 的训练与数据抽取；仅在 eval 时生成，不更新参数。
"""
from __future__ import annotations

import copy, json, random, time, statistics
from collections import Counter
from pathlib import Path
import torch

from training.param_learning_v5_common import (
    OUT_ROOT, TRAIN_SEQ_LEN, BATCH, LR, BASE_STEPS, ARM_STEPS, GEN_MAX_NEW,
    encode_padded, train_stage, gen, eval_items_v5, load_json,
)
from training.representation_v5 import (
    TRAIN_FILE, PROBES_FILE_V5, ARMS, build_fit_items, build_old_retention_items,
    build_v3_items, arm_draw,
)
from training.param_learning_v3 import OLD_INIT, CONFIGS, make_model, count_parameters
from training.tokenizer import ByteTokenizer, EOS_ID

OUT = OUT_ROOT / "stability-v0.5-694k.json"
CHECKPOINT_STEPS = [0, 100, 200, 300, 400, 500, 600, 700, 800]
DIAG_SEEDS = (7, 13, 29)


def garble_positions(raw: str):
    return [i for i, ch in enumerate(raw) if ch == "\ufffd"]


def eval_checkpoint(model, tok, fit_items, old_items):
    fit = eval_items_v5(model, tok, fit_items)
    old = eval_items_v5(model, tok, old_items)
    garbled = []
    for row in fit["rows"]:
        pos = garble_positions(row["raw_output"])
        if pos:
            garbled.append({"id": row["id"], "char_positions": pos, "raw_output": row["raw_output"],
                            "failure_type": row["failure_type"]})
    f1_row = next(r for r in fit["rows"] if r["id"] == "tr_curr_01")
    return {
        "fit_passed": fit["passed"], "fit_total": fit["total"], "fit_exact_target_rate": fit["exact_target_rate"],
        "old_passed": old["passed"], "old_total": old["total"],
        "f1_raw": f1_row["raw_output"],
        "f1_adopted_10tian": f1_row["passed"],
        "garbled_outputs": len(garbled), "garbled_events": garbled,
        "fit_by_type": {k: v["passed"] for k, v in __import__("training.param_learning_v5_common", fromlist=["split_eval"]).split_eval(fit).items()},
    }


def train_with_diagnostics(model, draw_fn, steps, seed, tok, fit_items, old_items, desc):
    """与 v5 train_stage 相同的优化/抽样/缓存逻辑；额外记录每步 loss/梯度范数与 checkpoint 指标。"""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    rng = random.Random(seed)
    cache = {}
    counts = Counter()
    losses = []
    grad_norms = []
    proc = 0
    sup = 0
    model.eval()
    checkpoints = {}
    if 0 in CHECKPOINT_STEPS:
        checkpoints["0"] = eval_checkpoint(model, tok, fit_items, old_items)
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
        opt.step()
        losses.append(step_loss)
        grad_norms.append(gn)
        if step in CHECKPOINT_STEPS:
            model.eval()
            checkpoints[str(step)] = eval_checkpoint(model, tok, fit_items, old_items)
            model.train()
    model.eval()
    total = sum(counts.values())
    # first/last hit from checkpoints (step>=0), based on fit passed；granularity=100
    first_hit = {}
    last_hit = {}
    for item in fit_items:
        iid = item["id"]
        hits = [int(st) for st, c in checkpoints.items()
                if any(r["id"] == iid and r["passed"] for r in c.get("_fit_rows", []))]
        # 不在 checkpoint 里存 rows（太大），改用单独记录的 hit 表在调用处补；见 run 函数
        first_hit[iid] = hits[0] if hits else None
        last_hit[iid] = hits[-1] if hits else None
        _ = iid
    # hit 表由 checkpoint 的 fit_by_id（单独记录）计算，调用者传入；这里保留占位
    return {
        "stage": desc, "steps": steps, "batch": BATCH, "seq_len": TRAIN_SEQ_LEN,
        "processed_tokens": proc, "supervised_answer_tokens": sup,
        "loss_initial_step": round(losses[0], 4), "loss_final_step": round(losses[-1], 4),
        "loss_first20_mean": round(sum(losses[:20]) / 20, 4),
        "loss_last20_mean": round(sum(losses[-20:]) / 20, 4),
        "grad_norm": {"first": round(grad_norms[0], 4), "last": round(grad_norms[-1], 4),
                      "mean": round(sum(grad_norms) / len(grad_norms), 4),
                      "median": round(statistics.median(grad_norms), 4),
                      "p95": round(sorted(grad_norms)[int(0.95 * (len(grad_norms) - 1))], 4),
                      "max": round(max(grad_norms), 4),
                      "first20_mean": round(sum(grad_norms[:20]) / 20, 4),
                      "last20_mean": round(sum(grad_norms[-20:]) / 20, 4)},
        "draw_counts": dict(counts), "draw_share_pct": {k: round(v / total * 100, 2) for k, v in counts.items()},
        "checkpoints": checkpoints,
        "loss_curve": [round(x, 5) for x in losses],
        "grad_norm_curve": [round(x, 5) for x in grad_norms],
    }


def run_seed(cfg, seed, train_doc, v3_items):
    tok = ByteTokenizer()
    fit_by_arm = {arm["name"]: build_fit_items(train_doc["samples"], arm) for arm in ARMS}
    old_items = build_old_retention_items()
    torch.manual_seed(seed + 11)
    base = make_model(CONFIGS[cfg], seed)
    # 严格复现 v5 的 base 训练（不记录每步诊断）
    base_train = train_stage(base, lambda rng: (lambda row: (row[1], row[2], "old_base"))(OLD_INIT[rng.randrange(len(OLD_INIT))]),
                             BASE_STEPS[cfg], seed, tok, desc="old_v1_base_plain")
    result = {"config": cfg, "seed": seed, "params": count_parameters(base), "base_train_summary": base_train, "arms": {}}
    for arm in ARMS:
        name = arm["name"]
        model = copy.deepcopy(base)
        fit_items = fit_by_arm[name]
        # 为了计算首次/最终命中，训练循环按 checkpoint 单独存 fit rows 的 passed 表
        # 这里改写：使用 train_with_diagnostics 但额外在每个 checkpoint 记录 per-id passed。
        # 由于 train_with_diagnostics 目前只存聚合，调用后无法回溯逐题；下面用相同逻辑内联补 hit 记录。
        # 采用简化：额外在 eval_checkpoint 返回 rows 的 id/passed/raw（仅保存必要字段）。
        # monkey patch not needed: reimplement eval_checkpoint_with_ids wrapper inside.
        t0 = time.perf_counter()
        torch.manual_seed(seed + 100)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        rng = random.Random(seed + 100)
        cache = {}
        losses = []
        grad_norms = []
        checkpoints = {}
        hit_table = {it["id"]: {"passed_at": []} for it in fit_items}
        proc = 0; sup = 0; counts = Counter()
        model.eval()
        ck0 = eval_items_v5(model, tok, fit_items)
        ck0_old = eval_items_v5(model, tok, old_items)
        checkpoints["0"] = summarize_ck(ck0, ck0_old, fit_items)
        model.train()
        for step in range(1, ARM_STEPS + 1):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(BATCH):
                q, a, group = arm_draw(arm, train_doc)(rng)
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
            opt.step()
            losses.append(step_loss); grad_norms.append(gn)
            if step in CHECKPOINT_STEPS:
                model.eval()
                ck = eval_items_v5(model, tok, fit_items); ck_old = eval_items_v5(model, tok, old_items)
                checkpoints[str(step)] = summarize_ck(ck, ck_old, fit_items)
                for row in ck["rows"]:
                    hit_table[row["id"]]["passed_at"].append({"step": step, "passed": row["passed"], "raw_output": row["raw_output"]})
                model.train()
        model.eval()
        for iid, h in hit_table.items():
            steps_hit = [x["step"] for x in h["passed_at"] if x["passed"]]
            h["first_hit_step"] = steps_hit[0] if steps_hit else None
            h["last_hit_step"] = steps_hit[-1] if steps_hit else None
            h["final_hit"] = bool(h["passed_at"] and h["passed_at"][-1]["passed"])
        result["arms"][name] = {
            "seed_arg_used_for_torch_and_rng": seed + 100,
            "train": {
                "steps": ARM_STEPS, "batch": BATCH, "seq_len": TRAIN_SEQ_LEN, "processed_tokens": proc,
                "supervised_answer_tokens": sup, "draw_counts": dict(counts),
                "loss_initial_step": round(losses[0], 4), "loss_first20_mean": round(sum(losses[:20]) / 20, 4),
                "loss_final_step": round(losses[-1], 4), "loss_last20_mean": round(sum(losses[-20:]) / 20, 4),
                "grad_norm": {"first": round(grad_norms[0], 4), "last": round(grad_norms[-1], 4),
                              "mean": round(sum(grad_norms) / len(grad_norms), 4),
                              "median": round(statistics.median(grad_norms), 4),
                              "p95": round(sorted(grad_norms)[int(0.95 * (len(grad_norms) - 1))], 4),
                              "max": round(max(grad_norms), 4),
                              "first20_mean": round(sum(grad_norms[:20]) / 20, 4),
                              "last20_mean": round(sum(grad_norms[-20:]) / 20, 4)},
                "loss_curve": [round(x, 5) for x in losses],
                "grad_norm_curve": [round(x, 5) for x in grad_norms],
            },
            "checkpoints": checkpoints,
            "hit_table": hit_table,
            "checkpoint_granularity_steps": 100,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        print(f"diag done {cfg} seed{seed} {name}: loss {losses[0]:.4f}->{losses[-1]:.4f} "
              f"fit_final={checkpoints['800']['fit_passed']}/31 max_grad={max(grad_norms):.3f} "
              f"{result['arms'][name]['elapsed_seconds']}s", flush=True)
    return result


def summarize_ck(ck, ck_old, fit_items):
    garbled = []
    per_id = {}
    for row in ck["rows"]:
        pos = garble_positions(row["raw_output"])
        per_id[row["id"]] = {"passed": row["passed"], "raw_output": row["raw_output"], "failure_type": row["failure_type"]}
        if pos:
            garbled.append({"id": row["id"], "char_positions": pos, "raw_output": row["raw_output"]})
    f1_ok = per_id["tr_curr_01"]["passed"]
    return {
        "fit_passed": ck["passed"], "fit_total": ck["total"],
        "fit_exact_target_rate": ck["exact_target_rate"],
        "fit_by_type": {k: v["passed"] for k, v in __import__("training.param_learning_v5_common", fromlist=["split_eval"]).split_eval(ck).items()},
        "old_passed": ck_old["passed"], "old_total": ck_old["total"],
        "f1_raw": per_id["tr_curr_01"]["raw_output"], "f1_adopted_10tian": f1_ok,
        "garbled_outputs": len(garbled), "garbled_events": garbled,
        "per_item": per_id,
    }


def run_diagnostic():
    torch.set_num_threads(1)
    train_doc = load_json(TRAIN_FILE); v3_items = build_v3_items()
    runs = []
    for seed in DIAG_SEEDS:
        t0 = time.perf_counter()
        r = run_seed("694k", seed, train_doc, v3_items)
        r["seed_elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        runs.append(r)
    report = {
        "version": "v0.5-stability-diag-694k", "status": "DIAGNOSTIC_REPLAY_OF_FROZEN_V05",
        "scope": "复现 v0.5 694k 训练（同 seed/数据/步数）用于诊断，不改 v0.5 报告/评分；149k 未重跑",
        "checkpoint_steps": CHECKPOINT_STEPS, "checkpoint_granularity_steps": 100,
        "note": "first/last hit 是按每 100 步 checkpoint 采样得到的观测步，不是精确单步；乱码以解码输出中的 U+FFFD 字符位置计。",
        "runs": runs,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_diagnostic()
    print("written", OUT)
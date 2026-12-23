"""L1 行为层诊断：Greedy vs Teacher-forced（只做一次，不改训练配置、不进入 hidden-state）。

复用 L1 Fact Binding Validation v0.1 的 deterministic 训练路径与 seed/data/RNG：
- 原 v0.1 只把 200/600 步指标写进 JSON、没有落盘 .pt；本脚本用完全相同的初始化/数据顺序/RNG 重放训练，
  在 step=200 与 step=600 取 state_dict，并先校验这两个点的 train/heldout 计数与 v0.1 report 完全一致；
- 对每个模型状态、每条事实×seed×模板（训练 2 模板 + 独立 3 模板）记录：
  期望答案 UTF-8 bytes、greedy 原始 bytes/解码文本、第一不匹配字节、是否输出 EOS、
  是否异常重复、与其他事实答案串的碰撞、teacher-forced 每个答案 token（字节 + EOS）的 CE loss；
- teacher-forced loss 明确排除 prompt loss；分别报所有答案 token（含 EOS）、仅答案字节、EOS 位置；
- 多标签错误分类按用户给定六类（WRONG_VALUE / TRUNCATED_ANSWER / BYTE_OR_DECODE_ERROR /
  REPETITION / CROSS_FACT_COLLISION / OTHER），并额外记录 SUBSEQUENCE_PARTIAL 作为后验缺字节标记；
- 预注册 TF_LOW/TF_HIGH 阈值与诊断分支映射，运行前写盘。
"""
from __future__ import annotations

import copy, json, math, random, re, resource, time
from collections import Counter, defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

from training.diagnostics_v7_common import FACTS, norm
from training.l1_fact_binding import (
    make_slots, make_items, TRAIN_TEMPLATES, TEST_TEMPLATES, SEEDS, STEPS, BATCH,
    TRAIN_SEQ_LEN, LR, MODEL_CONFIG,
)
from training.param_learning_v3 import CONFIGS, make_model, count_parameters
from training.param_learning_v5_common import encode_padded
from training.tokenizer import ByteTokenizer, EOS_ID

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data/l1_fact_binding_v0.1"
CKPT_DIR = DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
PREREG = DIR / "generation_diagnostic_preregistration.json"
REPORT = DIR / "generation_diagnostic_report.json"
V01_REPORT = DIR / "report.json"

CKPT_STEPS = (200, 600)
CATEGORIES = ["WRONG_VALUE", "TRUNCATED_ANSWER", "BYTE_OR_DECODE_ERROR", "REPETITION", "CROSS_FACT_COLLISION", "OTHER"]


def pre_registration():
    return {
        "name": "Tiny GPT L1 Greedy vs Teacher-Forced Behavioral Diagnostic v0.1",
        "status": "PREREGISTERED_BEFORE_RUN",
        "scope": "仅行为层诊断；不改训练配置、不搜索超参数、不做 hidden-state、不启动 Qwen/GPU、不新增监督格式",
        "model_config": MODEL_CONFIG, "params": 149184, "lr": LR, "seeds": list(SEEDS),
        "checkpoints": list(CKPT_STEPS), "inputs": {"train_templates": TRAIN_TEMPLATES,
                                                     "heldout_templates": TEST_TEMPLATES},
        "checkpoint_provenance": "原 v0.1 只保存 200/600 指标未保存 .pt；脚本以相同初始化/数据/RNG/训练代码重放训练重建 200/600 state_dict，并先断言该 checkpoint 的 train/heldout 通过数与 v0.1 report 完全一致后才用于诊断；不重新搜索超参数。",
        "teacher_forced_definition": {
            "answer_sequence": "expected_answer UTF-8 bytes + EOS_ID(258)",
            "prompt_loss_excluded": True,
            "reported_losses": ["mean_answer_loss_all_tokens（含 EOS）", "mean_answer_loss_bytes_only（不含 EOS）", "eos_loss", "every answer token/byte position CE loss", "answer_top1_accuracy（含 EOS 的逐 token argmax 正确率）"],
            "TF_LOW": "mean_answer_loss_all_tokens <= 0.50 nats AND answer_top1_accuracy >= 0.90",
            "TF_HIGH": "mean_answer_loss_all_tokens >= 1.50 nats OR answer_top1_accuracy <= 0.50",
            "TF_MIDDLE": "其他",
            "note": "TF_LOW 只表示给定正确前缀后答案 token 易预测，不证明可迁移事实表示。",
        },
        "greedy_definition": {
            "decode": "与 v0.1 generate_text 相同：max_new_tokens=64，argmax，遇 EOS 停；raw_bytes 仅收集 0..255 byte token；解码 errors='replace'",
            "record_per_row": ["expected_utf8_bytes", "greedy_raw_bytes", "decoded_text", "first_mismatch_byte_index", "eos_emitted", "hit_max_new", "special_non_eos_ids", "utf8_valid", "contains_replacement", "repetition", "collision lists", "teacher-forced loss per position"],
        },
        "error_classification_multi_label": {
            "WRONG_VALUE": "输出完整但对应错误值：非空、有效 UTF-8、非严格前缀/非仅缺字节子序列，且不属于其他明确标签（或规范化文本等于另一事实完整答案值）",
            "TRUNCATED_ANSWER": "非空 greedy 原始 bytes 是期望答案 bytes 的严格前缀",
            "BYTE_OR_DECODE_ERROR": "greedy 原始 bytes 非法 UTF-8 / 解码含 U+FFFD / 生成非 EOS 特殊 token(256/257)",
            "REPETITION": "异常重复：同字节连续>=4 或 2–8 字节片段连续重复>=3 次",
            "CROSS_FACT_COLLISION": "非空规范化输出与另一事实的完整期望答案相同，或与同 run/seed/checkpoint 下另一事实的 greedy 输出相同（分别记录同模板/任意模板）",
            "OTHER": "以上均不符合（含空输出、非严格前缀的缺字节子序列）",
            "supplemental_flags": {"SUBSEQUENCE_PARTIAL": "规范化输出是规范化期望的真子序列（可能缺中间字节，如 3作日 vs 3个工作日）；不改变六类 primary 标签"},
            "multi_label": True,
        },
        "decision_branch_rules": {
            "RAW_BYTES_VS_DECODE_AUDIT": "存在 BYTE_OR_DECODE_ERROR，或 raw bytes 正常但解码文本异常",
            "PRIORITIZE_ANSWER_GENERATION_EOS_DECODING_OUTPUT_SPAN": "greedy 错误中 TF_LOW 占比>=0.50 且 (TRUNCATED_ANSWER 或 SUBSEQUENCE_PARTIAL) 占比>=0.50",
            "PRIORITIZE_TRAINING_OBJECTIVE_AND_ID_VALUE_BINDING": "greedy 错误中 TF_HIGH 占比>=0.50 且存在稳定完整错值输出（同一事实 3 个独立模板规范化输出相同且不是正确答案）",
            "PRIORITIZE_FACT_COMPETITION_LABEL_COLLISION_CONDITIONING": "greedy 错误中 TF_LOW 占比>=0.50 且存在 CROSS_FACT_COLLISION（命中另一事实完整答案值或稳定同串）",
            "INSPECT_LATE_TRAINING_COMPETITION_PARAMETER_DRIFT": "同一 fact×seed×模板从 step200 到 step600 greedy exact 下降，或 teacher-forced mean loss 上升>=0.5 nats",
            "IF_NONE": "FURTHER_OBSERVABILITY_NEEDED_NO_SINGLE_BRANCH_RESOLVED",
        },
    }


def has_abnormal_repetition(raw: bytes) -> bool:
    if not raw:
        return False
    run = 1
    for i in range(1, len(raw)):
        run = run + 1 if raw[i] == raw[i - 1] else 1
        if run >= 4:
            return True
    n = len(raw)
    for width in range(2, min(8, n // 3) + 1):
        for start in range(0, n - 3 * width + 1):
            unit = raw[start:start + width]
            if unit * 3 in raw[start:start + 3 * width]:
                return True
    return False


def is_proper_subsequence(a: str, b: str) -> bool:
    if not a or len(a) >= len(b):
        return False
    it = iter(b)
    return all(ch in it for ch in a)


def first_mismatch(a: bytes, b: bytes):
    m = min(len(a), len(b))
    for i in range(m):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else m


def greedy_raw(model, tok: ByteTokenizer, prompt: str, max_new_tokens: int = 64):
    model.eval()
    ids_in = tok.encode(prompt + "\n答：")
    out = list(ids_in)
    generated = []
    eos = False
    hit_max = False
    with torch.no_grad():
        for i in range(max_new_tokens):
            x = torch.tensor([out[-model.cfg.max_seq_len:]], dtype=torch.long)
            logits, _ = model(x)
            nxt = int(torch.argmax(logits[0, -1]).item())
            if nxt == EOS_ID:
                eos = True
                break
            out.append(nxt)
            generated.append(nxt)
            if i == max_new_tokens - 1:
                hit_max = True
    raw_bytes = bytes(i for i in generated if 0 <= i < 256)
    special_non_eos = [i for i in generated if i >= 256 and i != EOS_ID]
    try:
        decoded = raw_bytes.decode("utf-8")
        utf8_valid = True
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("utf-8", errors="replace")
        utf8_valid = False
    return {"generated_ids": generated, "raw_bytes": list(raw_bytes), "raw_hex": raw_bytes.hex(),
            "decoded_text": decoded, "eos_emitted": eos, "hit_max_new": hit_max,
            "special_non_eos_ids": special_non_eos, "utf8_valid": utf8_valid,
            "contains_replacement": "\ufffd" in decoded}


def teacher_forced(model, tok: ByteTokenizer, prompt: str, expected: str):
    model.eval()
    prompt_ids = tok.encode(prompt + "\n答：")
    ans_bytes = list(expected.encode("utf-8"))
    answer_ids = ans_bytes + [EOS_ID]
    ids = prompt_ids + answer_ids
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    with torch.no_grad():
        logits, _ = model(x)
    # logits[j] predicts ids[j+1]；答案目标从 ids[P] 开始，对应 logits[P-1]
    P = len(prompt_ids)
    A = len(answer_ids)
    lg = logits[0, P - 1:P - 1 + A]  # [A, V]
    targets = torch.tensor(answer_ids, dtype=torch.long)
    logp = F.log_softmax(lg, dim=-1)
    losses = -logp[torch.arange(A), targets]
    preds = torch.argmax(lg, dim=-1)
    probs = torch.exp(logp[torch.arange(A), targets])
    per_pos = []
    for i in range(A):
        tid = int(targets[i].item())
        is_eos = tid == EOS_ID
        per_pos.append({"position": i, "target_token_id": tid, "target_hex": "" if is_eos else f"{tid:02x}",
                        "is_eos": is_eos, "pred_token_id": int(preds[i].item()),
                        "pred_hex": "" if int(preds[i].item()) == EOS_ID else f"{int(preds[i].item()):02x}",
                        "top1_correct": bool(int(preds[i].item()) == tid),
                        "prob": round(float(probs[i].item()), 6), "ce_loss": round(float(losses[i].item()), 6)})
    eos_idx = A - 1
    max_idx = int(torch.argmax(losses).item())
    return {
        "prompt_tokens": P, "answer_token_count": A, "answer_byte_count": len(ans_bytes),
        "answer_eos_index": eos_idx, "prompt_loss_excluded": True,
        "mean_answer_loss_all_tokens": round(float(losses.mean().item()), 6),
        "mean_answer_loss_bytes_only": round(float(losses[:eos_idx].mean().item()), 6) if eos_idx > 0 else None,
        "eos_loss": round(float(losses[eos_idx].item()), 6),
        "sum_answer_loss_all_tokens": round(float(losses.sum().item()), 6),
        "max_position_loss": round(float(losses[max_idx].item()), 6),
        "max_position_index": max_idx,
        "positions_with_loss_ge_1": int((losses >= 1.0).sum().item()),
        "answer_top1_accuracy": round(float((preds == targets).float().mean().item()), 4),
        "answer_top1_correct_count": int((preds == targets).sum().item()),
        "per_position": per_pos,
    }


def classify_row(row, other_expected_values, same_template_outputs, any_template_outputs):
    """返回多标签分类与碰撞列表；分类规则见预注册。"""
    raw_b = bytes(row["greedy"]["raw_bytes"])
    decoded = row["greedy"]["decoded_text"]
    exp_b = bytes(row["expected_utf8_bytes"])
    n_out = norm(decoded)
    exp_norm = norm(row["expected_text"])
    exact = n_out == exp_norm
    labels = set()
    matching_expected_facts = []
    if n_out:
        for fid, vals in other_expected_values.items():
            if fid != row["fact_id"] and n_out in vals:
                matching_expected_facts.append(fid)
    same_greedy_facts = sorted({fid for fid, outs in same_template_outputs.items()
                                if fid != row["fact_id"] and n_out and n_out in outs})
    any_greedy_facts = sorted({fid for fid, outs in any_template_outputs.items()
                               if fid != row["fact_id"] and n_out and n_out in outs})
    collision = bool(matching_expected_facts or same_greedy_facts or any_greedy_facts)
    strict_prefix = bool(raw_b) and len(raw_b) < len(exp_b) and exp_b.startswith(raw_b)
    subseq_partial = (not exact) and is_proper_subsequence(n_out, exp_norm)
    repetition = has_abnormal_repetition(raw_b)
    decode_err = (not row["greedy"]["utf8_valid"]) or row["greedy"]["contains_replacement"] or bool(row["greedy"]["special_non_eos_ids"])
    if not exact:
        if decode_err:
            labels.add("BYTE_OR_DECODE_ERROR")
        if strict_prefix:
            labels.add("TRUNCATED_ANSWER")
        if repetition:
            labels.add("REPETITION")
        if collision:
            labels.add("CROSS_FACT_COLLISION")
        if matching_expected_facts:
            labels.add("WRONG_VALUE")
        if not labels:
            if subseq_partial:
                labels.add("OTHER")
            elif decoded:
                labels.add("WRONG_VALUE")
            else:
                labels.add("OTHER")
    row["classification"] = {
        "exact_normalized": exact,
        "exact_bytes": raw_b == exp_b,
        "labels": sorted(labels),
        "strict_prefix": strict_prefix,
        "subsequence_partial": subseq_partial,
        "repetition": repetition,
        "byte_or_decode_error": decode_err,
        "collision": collision,
        "matching_expected_value_facts": sorted(matching_expected_facts),
        "same_greedy_other_facts_same_template": same_greedy_facts,
        "same_greedy_other_facts_any_template": any_greedy_facts,
    }
    return row


def tf_bucket(tf):
    if tf["mean_answer_loss_all_tokens"] <= 0.50 and tf["answer_top1_accuracy"] >= 0.90:
        return "TF_LOW"
    if tf["mean_answer_loss_all_tokens"] >= 1.50 or tf["answer_top1_accuracy"] <= 0.50:
        return "TF_HIGH"
    return "TF_MIDDLE"


def eval_state(model, tok, items, split, seed, tag, step):
    rows = []
    for it in items:
        g = greedy_raw(model, tok, it["prompt"])
        tf = teacher_forced(model, tok, it["prompt"], it["expected"])
        first_mismatch_idx = first_mismatch(bytes(g["raw_bytes"]), it["expected"].encode("utf-8"))
        per_pos = tf["per_position"]
        if first_mismatch_idx is not None and first_mismatch_idx < tf["answer_byte_count"]:
            branch_pos = per_pos[first_mismatch_idx]
            ce_at_first_mismatch = branch_pos["ce_loss"]
            pred_at_first_mismatch = branch_pos["pred_token_id"]
        else:
            ce_at_first_mismatch = None
            pred_at_first_mismatch = None
        row = {
            "tag": tag, "seed": seed, "step": step, "split": split,
            "item_id": it["id"], "fact_id": it["fact_id"], "template": it["template"],
            "prompt": it["prompt"], "expected_text": it["expected"],
            "expected_utf8_bytes": list(it["expected"].encode("utf-8")),
            "expected_utf8_hex": it["expected"].encode("utf-8").hex(),
            "greedy": g, "teacher_forced": tf,
            "first_mismatch_byte_index": first_mismatch_idx,
            "ce_at_first_mismatch_byte": ce_at_first_mismatch,
            "pred_token_at_first_mismatch": pred_at_first_mismatch,
            "tf_bucket": tf_bucket(tf),
        }
        rows.append(row)
    # 碰撞分类需要同时看全部事实与模板
    by_fact_template = defaultdict(set)
    by_fact_any = defaultdict(set)
    for row in rows:
        n_out = norm(row["greedy"]["decoded_text"])
        if n_out:
            by_fact_template[(row["template"], row["fact_id"])].add(n_out)
            by_fact_any[row["fact_id"]].add(n_out)
    other_expected_values = {}
    slots_items = items
    # 从 items 恢复 8 条事实的完整正确答案集合
    fact_vals = defaultdict(set)
    for it in items:
        fact_vals[it["fact_id"]].add(norm(it["expected"]))
    for row in rows:
        t = row["template"]
        same_t = {fid: by_fact_template[(t, fid)] for fid in fact_vals}
        any_t = {fid: by_fact_any[fid] for fid in fact_vals}
        classify_row(row, fact_vals, same_t, any_t)
    return rows


def reconstruct_checkpoints(v01_report):
    """按 v0.1 完全相同的初始化/数据/RNG 重放训练；取 step 200/600 state_dict 并校验计数一致。"""
    tok = ByteTokenizer()
    out = []
    for seed in SEEDS:
        for tag, slots in (("original", make_slots(None)), ("permuted", make_slots(seed))):
            train_items, test_items = make_items(slots)
            # 逐字复刻 l1_fact_binding.train_one 的训练路径（不调用额外随机操作）
            torch.set_num_threads(1)
            model = make_model(CONFIGS[MODEL_CONFIG], seed)
            assert count_parameters(model) == 149184
            torch.manual_seed(seed + 100)
            rng = random.Random(seed + 100)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
            cache = {}
            state_at = {}
            for step in range(1, STEPS + 1):
                opt.zero_grad(set_to_none=True)
                for _ in range(BATCH):
                    it = train_items[rng.randrange(len(train_items))]
                    key = (it["prompt"], it["expected"])
                    if key not in cache:
                        cache[key] = encode_padded(it["prompt"], it["expected"], tok, TRAIN_SEQ_LEN)
                    x, y = cache[key]
                    _, loss = model(x[:, :-1], y[:, 1:])
                    (loss / BATCH).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step in CKPT_STEPS:
                    state_at[step] = copy.deepcopy(model.state_dict())
            # 用 v0.1 report 的 checkpoint 计数校验重建状态
            vrun = next(r for r in v01_report["runs"] if r["tag"] == tag and r["seed"] == seed)
            for step in CKPT_STEPS:
                ck = vrun["checkpoints"][str(step)]
                model.load_state_dict(state_at[step])
                train_rows = eval_state_counts_only(model, tok, train_items)
                held_rows = eval_state_counts_only(model, tok, test_items)
                ok = (train_rows == ck["train_passed"] and held_rows == ck["heldout_passed"])
                if not ok:
                    raise RuntimeError(f"reconstructed checkpoint mismatch {tag} seed{seed} step{step}: "
                                       f"got {train_rows}/{held_rows}, expected {ck['train_passed']}/{ck['heldout_passed']}")
                path = CKPT_DIR / f"{tag}_seed{seed}_step{step}.pt"
                torch.save({"tag": tag, "seed": seed, "step": step, "params": 149184,
                            "state_dict": state_at[step],
                            "verified_against_v01": True,
                            "v01_checkpoint_counts": {"train_passed": train_rows, "heldout_passed": held_rows}},
                           path)
                out.append({"tag": tag, "seed": seed, "step": step, "train_passed": train_rows,
                            "heldout_passed": held_rows, "path": str(path.relative_to(ROOT)),
                            "verified_against_v01": True})
            print(f"reconstructed+verified {tag} seed{seed} steps {CKPT_STEPS}", flush=True)
    return out


def eval_state_counts_only(model, tok, items):
    model.eval()
    n = 0
    for it in items:
        g = greedy_raw(model, tok, it["prompt"])
        if norm(g["decoded_text"]) == norm(it["expected"]):
            n += 1
    return n


def summarize(rows):
    out = {}
    for tag in ("original", "permuted"):
        out[tag] = {}
        for step in CKPT_STEPS:
            rs = [r for r in rows if r["tag"] == tag and r["step"] == step]
            for split in ("train", "heldout"):
                sub = [r for r in rs if r["split"] == split]
                exact = sum(r["classification"]["exact_normalized"] for r in sub)
                errs = [r for r in sub if not r["classification"]["exact_normalized"]]
                buckets = Counter(r["tf_bucket"] for r in sub)
                ebuckets = Counter(r["tf_bucket"] for r in errs)
                labels = Counter(l for r in sub for l in r["classification"]["labels"])
                supp = {"subsequence_partial": sum(r["classification"]["subsequence_partial"] for r in sub),
                        "strict_prefix": sum(r["classification"]["strict_prefix"] for r in sub),
                        "repetition": sum(r["classification"]["repetition"] for r in sub),
                        "byte_or_decode_error": sum(r["classification"]["byte_or_decode_error"] for r in sub),
                        "collision": sum(r["classification"]["collision"] for r in sub)}
                partial_or_trunc = sum(1 for r in errs if r["classification"]["strict_prefix"] or r["classification"]["subsequence_partial"])
                out[tag][f"step{step}_{split}"] = {
                    "n": len(sub), "exact": exact, "exact_rate": round(exact / len(sub), 4),
                    "errors": len(errs),
                    "tf_buckets_all": dict(buckets), "tf_buckets_errors": dict(ebuckets),
                    "tf_low_fraction_errors": round(ebuckets.get("TF_LOW", 0) / max(1, len(errs)), 4),
                    "tf_high_fraction_errors": round(ebuckets.get("TF_HIGH", 0) / max(1, len(errs)), 4),
                    "partial_or_truncated_error_count": partial_or_trunc,
                    "partial_or_truncated_fraction_errors": round(partial_or_trunc / max(1, len(errs)), 4),
                    "mean_answer_loss_all_tokens": round(sum(r["teacher_forced"]["mean_answer_loss_all_tokens"] for r in sub) / len(sub), 4),
                    "mean_answer_top1_accuracy": round(sum(r["teacher_forced"]["answer_top1_accuracy"] for r in sub) / len(sub), 4),
                    "classification_counts": dict(labels), "supplemental_counts": supp,
                    "collision_breakdown_all_rows": {
                        "matching_other_expected_value_facts": sum(bool(r["classification"]["matching_expected_value_facts"]) for r in sub),
                        "same_greedy_output_same_template": sum(bool(r["classification"]["same_greedy_other_facts_same_template"]) for r in sub),
                        "same_greedy_output_any_template": sum(bool(r["classification"]["same_greedy_other_facts_any_template"]) for r in sub),
                        "any_collision": sum(r["classification"]["collision"] for r in sub),
                    },
                    "decode_error_breakdown": {
                        "utf8_invalid": sum(not r["greedy"]["utf8_valid"] for r in sub),
                        "contains_replacement": sum(r["greedy"]["contains_replacement"] for r in sub),
                        "special_non_eos": sum(bool(r["greedy"]["special_non_eos_ids"]) for r in sub),
                        "eos_emitted": sum(r["greedy"]["eos_emitted"] for r in sub),
                        "hit_max_new": sum(r["greedy"]["hit_max_new"] for r in sub),
                    },
                    "teacher_forced_localization_errors": {
                        "median_mean_answer_loss": round(sorted(r["teacher_forced"]["mean_answer_loss_all_tokens"] for r in errs)[len(errs)//2], 4) if errs else None,
                        "median_max_position_loss": round(sorted(r["teacher_forced"]["max_position_loss"] for r in errs)[len(errs)//2], 4) if errs else None,
                        "max_loss_at_first_mismatch": sum(r["first_mismatch_byte_index"] is not None and r["teacher_forced"]["max_position_index"] == r["first_mismatch_byte_index"] for r in errs),
                        "max_loss_within_1_of_first_mismatch": sum(r["first_mismatch_byte_index"] is not None and abs(r["teacher_forced"]["max_position_index"] - r["first_mismatch_byte_index"]) <= 1 for r in errs),
                        "max_loss_within_2_of_first_mismatch": sum(r["first_mismatch_byte_index"] is not None and abs(r["teacher_forced"]["max_position_index"] - r["first_mismatch_byte_index"]) <= 2 for r in errs),
                    },
                }
    return out


def main():
    t0 = time.time()
    prereg = pre_registration()
    PREREG.write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    v01 = json.loads(V01_REPORT.read_text(encoding="utf-8"))
    tok = ByteTokenizer()
    reconstructed = reconstruct_checkpoints(v01)

    all_rows = []
    for seed in SEEDS:
        for tag in ("original", "permuted"):
            slots = make_slots(None) if tag == "original" else make_slots(seed)
            train_items, test_items = make_items(slots)
            model = make_model(CONFIGS[MODEL_CONFIG], seed)
            for step in CKPT_STEPS:
                ckpt_path = CKPT_DIR / f"{tag}_seed{seed}_step{step}.pt"
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model.load_state_dict(payload["state_dict"])
                model.eval()
                rows_tr = eval_state(model, tok, train_items, "train", seed, tag, step)
                rows_te = eval_state(model, tok, test_items, "heldout", seed, tag, step)
                all_rows.extend(rows_tr + rows_te)
                ex_tr = sum(r["classification"]["exact_normalized"] for r in rows_tr)
                ex_te = sum(r["classification"]["exact_normalized"] for r in rows_te)
                print(f"diagnose {tag} seed{seed} step{step}: exact train {ex_tr}/16 heldout {ex_te}/24", flush=True)

    summary = summarize(all_rows)
    # 逐事实三模板稳定性（heldout）：同一事实的 3 条模板输出规范化相同且非 exact
    stable_wrong = []
    for tag in ("original", "permuted"):
        for step in CKPT_STEPS:
            for seed in SEEDS:
                for fid in [f["id"] for f in FACTS]:
                    rs = [r for r in all_rows if r["tag"] == tag and r["step"] == step and r["split"] == "heldout"
                          and r["seed"] == seed and r["fact_id"] == fid]
                    outs = [norm(r["greedy"]["decoded_text"]) for r in rs]
                    if len(set(outs)) == 1 and not all(r["classification"]["exact_normalized"] for r in rs):
                        out = next(iter(set(outs)))
                        stable_wrong.append({"tag": tag, "step": step, "seed": seed, "fact_id": fid,
                                             "stable_output": out,
                                             "is_other_fact_expected_value": bool(out and out in {
                                                 norm(x["value"]) for x in FACTS if x["id"] != fid}),
                                             "same_template_collision": any(r["classification"]["collision"] for r in rs)})
    # 200→600 变化（heldout，按 fact×seed×模板配对）
    late = []
    for tag in ("original", "permuted"):
        for seed in SEEDS:
            for fid in [f["id"] for f in FACTS]:
                for tmpl in ("heldout0", "heldout1", "heldout2"):
                    r200 = next(r for r in all_rows if r["tag"] == tag and r["step"] == 200 and r["seed"] == seed
                                and r["split"] == "heldout" and r["fact_id"] == fid and r["template"] == tmpl)
                    r600 = next(r for r in all_rows if r["tag"] == tag and r["step"] == 600 and r["seed"] == seed
                                and r["split"] == "heldout" and r["fact_id"] == fid and r["template"] == tmpl)
                    ex200 = r200["classification"]["exact_normalized"]
                    ex600 = r600["classification"]["exact_normalized"]
                    dl = r600["teacher_forced"]["mean_answer_loss_all_tokens"] - r200["teacher_forced"]["mean_answer_loss_all_tokens"]
                    if (ex200 and not ex600) or dl >= 0.5:
                        late.append({"tag": tag, "seed": seed, "fact_id": fid, "template": tmpl,
                                     "exact_200": ex200, "exact_600": ex600,
                                     "tf_loss_200": r200["teacher_forced"]["mean_answer_loss_all_tokens"],
                                     "tf_loss_600": r600["teacher_forced"]["mean_answer_loss_all_tokens"],
                                     "tf_loss_delta": round(dl, 4)})

    # 诊断分支（预注册规则；只作方向建议，不替代原始数字）
    flags = []
    decode_any = sum(v["supplemental_counts"]["byte_or_decode_error"] for tag in summary.values() for v in tag.values())
    if decode_any > 0:
        flags.append("RAW_BYTES_VS_DECODE_AUDIT")
    for tag, d in summary.items():
        for k in ("step200_heldout", "step600_heldout"):
            s = d[k]
            if s["tf_low_fraction_errors"] >= 0.50 and s["partial_or_truncated_fraction_errors"] >= 0.50 and s["errors"] > 0:
                flags.append("PRIORITIZE_ANSWER_GENERATION_EOS_DECODING_OUTPUT_SPAN")
            if s["tf_high_fraction_errors"] >= 0.50 and any(x["tag"] == tag and x["step"] == int(k[4:7]) and
                                                              x["same_template_collision"] is not None for x in stable_wrong):
                flags.append("PRIORITIZE_TRAINING_OBJECTIVE_AND_ID_VALUE_BINDING")
            if s["tf_low_fraction_errors"] >= 0.50 and s["supplemental_counts"]["collision"] > 0:
                flags.append("PRIORITIZE_FACT_COMPETITION_LABEL_COLLISION_CONDITIONING")
    if late:
        flags.append("INSPECT_LATE_TRAINING_COMPETITION_PARAMETER_DRIFT")
    flags = sorted(set(flags))
    if not flags:
        flags = ["FURTHER_OBSERVABILITY_NEEDED_NO_SINGLE_BRANCH_RESOLVED"]
    # 200→600 全量配对变化（含 exact 得/失与 loss 变化）
    late_breakdown = {}
    for tag in ("original", "permuted"):
        seq = []
        for seed in SEEDS:
            for fid in [f["id"] for f in FACTS]:
                for tmpl in ("heldout0", "heldout1", "heldout2"):
                    r200 = next(r for r in all_rows if r["tag"] == tag and r["step"] == 200 and r["seed"] == seed
                                and r["split"] == "heldout" and r["fact_id"] == fid and r["template"] == tmpl)
                    r600 = next(r for r in all_rows if r["tag"] == tag and r["step"] == 600 and r["seed"] == seed
                                and r["split"] == "heldout" and r["fact_id"] == fid and r["template"] == tmpl)
                    ex200 = r200["classification"]["exact_normalized"]; ex600 = r600["classification"]["exact_normalized"]
                    dloss = r600["teacher_forced"]["mean_answer_loss_all_tokens"] - r200["teacher_forced"]["mean_answer_loss_all_tokens"]
                    seq.append((ex200, ex600, dloss))
        late_breakdown[tag] = {
            "pairs": len(seq),
            "exact_lost": sum(a and not b for a, b, _ in seq),
            "exact_gained": sum((not a) and b for a, b, _ in seq),
            "both_exact": sum(a and b for a, b, _ in seq),
            "neither_exact": sum((not a) and (not b) for a, b, _ in seq),
            "loss_delta_ge_0_5": sum(d >= 0.5 for _, _, d in seq),
            "loss_delta_median": round(sorted(d for _, _, d in seq)[len(seq)//2], 4),
        }
    branch_report = {
        "flags": flags,
        "decode_error_total_rows": decode_any,
        "late_degradation_pairs": len(late),
        "late_examples_first10": late[:10],
        "late_change_breakdown": late_breakdown,
        "note": "flags 只按运行前预注册阈值生成；多个分支可并列，不等同于认知结论。逐位置 CE 的 localized branch 统计是额外行为证据，不把 teacher-forced 低均值当作可迁移表示证明。",
    }
    report = {
        "version": "l1_generation_diagnostic_v0.1",
        "status": "BEHAVIORAL_DIAGNOSTIC_COMPLETE",
        "preregistration_file": str(PREREG.relative_to(ROOT)),
        "design": prereg,
        "checkpoint_reconstruction_and_verification": reconstructed,
        "summary": summary,
        "stable_wrong_outputs": stable_wrong,
        "late_200_to_600_changes": late,
        "late_change_breakdown": late_breakdown,
        "diagnostic_branches": branch_report,
        "rows": all_rows,
        "total_elapsed_seconds": round(time.time() - t0, 2),
        "process_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", REPORT, "flags", flags, flush=True)
    return report


if __name__ == "__main__":
    main()
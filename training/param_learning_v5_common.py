"""v0.5 共用：固定预算训练、结构化/普通答案统一语义评分、事实读取/冲突探针与临时库一致性。

v0.5 核心对照：
- Q_plain_qa：自然问法 -> 普通答案（与 v0.4-B G1 同一组 31 个问法/语义）
- S_structured_fact：同一组自然问法 -> 结构化事实记录（字段/值/版/状态；条件=判断；版本=差值）
两者的输入题面逐字相同；只有目标输出形式不同。所有训练/测试均 CPU-only。
"""
from __future__ import annotations

import json, random, re, tempfile, time
from collections import Counter
from pathlib import Path
import torch

from training.param_learning_v3 import (
    OLD_INIT, NEW_POOL, NOISE, OLD_REPLAY, CONFIGS, PROBES_FILE as V3_PROBES_FILE,
    build_memory, make_model, score_probe, norm, count_parameters,
)
from training.param_learning_v4_common import strict_fact_match
from training.tokenizer import ByteTokenizer, EOS_ID

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "data/param_learning_v0.5"
TRAIN_SEQ_LEN = 128   # v0.5 训练样本最长 126 bytes（含 EOS）；固定 padding
BATCH = 4
LR = 3e-3
BASE_STEPS = {"149k": 480, "694k": 700}
ARM_STEPS = 800
GEN_MAX_NEW = 96

CURRENT_FACTS = [
    ("F1", "退货申请期限是多少天？", "10天"),
    ("F2", "退货审核时效是多久？", "3个工作日"),
    ("F3", "退款到账周期是多久？", "5个工作日"),
    ("F4", "发票补开期限是几天？", "30天"),
    ("F5", "会员积分有效期是多久？", "1年"),
    ("F6", "保修起始日是哪天？", "签收日"),
    ("N1", "换货办理期限是几天？", "15天"),
    ("N2", "客服服务时间是几点？", "9点至18点"),
]
OLD_RETENTION = [(fid, q, a) for fid, q, a, _ in OLD_INIT[1:]]  # F2-F6，F1 v1 已过时
CONDITION_LABELS = {"在期限内", "超过", "在服务时间内", "不在服务时间内", "已失效"}


def encode_padded(prompt: str, answer: str, tok: ByteTokenizer, seq_len: int = TRAIN_SEQ_LEN):
    p = tok.encode(prompt + "\n答：")
    a = tok.encode(answer) + [EOS_ID]
    ids = p + a
    labels = ([-100] * len(p)) + a
    assert len(ids) <= seq_len, (len(ids), prompt, answer)
    pad = seq_len - len(ids)
    return torch.tensor([ids + [0] * pad]), torch.tensor([labels + [-100] * pad])


def train_stage(model, draw_fn, steps: int, seed: int, tok: ByteTokenizer, lr: float = LR,
                seq_len: int = TRAIN_SEQ_LEN, desc: str = ""):
    """固定 steps × BATCH × seq_len 的 processed-token 预算；draw_fn(rng)->(prompt,answer,group)。"""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    cache = {}
    counts = Counter()
    losses = []
    proc = 0
    sup = 0
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(BATCH):
            q, a, group = draw_fn(rng)
            counts[group] += 1
            key = (q, a)
            if key not in cache:
                cache[key] = encode_padded(q, a, tok, seq_len)
            x, y = cache[key]
            _, loss = model(x[:, :-1], y[:, 1:])
            (loss / BATCH).backward()
            step_loss += float(loss.detach()) / BATCH
            sup += int((y[0] != -100).sum().item())
            proc += seq_len
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_loss)
    model.eval()
    total = sum(counts.values())
    return {
        "stage": desc, "steps": steps, "batch": BATCH, "seq_len": seq_len,
        "processed_tokens": proc, "supervised_answer_tokens": sup,
        "loss": round(sum(losses[-20:]) / 20, 4), "draw_counts": dict(counts),
        "draw_share_pct": {k: round(v / total * 100, 2) for k, v in counts.items()},
    }


@torch.no_grad()
def gen(model, tok: ByteTokenizer, prompt: str, max_new_tokens: int = GEN_MAX_NEW) -> str:
    model.eval()
    ids = tok.encode(prompt + "\n答：")
    out = model.generate(torch.tensor([ids]), max_new_tokens=max_new_tokens, eos_id=EOS_ID)
    return tok.decode(out[0, len(ids):].tolist())


def parse_slots(raw: str) -> dict:
    """解析 S 结构化输出中的 `键=值`；用中文/英文分号、逗号、换行分隔。"""
    text = norm(raw)
    slots = {}
    for part in re.split(r"[；;，,\n]+", text):
        if "=" in part:
            k, v = part.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k and v:
                slots[k] = v
    return slots


def _condition_candidate(probe: dict, raw: str, slots: dict) -> str:
    exp = norm(probe.get("expected", ""))
    out = norm(raw)
    if slots:
        if exp == "已失效":
            return slots.get("状态", out)
        if exp in ("在期限内", "超过", "在服务时间内", "不在服务时间内"):
            return slots.get("判断", out)
    return out


def score_probe_v5(probe: dict, raw: str) -> bool:
    """语义评分：接受普通答案或结构化字段值；条件/否定类必须精确且排除反向标签。"""
    out = norm(raw)
    if not out or "\ufffd" in out:
        return False
    exp = norm(probe.get("expected", ""))
    slots = parse_slots(raw)
    if exp in CONDITION_LABELS:
        cand = _condition_candidate(probe, raw, slots)
        # 条件/旧状态必须精确命中候选，不能靠包含关系混淆正负条件
        return cand == exp
    # 其他答案：先用冻结 v0.3 严格评分器；再对结构化槽值逐项评分（数字边界/多特征词表仍生效）
    if score_probe(probe, raw):
        return True
    if slots:
        for v in slots.values():
            if score_probe(probe, v):
                return True
    return False


def v5_fact_match(raw: str, expected: str) -> bool:
    return score_probe_v5({"id": "v5_fact_check", "expected": expected, "rubric_keywords": None}, raw)


def classify_output_v5(raw: str, passed: bool, expected: str) -> str:
    out = norm(raw)
    if passed:
        return "correct"
    if not out:
        return "empty"
    if "\ufffd" in out:
        return "invalid_chars"
    exp = norm(expected)
    # 出现数字但不等/越界，归为 wrong_value；其余归为 other（含复述、编造、碎片）
    if re.search(r"\d", out) or any(x in out for x in CONDITION_LABELS):
        return "wrong_value"
    return "other"


def eval_items_v5(model, tok: ByteTokenizer, items, seen_map=None):
    rows = []
    passed = 0
    tax = Counter()
    structured_n = 0
    exact_target_n = 0
    for it in items:
        prompt = it["prompt"]
        raw = gen(model, tok, prompt)
        ok = score_probe_v5(it, raw)
        cat = classify_output_v5(raw, ok, it["expected"])
        slots = parse_slots(raw)
        structured = bool(slots)
        structured_n += int(structured)
        target = it.get("target_for_eval")
        exact_target = None if target is None else (norm(raw) == norm(target))
        if exact_target is not None:
            exact_target_n += int(exact_target)
        passed += int(ok)
        tax[cat] += 1
        rows.append({
            "id": it["id"], "kind": it.get("family", it.get("kind", it.get("type"))),
            "fact_id": it.get("fact_id"), "prompt": prompt, "expected": it["expected"],
            "raw_output": raw, "passed": ok, "failure_type": cat,
            "structured_format": structured, "exact_target_match": exact_target,
            "slots": slots,
        })
    n = len(rows)
    return {
        "passed": passed, "total": n, "accuracy": round(passed / n, 4) if n else None,
        "failure_taxonomy": dict(tax),
        "structured_format_count": structured_n,
        "structured_format_rate": round(structured_n / n, 4) if n else None,
        "exact_target_count": exact_target_n if any(r.get("exact_target_match") is not None for r in rows) else None,
        "exact_target_rate": (round(exact_target_n / sum(1 for r in rows if r.get("exact_target_match") is not None), 4)
                              if any(r.get("exact_target_match") is not None for r in rows) else None),
        "rows": rows,
    }


def split_eval(eval_dict):
    by = {}
    for r in eval_dict["rows"]:
        by.setdefault(r["kind"], []).append(r)
    out = {}
    for k, rows in by.items():
        passed = sum(1 for r in rows if r["passed"])
        tax = Counter(r["failure_type"] for r in rows)
        struct_n = sum(1 for r in rows if r.get("structured_format"))
        out[k] = {
            "passed": passed, "total": len(rows),
            "accuracy": round(passed / len(rows), 4) if rows else None,
            "failure_taxonomy": dict(tax),
            "structured_format_count": struct_n,
            "structured_format_rate": round(struct_n / len(rows), 4) if rows else None,
            "rows": rows,
        }
    return out


def save_ckpt(model, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": model.cfg.__dict__, "model_state": model.state_dict(), "meta": meta}, path)


def memory_consistency_v5(final_f1_raw: str, rollback_f1_raw: str):
    """独立临时库修订 F1 v1→v2；与主评分器同口径的严格 v5 判定；不碰真实库。"""
    with tempfile.TemporaryDirectory() as td:
        mem, reader, nodes = build_memory(Path(td))
        ev2 = mem.nodes.add_evidence("DOCUMENT", "policy://F1/v2", excerpt="F1 v2 = 10天", license="internal")
        mem.nodes.revise(nodes["F1"].id, {"content": "退货申请期限为 10 天"}, "政策修订 v1→v2", evidence_ids=[ev2.id], actor="user")
        mem.nodes.validate(nodes["F1"].id, actor="user")
        mem_f1 = reader.answer("退货申请期限是多少天？")
        hist = reader.revision_history(nodes["F1"].id)["revisions"]
        old_trace = any("7天" in norm(json.dumps(h["snapshot"], ensure_ascii=False)) for h in hist)
        conflict = reader.answer("缓存上限是多少")
        adopt = v5_fact_match(final_f1_raw, "10天")
        stale = v5_fact_match(final_f1_raw, "7天") and not adopt
        rb_v1 = v5_fact_match(rollback_f1_raw, "7天")
        return {
            "memory_f1": {"answer": mem_f1["answer"], "version": 2, "status": mem_f1["status"], "old_version_traceable": old_trace},
            "conflict_detection": {"status": conflict["status"], "passed": conflict["status"] == "conflict"},
            "consistency": {
                "old_version_traceable": old_trace, "new_fact_adoption": adopt,
                "stale_fact_leakage": stale, "rollback_restores_state": rb_v1,
                "conflict_detection": conflict["status"] == "conflict",
                "cross_system_disagreement": not adopt,
            },
            "detail": {
                "param_f1_raw": final_f1_raw, "param_rollback_raw": rollback_f1_raw,
                "memory_answer_excerpt": mem_f1["answer"][:160],
            },
        }


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_v3_probes():
    return load_json(V3_PROBES_FILE)["probes"]
"""v0.4 实验共用：定长 padding 训练（严格 token 预算）、生成评估、外部记忆一致性。"""
from __future__ import annotations
import json, random, tempfile, time
from collections import Counter
from pathlib import Path
import torch

from training.param_learning_v3 import (
    OLD_INIT, NEW_POOL, NOISE, OLD_REPLAY, CORRECTION, CONFIGS,
    PROBES_FILE, build_memory, make_model, score_probe, norm,
)
from training.tokenizer import ByteTokenizer, EOS_ID

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "data/param_learning_v0.4"
TRAIN_SEQ_LEN = 104   # 覆盖 v0.4 训练样本最长 95 bytes（含 EOS）；固定 padding
BATCH = 4
LR = 3e-3
BASE_STEPS = {"149k": 480, "694k": 700}
GEN_MAX_NEW = 24


def encode_padded(prompt: str, answer: str, tok: ByteTokenizer, seq_len: int = TRAIN_SEQ_LEN):
    p = tok.encode(prompt + "\n答："); a = tok.encode(answer) + [EOS_ID]
    ids = (p + a); labels = ([-100] * len(p) + a)
    assert len(ids) <= seq_len, (len(ids), prompt)
    pad = seq_len - len(ids)
    return torch.tensor([ids + [0] * pad]), torch.tensor([labels + [-100] * pad])


def train_stage(model, draw_fn, steps: int, seed: int, tok: ByteTokenizer, lr: float = LR,
                seq_len: int = TRAIN_SEQ_LEN, desc: str = ""):
    """固定 steps × BATCH × seq_len 的 processed-token 预算；draw_fn(rng)->(prompt,answer,group)。"""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed); cache = {}; counts = Counter()
    losses = []; proc = 0; sup = 0
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True); step_loss = 0.0
        for _ in range(BATCH):
            q, a, group = draw_fn(rng); counts[group] += 1
            key = (q, a)
            if key not in cache:
                cache[key] = encode_padded(q, a, tok, seq_len)
            x, y = cache[key]
            _, loss = model(x[:, :-1], y[:, 1:])
            (loss / BATCH).backward()
            step_loss += float(loss.detach()) / BATCH
            sup += int((y[0] != -100).sum().item()); proc += seq_len
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(step_loss)
    model.eval()
    total = sum(counts.values())
    return {"stage": desc, "steps": steps, "batch": BATCH, "seq_len": seq_len,
            "processed_tokens": proc, "supervised_answer_tokens": sup,
            "loss": round(sum(losses[-20:]) / 20, 4),
            "draw_counts": dict(counts),
            "draw_share_pct": {k: round(v / total * 100, 2) for k, v in counts.items()}}


@torch.no_grad()
def gen(model, tok: ByteTokenizer, prompt: str, max_new_tokens: int = GEN_MAX_NEW) -> str:
    model.eval(); ids = tok.encode(prompt + "\n答：")
    out = model.generate(torch.tensor([ids]), max_new_tokens=max_new_tokens, eos_id=EOS_ID)
    return tok.decode(out[0, len(ids):].tolist())


def seen_answer_map(samples):
    """samples: [(fact_id,prompt,answer)] -> {norm(answer): set(顶层fact_id)}"""
    m = {}
    for fid, _, ans in samples:
        m.setdefault(norm(ans), set()).add(fid.split("_")[0])
    return m


def classify_output(item, output: str, passed: bool, seen_map) -> str:
    out = norm(output)
    if not out or "\ufffd" in out: return "empty" if not out else "fabricated_or_other"
    if passed: return "correct"
    if out in seen_map:
        own = set(str(item.get("fact_id", "")).replace("+", " ").split())
        return "trained_answer_parroting_off_topic" if (seen_map[out] & own) else "seen_answer_wrong_fact"
    return "fabricated_or_other"


def eval_items(model, tok: ByteTokenizer, items, seen_map):
    rows = []; passed = 0; tax = Counter()
    for it in items:
        prompt = it["prompt"]; raw = gen(model, tok, prompt)
        probe = {"id": it["id"], "expected": it["expected"], "rubric_keywords": it.get("rubric_keywords")}
        ok = score_probe(probe, raw)
        cat = classify_output(it, raw, ok, seen_map)
        passed += int(ok); tax[cat] += 1
        rows.append({"id": it["id"], "kind": it.get("kind", it.get("type")),
                     "fact_id": it.get("fact_id"), "prompt": prompt, "expected": it["expected"],
                     "raw_output": raw, "passed": ok, "failure_type": cat})
    n = len(rows)
    return {"passed": passed, "total": n, "accuracy": round(passed / n, 4) if n else None,
            "failure_taxonomy": dict(tax), "rows": rows}


def split_eval(eval_dict):
    by = {}
    for r in eval_dict["rows"]:
        by.setdefault(r["kind"], []).append(r)
    out = {}
    for k, rows in by.items():
        passed = sum(1 for r in rows if r["passed"])
        tax = Counter(r["failure_type"] for r in rows)
        out[k] = {"passed": passed, "total": len(rows), "accuracy": round(passed / len(rows), 4),
                  "failure_taxonomy": dict(tax), "rows": rows}
    return out


def save_ckpt(model, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": model.cfg.__dict__, "model_state": model.state_dict(), "meta": meta}, path)


def strict_fact_match(raw: str, expected: str) -> bool:
    """与主评测器同口径的单事实判定：拒绝乱码/冗余碎片；数字加边界；未超过不得命中超过。"""
    return score_probe({"id": "fact_consistency_check", "expected": expected, "rubric_keywords": None}, raw)


def refresh_consistency_from_raw(mem: dict, final_raw: str, rollback_raw: str):
    adopt = strict_fact_match(final_raw, "10天")
    stale = strict_fact_match(final_raw, "7天") and not adopt
    rb_v1 = strict_fact_match(rollback_raw, "7天")
    mem["detail"].update({"param_f1_raw": final_raw, "param_rollback_raw": rollback_raw})
    mem["consistency"].update({"new_fact_adoption": adopt, "stale_fact_leakage": stale,
                               "rollback_restores_state": rb_v1, "cross_system_disagreement": not adopt})
    return mem


def memory_consistency(final_f1_raw: str, rollback_f1_raw: str):
    """独立临时库修订 F1 v1→v2，返回六项参数—外部记忆一致性原始观测（不碰真实库）。"""
    with tempfile.TemporaryDirectory() as td:
        mem, reader, nodes = build_memory(Path(td))
        ev2 = mem.nodes.add_evidence("DOCUMENT", "policy://F1/v2", excerpt="F1 v2 = 10天", license="internal")
        mem.nodes.revise(nodes["F1"].id, {"content": "退货申请期限为 10 天"}, "政策修订 v1→v2", evidence_ids=[ev2.id], actor="user")
        mem.nodes.validate(nodes["F1"].id, actor="user")
        mem_f1 = reader.answer("退货申请期限是多少天？")
        hist = reader.revision_history(nodes["F1"].id)["revisions"]
        old_trace = any("7天" in norm(json.dumps(h["snapshot"], ensure_ascii=False)) for h in hist)
        conflict = reader.answer("缓存上限是多少")
        # 严格判定：拒绝乱码（U+FFFD）、数字边界；避免 "1工010天" 这类碎片被算成 10天 吸收
        adopt = strict_fact_match(final_f1_raw, "10天")
        stale = strict_fact_match(final_f1_raw, "7天") and not adopt
        rb_v1 = strict_fact_match(rollback_f1_raw, "7天")
        return {
            "memory_f1": {"answer": mem_f1["answer"], "version": 2, "status": mem_f1["status"], "old_version_traceable": old_trace},
            "conflict_detection": {"status": conflict["status"], "passed": conflict["status"] == "conflict"},
            "consistency": {"old_version_traceable": old_trace, "new_fact_adoption": adopt,
                            "stale_fact_leakage": stale, "rollback_restores_state": rb_v1,
                            "conflict_detection": conflict["status"] == "conflict",
                            "cross_system_disagreement": not adopt},
            "detail": {"param_f1_raw": final_f1_raw, "param_rollback_raw": rollback_f1_raw,
                       "memory_answer_excerpt": mem_f1["answer"][:160]},
        }


def load_probes(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))["probes"]

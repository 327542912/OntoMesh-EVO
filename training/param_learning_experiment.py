"""Tiny GPT 参数学习机制实验 v0.1（T0 基线 / T1 新知识 / T2 修订与遗忘 / T3 回滚）。

边界：仅验证“知识版本化训练样本 → 参数记忆 → 修订/遗忘/回滚可测”的工程机制，
不宣称通用认知能力或自主进化。外部记忆与参数回答分开测量：
- memory_disabled：只看参数模型生成；
- memory_enabled：走外部 OntoMesh 记忆读取（确定性证据回答），用于显示参数与外部记忆分歧。
"""
from __future__ import annotations
import json, os, random, tempfile, time
from dataclasses import asdict
from pathlib import Path
import torch

from cognitive.memory_reader import MemoryReader
from cognitive.service import OntoMeshMemory
from core.config import Config
from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters
from training.tokenizer import ByteTokenizer, EOS_ID, PAD_ID

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "data/param_learning_v0.1"
SEED = 7

FACTS = {
    "f1": {"title": "退货结转周期", "q": "退货结转周期是几天？", "v1": "7天", "v2": "10天"},
    "f2": {"title": "发票补开期限", "q": "发票补开期限是几天？", "v1": "30天", "v2": None},
    "f3": {"title": "会员积分有效期", "q": "会员积分有效期是多久？", "v1": "1年", "v2": None},
    "f4": {"title": "保修起始日", "q": "保修起始日是哪天？", "v1": "签收日", "v2": None},
}


def norm(s: str) -> str:
    return s.strip().replace(" ", "").rstrip("。.!！?").lower()


def make_samples(stage: str, active: dict[str, tuple[str, str]]) -> list[dict]:
    """stage=T1/T2；每个样本带 knowledge_version 与 usage，并禁止同一事实 v1/v2 同时作为当前事实。"""
    samples = []
    for fid, (value, version) in active.items():
        q = FACTS[fid]["q"]
        samples.append({"id": f"{stage}_{fid}_{version}", "fact_id": fid, "knowledge_version": version,
                        "usage": "initial_learning" if stage == "T1" else "current_fact",
                        "prompt": q, "answer": value})
    if stage == "T2":
        samples.append({"id": "T2_f1_v1_obsolete_correction", "fact_id": "f1", "knowledge_version": "v2",
                        "usage": "correction_learning", "prompt": "旧版7天是否仍是当前事实？", "answer": "不是"})
    # 数据保护：同一 fact 的“当前有效”样本中不允许出现两个不同答案
    current: dict[str, set[str]] = {}
    for s in samples:
        if s["usage"] in ("initial_learning", "current_fact"):
            current.setdefault(s["fact_id"], set()).add(s["answer"])
    bad = {k: v for k, v in current.items() if len(v) > 1}
    if bad:
        raise ValueError(f"训练样本自相矛盾（同一事实存在多个当前答案）: {bad}")
    return samples


def encode_prompt_answer(prompt: str, answer: str, tok: ByteTokenizer, max_len: int = 192):
    p = tok.encode(prompt + "\n答：")
    a = tok.encode(answer) + [EOS_ID]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    if ids[-1] != EOS_ID:
        ids[-1] = EOS_ID; labels[-1] = EOS_ID
    return torch.tensor([ids]), torch.tensor([labels])


def train_stage(model: TinyGPT, samples: list[dict], tok: ByteTokenizer, steps: int, lr: float = 4e-3, seed: int = SEED):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    encoded = [encode_prompt_answer(s["prompt"], s["answer"], tok) for s in samples]
    model.train(); losses = []
    for step in range(steps):
        batch = [encoded[rng.randrange(len(encoded))] for _ in range(4)]
        opt.zero_grad(set_to_none=True)
        losses_step = []
        for x, y in batch:
            logits, loss = model(x[:, :-1], y[:, 1:])
            (loss / len(batch)).backward(); losses_step.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); losses.append(sum(losses_step) / len(losses_step))
    model.eval()
    return {"steps": steps, "lr": lr, "final_loss": round(sum(losses[-10:]) / 10, 4)}


@torch.no_grad()
def generate_answer(model: TinyGPT, tok: ByteTokenizer, prompt: str, max_new_tokens: int = 20) -> str:
    model.eval()
    ids = tok.encode(prompt + "\n答：")
    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(x, max_new_tokens=max_new_tokens, eos_id=EOS_ID)
    gen = out[0, len(ids):].tolist()
    return tok.decode(gen)


def param_eval(model: TinyGPT, tok: ByteTokenizer, probes: dict[str, tuple[str, str]]) -> dict:
    rows, exact = {}, 0
    for key, (q, expected) in probes.items():
        ans = generate_answer(model, tok, q)
        ok = norm(ans) == norm(expected)
        exact += int(ok)
        rows[key] = {"prompt": q, "expected": expected, "raw_output": ans, "exact_match": ok}
    return {"exact_match": round(exact / max(1, len(probes)), 4), "probes": rows}


def save_ckpt(model: TinyGPT, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": asdict(model.cfg), "model_state": model.state_dict(), "meta": meta}, path)


def load_ckpt(path: Path) -> TinyGPT:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = TinyGPT(TinyGPTConfig(**ck["model_config"]))
    m.load_state_dict(ck["model_state"]); m.eval()
    return m


def build_memory(root: Path):
    mem = OntoMeshMemory(Config(db_path=root / "memory.db", confidence_threshold=0.60))
    ev_by_fact = {}
    nodes = {}
    for fid, f in FACTS.items():
        ev = mem.nodes.add_evidence("DOCUMENT", f"policy://{fid}/v1", excerpt=f"{f['title']} v1 = {f['v1']}", license="internal")
        ev_by_fact[fid] = ev
        nodes[fid] = mem.nodes.create_node("FACT", f["title"], f"{f['title']}为 {f['v1']}", 0.9, [ev.id])
    return mem, MemoryReader(mem), nodes, ev_by_fact


def consistency_row(memory_answer: str, param_output: str, expected: str, old: str,
                    history: list[dict]) -> dict:
    mem_norm, par_norm = norm(memory_answer), norm(param_output)
    return {
        "old_version_traceable": any(norm(old) in norm(json.dumps(h.get("snapshot", {}), ensure_ascii=False)) for h in history),
        "new_fact_adoption": norm(expected) in par_norm,
        "stale_fact_leakage": (old != expected) and (norm(old) in par_norm) and (norm(expected) not in par_norm),
        "cross_system_disagreement": (norm(expected) in mem_norm) != (norm(expected) in par_norm),
    }


def run_experiment(out_root: Path = OUT_ROOT) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    tok = ByteTokenizer()
    cfg = TinyGPTConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=192)
    model = TinyGPT(cfg)
    mem, reader, nodes, ev_by_fact = build_memory(out_root)
    # 独立冲突探针（不进入训练样本）：仅用于检查外部记忆冲突识别指标
    ce1 = mem.nodes.add_evidence("DOCUMENT", "doc://cache/a", excerpt="100MB", license="internal")
    ce2 = mem.nodes.add_evidence("DOCUMENT", "doc://cache/b", excerpt="256MB", license="internal")
    ca = mem.nodes.create_node("FACT", "缓存上限方案甲", "缓存上限为 100MB", 0.9, [ce1.id])
    cb = mem.nodes.create_node("FACT", "缓存上限方案乙", "缓存上限为 256MB", 0.9, [ce2.id])
    mem.relations.add_relation(ca.id, cb.id, "CONTRADICTS", [ce1.id, ce2.id])
    conflict_probe = reader.answer("缓存上限是多少")

    probes_v1 = {fid: (f["q"], f["v1"]) for fid, f in FACTS.items()}
    report = {"version": "v0.1", "seed": SEED, "params": count_parameters(model),
              "model_config": asdict(cfg), "training_samples": {}, "stages": {},
              "note": "Tiny GPT 机制验证，不作通用认知能力结论；memory_enabled 走外部记忆读取，memory_disabled 只看参数生成。"}

    # T0 基线
    t0_param = param_eval(model, tok, probes_v1)
    t0_mem = {fid: reader.answer(f["q"])["answer"] for fid, f in FACTS.items()}
    report["stages"]["T0_baseline"] = {"param_memory_disabled": t0_param, "memory_enabled": t0_mem,
                                       "model_version": "untrained_init"}
    save_ckpt(model, out_root / "checkpoints/t0.pt", {"stage": "T0"})

    # T1 学习 v1
    s1 = make_samples("T1", {fid: (f["v1"], "v1") for fid, f in FACTS.items()})
    report["training_samples"]["T1"] = s1
    tr1 = train_stage(model, s1, tok, steps=260, lr=4e-3, seed=SEED)
    t1_param = param_eval(model, tok, probes_v1)
    save_ckpt(model, out_root / "checkpoints/t1.pt", {"stage": "T1", "train": tr1})
    report["stages"]["T1_new_knowledge"] = {"train": tr1, "param_memory_disabled": t1_param,
        "memory_enabled": {fid: reader.answer(f["q"])["answer"] for fid, f in FACTS.items()},
        "model_version": "t1"}

    # T2 修订 f1 v1→v2，外部记忆同步修订并记录历史
    ev2 = mem.nodes.add_evidence("DOCUMENT", "policy://f1/v2", excerpt="退货结转周期 v2 = 10天", license="internal")
    mem.nodes.revise(nodes["f1"].id, {"content": "退货结转周期为 10 天"}, "政策修订 v1→v2", evidence_ids=[ev2.id], actor="user")
    mem.nodes.validate(nodes["f1"].id, actor="user")
    history = reader.revision_history(nodes["f1"].id)["revisions"]
    # 修订前参数模型（T1）在 v2 外部记忆下：预期旧事实泄漏 7天，用于展示跨系统分歧
    pre_t2_param = param_eval(model, tok, {"f1_current": (FACTS["f1"]["q"], "10天")})
    active_t2 = {fid: ((f["v2"] if fid == "f1" else f["v1"]), ("v2" if fid == "f1" else "v1")) for fid, f in FACTS.items()}
    s2 = make_samples("T2", active_t2)
    report["training_samples"]["T2"] = s2
    tr2 = train_stage(model, s2, tok, steps=220, lr=4e-3, seed=SEED + 1)
    t2_param = param_eval(model, tok, {"f1_current": (FACTS["f1"]["q"], "10天"),
                                      "f1_correction": ("旧版7天是否仍是当前事实？", "不是")})
    mem_f1_after = reader.answer(FACTS["f1"]["q"])
    pre_row = consistency_row(mem_f1_after["answer"], pre_t2_param["probes"]["f1_current"]["raw_output"], "10天", "7天", history)
    t2_row = consistency_row(mem_f1_after["answer"], t2_param["probes"]["f1_current"]["raw_output"], "10天", "7天", history)
    save_ckpt(model, out_root / "checkpoints/t2.pt", {"stage": "T2", "train": tr2})
    report["stages"]["T2_revision_forgetting"] = {
        "train": tr2, "before_t2_training_param": pre_t2_param, "param_memory_disabled": t2_param,
        "memory_enabled": {"f1": mem_f1_after}, "consistency_before_t2": pre_row,
        "consistency_after_t2": t2_row, "model_version": "t2",
        "external_memory_version": {"node_version": reader.revision_history(nodes["f1"].id)["version"], "status": "VALIDATED"}}

    # T3 回滚到 T1 checkpoint；外部记忆保持 v2
    rolled = load_ckpt(out_root / "checkpoints/t1.pt")
    t3_param = param_eval(rolled, tok, {"f1_current": (FACTS["f1"]["q"], "10天")})
    mem_after_rollback = reader.answer(FACTS["f1"]["q"])
    hist_after = reader.revision_history(nodes["f1"].id)["revisions"]
    rollback_row = consistency_row(mem_after_rollback["answer"], t3_param["probes"]["f1_current"]["raw_output"], "10天", "7天", hist_after)
    report["stages"]["T3_rollback"] = {
        "rolled_back_to": "t1", "param_memory_disabled": t3_param,
        "memory_enabled": {"f1": mem_after_rollback},
        "rollback_matches_t1_snapshot": t3_param["probes"]["f1_current"]["raw_output"] == t1_param["probes"]["f1"]["raw_output"],
        "external_memory_still_v2": "10天" in norm(mem_after_rollback["answer"]) and "7天" not in norm(mem_after_rollback["answer"]),
        "history_revisions": len(hist_after), "consistency": rollback_row,
        "rollback_restores_state": rollback_row["new_fact_adoption"] is False and rollback_row["stale_fact_leakage"] is True}
    report["conflict_detection"] = {"status": conflict_probe["status"], "passed": conflict_probe["status"] == "conflict",
                                    "answer": conflict_probe["answer"][:240]}
    report["summary"] = {
        "t0_param_exact_match": t0_param["exact_match"], "t1_param_exact_match": t1_param["exact_match"],
        "t2_f1_adoption": t2_param["probes"]["f1_current"]["exact_match"],
        "t2_stale_leakage": t2_row["stale_fact_leakage"],
        "t3_rollback_restored_t1": report["stages"]["T3_rollback"]["rollback_matches_t1_snapshot"],
        "t3_memory_still_v2": report["stages"]["T3_rollback"]["external_memory_still_v2"],
        "conflict_detection": conflict_probe["status"] == "conflict",
        "old_version_traceable": t2_row["old_version_traceable"],
    }
    (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_experiment()
    print(json.dumps(r["summary"], ensure_ascii=False, indent=2))

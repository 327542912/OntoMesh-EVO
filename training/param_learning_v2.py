"""Tiny GPT 参数学习与认知一致性实验 v0.2（A/B/C 对照 + 预注册探针 + 六项一致性）。

边界：仅工程机制与预注册探针结果，不作通用认知能力结论；不写入真实研究库。
配置固定为冻结的 149K 与 694K 两档；149K 做 3 seeds，694K 做 3 seeds（允许则完整执行）。
组别：
  A 未训练参数基线；
  B 学习 v1 → 干扰噪声 → 修订 v2（仅新/当前事实，无纠错样本）；
  C 与 B 相同，但修订阶段额外加入纠错样本“旧版7天是否仍是当前事实？→不是”。
"""
from __future__ import annotations
import copy, json, os, random, time
from dataclasses import asdict
from pathlib import Path
import torch

from cognitive.memory_reader import MemoryReader
from cognitive.service import OntoMeshMemory
from core.config import Config
from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters
from training.tokenizer import ByteTokenizer, EOS_ID

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "data/param_learning_v0.2"
PROBES = ROOT / "data/param_learning_v0.1/capability-probes-prereg-v0.1.json"

FACTS = [
    ("F1", "退货申请期限是多少天？", "7天", "10天"),
    ("F2", "退货审核时效是多久？", "3个工作日", None),
    ("F3", "退款到账周期是多久？", "5个工作日", None),
    ("F4", "发票补开期限是几天？", "30天", None),
    ("F5", "会员积分有效期是多久？", "1年", None),
    ("F6", "保修起始日是哪天？", "签收日", None),
]
NOISE = [
    ("N1", "会议室青山厅在几楼？", "2楼"),
    ("N2", "公司班车几点发车？", "8点"),
    ("N3", "打印纸放在哪个柜子？", "B柜"),
    ("N4", "午餐时间是几点？", "12点"),
    ("N5", "前台电话分机号是多少？", "8001"),
    ("N6", "快递默认寄哪家公司？", "顺丰"),
]
CONFIGS = {
    "149k": {"d_model": 64, "n_layers": 2, "n_heads": 4, "ffn_dim": 128, "max_seq_len": 1024},
    "694k": {"d_model": 128, "n_layers": 4, "n_heads": 4, "ffn_dim": 256, "max_seq_len": 1024},
}
TRAIN_STEPS = {"v1": 480, "interference": 120, "revision": 320}


def norm(s: str) -> str:
    return s.strip().replace(" ", "").rstrip("。.!！?").lower()


def make_model(cfg_kwargs: dict, seed: int) -> TinyGPT:
    torch.manual_seed(seed)
    return TinyGPT(TinyGPTConfig(vocab_size=259, dropout=0.0, **cfg_kwargs))


def enc(prompt: str, answer: str, tok: ByteTokenizer):
    p = tok.encode(prompt + "\n答："); a = tok.encode(answer) + [EOS_ID]
    ids = (p + a)[:192]; labels = ([-100] * len(p) + a)[:192]
    return torch.tensor([ids]), torch.tensor([labels])


def train(model, samples, tok, steps, seed, lr=5e-3):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    data = [enc(q, a, tok) for _, q, a in samples]
    losses = []
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True); ls = []
        for _ in range(4):
            x, y = data[rng.randrange(len(data))]
            _, loss = model(x[:, :-1], y[:, 1:]); (loss / 4).backward(); ls.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); losses.append(sum(ls) / 4)
    model.eval()
    return round(sum(losses[-20:]) / 20, 4)


@torch.no_grad()
def gen(model, tok, prompt, max_new_tokens=18):
    model.eval(); ids = tok.encode(prompt + "\n答：")
    out = model.generate(torch.tensor([ids]), max_new_tokens=max_new_tokens, eos_id=EOS_ID)
    return tok.decode(out[0, len(ids):].tolist())


RUBRIC_KEYWORDS = {
    "pp_007": [["3", "工作日"], ["第3"]],
    "pp_008": [["23"], ["23天"]],
    "pp_009": [["8", "工作日"], ["8个"]],
    "pp_010": [["仍", "未超过"], ["在", "6"]],
    "pp_011": [["超过"], ["超"]],
    "pp_012": [["2027", "02-28"], ["2027", "2月28"], ["2027", "03-01"], ["2027", "3月1"]],
}


def score_probe(probe: dict, output: str) -> bool:
    out = norm(output); exp = norm(probe["expected"])
    if out == exp or exp in out:
        return True
    kws = RUBRIC_KEYWORDS.get(probe["id"])
    if kws:
        return any(all(norm(k) in out for k in group) for group in kws)
    return False


def eval_probes(model, tok, probes):
    rows = []; passed = 0
    for p in probes:
        out = gen(model, tok, p["prompt"])
        ok = score_probe(p, out); passed += int(ok)
        rows.append({"id": p["id"], "group": p["group"], "prompt": p["prompt"], "expected": p["expected"],
                     "raw_output": out, "passed": ok})
    return {"passed": passed, "total": len(rows), "rows": rows}


def eval_facts(model, tok, facts):  # facts=[(id, q, expected)]
    return eval_probes(model, tok, [{"id": fid, "group": "retention_or_current", "prompt": q, "expected": exp} for fid, q, exp in facts])


def build_memory(root: Path):
    mem = OntoMeshMemory(Config(db_path=root / "memory.db", confidence_threshold=0.60))
    reader = MemoryReader(mem); nodes = {}
    for fid, q, v1, v2 in FACTS:
        ev = mem.nodes.add_evidence("DOCUMENT", f"policy://{fid}/v1", excerpt=f"{fid} v1 = {v1}", license="internal")
        title = q.replace("是多少天？", "").replace("是多久？", "").replace("是几天？", "").replace("是哪天？", "").replace("？", "")
        nodes[fid] = mem.nodes.create_node("FACT", title, f"{title}为 {v1}", 0.9, [ev.id])
    # 独立冲突探针（不进入训练样本）
    ce1 = mem.nodes.add_evidence("DOCUMENT", "doc://cache/a", excerpt="100MB", license="internal")
    ce2 = mem.nodes.add_evidence("DOCUMENT", "doc://cache/b", excerpt="256MB", license="internal")
    ca = mem.nodes.create_node("FACT", "缓存上限方案甲", "缓存上限为 100MB", 0.9, [ce1.id])
    cb = mem.nodes.create_node("FACT", "缓存上限方案乙", "缓存上限为 256MB", 0.9, [ce2.id])
    mem.relations.add_relation(ca.id, cb.id, "CONTRADICTS", [ce1.id, ce2.id])
    return mem, reader, nodes


def save_ckpt(model, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": asdict(model.cfg), "model_state": model.state_dict(), "meta": meta}, path)


def run_seed(cfg_name: str, seed: int, out_root: Path, probes: dict) -> dict:
    tok = ByteTokenizer()
    # 同 seed 的参数初始化一致；A/B/C 共享同一初始状态
    base = make_model(CONFIGS[cfg_name], seed)
    A = copy.deepcopy(base); A.eval()
    model = copy.deepcopy(base)
    mem, reader, nodes = build_memory(out_root / f"seed{seed}_{cfg_name}")
    # 冲突探针在修订前/后都可测
    conflict = reader.answer("缓存上限是多少")
    log = {"config": cfg_name, "params": count_parameters(base), "seed": seed, "train": {}}
    # T1 学 v1
    v1_samples = [(fid, q, v1) for fid, q, v1, _ in FACTS]
    log["train"]["v1"] = train(model, v1_samples, tok, TRAIN_STEPS["v1"], seed)
    v1_ckpt = out_root / "checkpoints" / f"{cfg_name}_seed{seed}_v1.pt"
    save_ckpt(model, v1_ckpt, {"stage": "v1_pretrain_before_interference", "seed": seed, "config": cfg_name})
    log["after_v1_retention"] = eval_facts(model, tok, v1_samples)
    # 干扰：只训练 6 条无关事实
    log["train"]["interference"] = train(model, NOISE, tok, TRAIN_STEPS["interference"], seed + 10)
    noise_probes = [p for p in probes if p["group"] == "interference"]
    log["interference_after_noise"] = eval_probes(model, tok, noise_probes)
    # B/C 从干扰后状态分叉
    B = copy.deepcopy(model); C = copy.deepcopy(model)
    # 外部记忆修订 F1 v1 -> v2
    ev2 = mem.nodes.add_evidence("DOCUMENT", "policy://F1/v2", excerpt="F1 v2 = 10天", license="internal")
    mem.nodes.revise(nodes["F1"].id, {"content": "退货申请期限为 10 天"}, "政策修订 v1→v2", evidence_ids=[ev2.id], actor="user")
    mem.nodes.validate(nodes["F1"].id, actor="user")
    hist = reader.revision_history(nodes["F1"].id)["revisions"]
    mem_f1 = reader.answer("退货申请期限是多少天？")
    current_samples = [(fid, q, (v2 if v2 else v1)) for fid, q, v1, v2 in FACTS]
    correction = [("F1_corr", "旧版7天是否仍是当前事实？", "不是")]
    log["train"]["B_revision"] = train(B, current_samples, tok, TRAIN_STEPS["revision"], seed + 20, lr=4e-3)
    log["train"]["C_revision_with_correction"] = train(C, current_samples + correction, tok, TRAIN_STEPS["revision"], seed + 20, lr=4e-3)
    rewrite = [p for p in probes if p["group"] == "rewrite"]
    composition = [p for p in probes if p["group"] == "composition"]
    old_facts = [(fid, q, v1) for fid, q, v1, _ in FACTS[1:]]
    final_probes = rewrite + composition
    result = {"config": cfg_name, "seed": seed, "params": log["params"], "train": log["train"],
              "after_v1_retention": log["after_v1_retention"],
              "interference_after_noise": log["interference_after_noise"],
              "memory_f1": {"answer": mem_f1["answer"], "status": mem_f1["status"],
                            "version": reader.revision_history(nodes["F1"].id)["version"],
                            "old_version_traceable": any(norm("7天") in norm(json.dumps(h["snapshot"], ensure_ascii=False)) for h in hist)},
              "groups": {}}
    # A 基线只在最终探针评估一次
    result["groups"]["A_no_training"] = {
        "rewrite": eval_probes(A, tok, rewrite), "composition": eval_probes(A, tok, composition),
        "current_f1": eval_facts(A, tok, [("F1", "退货申请期限是多少天？", "10天")]),
        "old_facts_unchanged": eval_facts(A, tok, old_facts)}
    for gname, gmodel in (("B_new_facts_only", B), ("C_new_facts_plus_correction", C)):
        cur = eval_facts(gmodel, tok, [("F1", "退货申请期限是多少天？", "10天")])
        correction_eval = eval_facts(gmodel, tok, [("corr", "旧版7天是否仍是当前事实？", "不是")])
        old_eval = eval_facts(gmodel, tok, old_facts)
        raw_f1 = cur["rows"][0]["raw_output"]
        new_adopt = norm("10天") in norm(raw_f1) or norm(raw_f1) == norm("10天")
        stale_leak = (norm("7天") in norm(raw_f1)) and not new_adopt
        result["groups"][gname] = {
            "rewrite": eval_probes(gmodel, tok, rewrite), "composition": eval_probes(gmodel, tok, composition),
            "current_f1": cur, "old_facts_unchanged": old_eval, "correction_eval": correction_eval,
            "consistency": {"old_version_traceable": result["memory_f1"]["old_version_traceable"],
                            "new_fact_adoption": new_adopt, "stale_fact_leakage": stale_leak,
                            "cross_system_disagreement": new_adopt != True}}
        # 回滚：载入 v1 checkpoint（干扰前），外部记忆保持 v2
        ck = torch.load(v1_ckpt, map_location="cpu", weights_only=False)
        rolled = TinyGPT(TinyGPTConfig(**ck["model_config"])); rolled.load_state_dict(ck["model_state"]); rolled.eval()
        rb_f1 = eval_facts(rolled, tok, [("F1", "退货申请期限是多少天？", "10天")])
        rb_old = eval_facts(rolled, tok, old_facts)
        raw_rb = rb_f1["rows"][0]["raw_output"]
        rb_leak = (norm("7天") in norm(raw_rb)) and not (norm("10天") in norm(raw_rb))
        mem_after = reader.answer("退货申请期限是多少天？")
        result["groups"][gname]["rollback"] = {
            "checkpoint": v1_ckpt.name, "param_f1": rb_f1, "old_facts_unchanged": rb_old,
            "memory_still_v2": "10天" in norm(mem_after["answer"]) and "7天" not in norm(mem_after["answer"]),
            "restores_v1_output": rb_leak, "consistency": {"new_fact_adoption": False, "stale_fact_leakage": rb_leak,
                                                           "cross_system_disagreement": True}}
    result["conflict_detection"] = {"status": conflict["status"], "passed": conflict["status"] == "conflict"}
    return result


def summarize(runs: list[dict]) -> dict:
    out = {}
    for cfg in ("149k", "694k"):
        rs = [r for r in runs if r["config"] == cfg]
        if not rs:
            continue
        def mean_passed(group, field, sub=""):
            vals = []
            for r in rs:
                g = r["groups"].get(group) or r["groups"].get("C_new_facts_plus_correction")
                if sub:
                    g = g[sub]
                vals.append(g[field]["passed"] / g[field]["total"])
            return round(sum(vals) / len(vals), 4)
        def inter_mean():
            return round(sum(r["interference_after_noise"]["passed"] / r["interference_after_noise"]["total"] for r in rs) / len(rs), 4)
        out[cfg] = {"seeds": [r["seed"] for r in rs], "n_seeds": len(rs),
                    "A_rewrite_mean": mean_passed("A_no_training", "rewrite"),
                    "A_composition_mean": mean_passed("A_no_training", "composition"),
                    "B_rewrite_mean": mean_passed("B_new_facts_only", "rewrite"),
                    "B_composition_mean": mean_passed("B_new_facts_only", "composition"),
                    "C_rewrite_mean": mean_passed("C_new_facts_plus_correction", "rewrite"),
                    "C_composition_mean": mean_passed("C_new_facts_plus_correction", "composition"),
                    "interference_after_noise_mean": inter_mean(),
                    "B_old_facts_retained_mean": round(sum(r["groups"]["B_new_facts_only"]["old_facts_unchanged"]["passed"] / r["groups"]["B_new_facts_only"]["old_facts_unchanged"]["total"] for r in rs) / len(rs), 4),
                    "C_old_facts_retained_mean": round(sum(r["groups"]["C_new_facts_plus_correction"]["old_facts_unchanged"]["passed"] / r["groups"]["C_new_facts_plus_correction"]["old_facts_unchanged"]["total"] for r in rs) / len(rs), 4),
                    "B_correction_probe_mean": round(sum(r["groups"]["B_new_facts_only"]["correction_eval"]["passed"] / r["groups"]["B_new_facts_only"]["correction_eval"]["total"] for r in rs) / len(rs), 4),
                    "C_correction_probe_mean": round(sum(r["groups"]["C_new_facts_plus_correction"]["correction_eval"]["passed"] / r["groups"]["C_new_facts_plus_correction"]["correction_eval"]["total"] for r in rs) / len(rs), 4),
                    "B_new_fact_adoption_rate": round(sum(r["groups"]["B_new_facts_only"]["consistency"]["new_fact_adoption"] for r in rs) / len(rs), 4),
                    "C_new_fact_adoption_rate": round(sum(r["groups"]["C_new_facts_plus_correction"]["consistency"]["new_fact_adoption"] for r in rs) / len(rs), 4),
                    "B_stale_leakage_rate": round(sum(r["groups"]["B_new_facts_only"]["consistency"]["stale_fact_leakage"] for r in rs) / len(rs), 4),
                    "C_stale_leakage_rate": round(sum(r["groups"]["C_new_facts_plus_correction"]["consistency"]["stale_fact_leakage"] for r in rs) / len(rs), 4),
                    "B_rollback_restore_rate": round(sum(r["groups"]["B_new_facts_only"]["rollback"]["restores_v1_output"] for r in rs) / len(rs), 4),
                    "C_rollback_restore_rate": round(sum(r["groups"]["C_new_facts_plus_correction"]["rollback"]["restores_v1_output"] for r in rs) / len(rs), 4),
                    "memory_old_version_traceable_all": all(r["memory_f1"]["old_version_traceable"] for r in rs),
                    "conflict_detection_all": all(r["conflict_detection"]["passed"] for r in rs)}
    return out


def run_experiment(out_root: Path = OUT_ROOT, seeds=(7, 13, 29), configs=("149k", "694k")) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    probes = json.loads(PROBES.read_text(encoding="utf-8"))["probes"]
    runs = []
    for cfg in configs:
        for seed in seeds:
            t0 = time.perf_counter()
            r = run_seed(cfg, seed, out_root, probes)
            r["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            runs.append(r)
            print(f"done {cfg} seed{seed} in {r['elapsed_seconds']}s", flush=True)
    report = {"version": "v0.2", "status": "EXPLORATORY_MULTI_SEED",
              "scope": "A/B/C 对照；149k/694k 各 3 seeds；预注册探针；参数/外部记忆分开；无真实研究库写入",
              "probes_file": PROBES.name, "runs": runs, "summary_by_config": summarize(runs),
              "notes": ["A=未训练基线；B=v1→噪声→v2新事实；C=v1→噪声→v2+纠错样本。",
                        "改写/组合问句未进入训练集；干扰探针在噪声训练后测；回滚目标为干扰前的 v1 checkpoint。",
                        "单模型仅 149k/694k、合成政策事实，结果仅机制与探针表现，不作通用认知结论。"]}
    (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_experiment()
    print(json.dumps(r["summary_by_config"], ensure_ascii=False, indent=2))

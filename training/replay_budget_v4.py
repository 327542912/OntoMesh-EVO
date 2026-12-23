"""v0.4-A 回放与干扰预算实验（CPU-only，149k/694k × 3 seeds, 5 arms）。

固定全部臂：新知识阶段 480 步 + 干扰阶段 60 步，batch=4，训练序列定长 padding=104，
因此每臂 processed_token 预算严格相同（480×4×104 + 60×4×104 = 224,640）；
所有臂共享同 seed 的旧知识基座与同一 lr/优化器配置。
A=25%新阶段→纯噪声；B/C=25%新阶段→干扰阶段10%/25%旧回放；
D=25%新阶段→干扰阶段25%旧+新当前事实混合回放；E=0%新阶段→干扰阶段25%旧回放（事后补救）。
"""
from __future__ import annotations
import copy, json, os, random, time
from pathlib import Path
import torch

from training.param_learning_v4_common import (
    OUT_ROOT, TRAIN_SEQ_LEN, BATCH, LR, BASE_STEPS, ROOT, PROBES_FILE,
    train_stage, eval_items, split_eval, gen, seen_answer_map, save_ckpt, memory_consistency, load_probes,
)
from training.param_learning_v3 import OLD_INIT, NEW_POOL, NOISE, OLD_REPLAY, CONFIGS, make_model, count_parameters

OUT_DIR = OUT_ROOT / "replay-budget"
NEW_STEPS = 480
INTERFERENCE_STEPS = 60
ARMS = [
    {"name": "A_25new_then_noise_only", "new_replay": 0.25, "interference": "noise_only", "interference_replay": 0.0, "buffer": "none", "role": "current_forgetting_baseline"},
    {"name": "B_25new_then_10old_replay", "new_replay": 0.25, "interference": "old_replay", "interference_replay": 0.10, "buffer": "old_F2_F6", "role": "continuous_protection"},
    {"name": "C_25new_then_25old_replay", "new_replay": 0.25, "interference": "old_replay", "interference_replay": 0.25, "buffer": "old_F2_F6", "role": "continuous_protection"},
    {"name": "D_25new_then_25mixed_replay", "new_replay": 0.25, "interference": "mixed_replay", "interference_replay": 0.25, "buffer": "old_F2_F6+new_current_F1v2_N1_N2", "role": "continuous_protection"},
    {"name": "E_0new_then_25old_replay", "new_replay": 0.0, "interference": "old_replay", "interference_replay": 0.25, "buffer": "old_F2_F6", "role": "post_hoc_remediation"},
]
SEEN = seen_answer_map([(fid, q, a) for fid, q, a, _ in OLD_INIT + NEW_POOL + NOISE])


def standard_items(facts):
    return [{"id": fid, "kind": "standard", "fact_id": fid, "prompt": q, "expected": a} for fid, q, a in facts]


def new_phase_draw(replay_ratio: float):
    new_stream = [(q, a, "new_fact") for _, q, a, _ in NEW_POOL] + [(q, a, "noise") for _, q, a, _ in NOISE]
    def draw(rng):
        if replay_ratio > 0 and rng.random() < replay_ratio:
            _, q, a, _ = OLD_REPLAY[rng.randrange(len(OLD_REPLAY))]
            return q, a, "old_replay"
        q, a, g = new_stream[rng.randrange(len(new_stream))]
        return q, a, g
    return draw


def interference_draw(arm):
    noise = [(q, a) for _, q, a, _ in NOISE]
    old = [(q, a) for _, q, a, _ in OLD_REPLAY]
    new = [(q, a) for _, q, a, _ in NEW_POOL]  # 只含当前版本 F1=10天，不含已过时 v1=7天
    if arm["interference"] == "noise_only":
        def draw(rng):
            q, a = noise[rng.randrange(len(noise))]; return q, a, "noise"
        return draw
    if arm["interference"] == "old_replay":
        r = arm["interference_replay"]
        def draw(rng):
            if rng.random() < r:
                q, a = old[rng.randrange(len(old))]; return q, a, "old_replay"
            q, a = noise[rng.randrange(len(noise))]; return q, a, "noise"
        return draw
    # mixed_replay：25% 概率从 旧F2–F6 + 新当前事实 的混合池均匀抽取
    r = arm["interference_replay"]
    def draw(rng):
        if rng.random() < r:
            if rng.random() < len(old) / (len(old) + len(new)):
                q, a = old[rng.randrange(len(old))]; return q, a, "mixed_replay_old"
            q, a = new[rng.randrange(len(new))]; return q, a, "mixed_replay_new"
        q, a = noise[rng.randrange(len(noise))]; return q, a, "noise"
    return draw


def run_seed(cfg: str, seed: int, base_ckpt_dir: Path, probes_v3: list):
    tok = __import__("training.tokenizer", fromlist=["ByteTokenizer"]).ByteTokenizer()
    torch.manual_seed(seed + 11)  # 模型由 make_model 内部种子决定；此处只清理无关随机态
    base = make_model(CONFIGS[cfg], seed)
    old_items = standard_items([(fid, q, a) for fid, q, a, _ in OLD_INIT])
    base_stage = train_stage(base, lambda rng: (*rng.choice([(q, a) for _, q, a, _ in OLD_INIT]), "old_base"),
                             BASE_STEPS[cfg], seed, tok, desc="old_v1_base")
    base_eval = eval_items(base, tok, old_items, SEEN)
    base_ckpt = base_ckpt_dir / f"{cfg}_seed{seed}_base.pt"
    save_ckpt(base, base_ckpt, {"stage": "old_v1_base", "seed": seed, "config": cfg, "seq_len": TRAIN_SEQ_LEN})
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    from training.tiny_gpt import TinyGPT, TinyGPTConfig
    rolled = TinyGPT(TinyGPTConfig(**ck["model_config"])); rolled.load_state_dict(ck["model_state"]); rolled.eval()
    rb_f1 = eval_items(rolled, tok, standard_items([("F1", "退货申请期限是多少天？", "10天")]), SEEN)
    rollback_raw = rb_f1["rows"][0]["raw_output"]
    old_after_new_items = standard_items([(fid, q, a) for fid, q, a, _ in OLD_REPLAY])
    new_items = standard_items([(fid, q, a) for fid, q, a, _ in NEW_POOL])
    run = {"config": cfg, "seed": seed, "params": count_parameters(base), "base_train": base_stage,
           "base_old_retention": base_eval, "rollback": {"checkpoint": base_ckpt.name, "param_f1": rb_f1},
           "arms": {}}
    for arm in ARMS:
        t0 = time.perf_counter()
        model = copy.deepcopy(base)
        s_new = train_stage(model, new_phase_draw(arm["new_replay"]), NEW_STEPS, seed + 100, tok, desc="new_knowledge_phase")
        mid_old = eval_items(model, tok, old_after_new_items, SEEN)
        mid_new = eval_items(model, tok, new_items, SEEN)
        s_int = train_stage(model, interference_draw(arm), INTERFERENCE_STEPS, seed + 200, tok, desc="interference_phase")
        fin_old = eval_items(model, tok, old_after_new_items, SEEN)
        fin_new = eval_items(model, tok, new_items, SEEN)
        neg_eval = eval_items(model, tok, probes_v3, SEEN)
        neg_by = split_eval(neg_eval)
        f1_raw = fin_new["rows"][0]["raw_output"]
        mem = memory_consistency(f1_raw, rollback_raw)
        budget = {"processed_tokens_new": s_new["processed_tokens"], "processed_tokens_interference": s_int["processed_tokens"],
                  "processed_tokens_phases_total": s_new["processed_tokens"] + s_int["processed_tokens"],
                  "supervised_answer_tokens_new": s_new["supervised_answer_tokens"],
                  "supervised_answer_tokens_interference": s_int["supervised_answer_tokens"]}
        run["arms"][arm["name"]] = {
            "arm": arm, "train_new": s_new, "train_interference": s_int, "budget": budget,
            "after_new_phase": {"old_retention_F2_F6": mid_old, "new_facts": mid_new},
            "after_interference": {"old_retention_F2_F6": fin_old, "new_facts": fin_new},
            "negative_baselines": {"passed": neg_eval["passed"], "total": neg_eval["total"], "by_kind": neg_by},
            "memory_consistency": mem, "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        print(f"done {cfg} seed{seed} {arm['name']}: old={fin_old['passed']}/5 new={fin_new['passed']}/3 "
              f"midold={mid_old['passed']}/5 negP={neg_by.get('paraphrase',{}).get('passed',0)}/{neg_by.get('paraphrase',{}).get('total',0)} "
              f"{run['arms'][arm['name']]['elapsed_seconds']}s", flush=True)
    return run


def summarize(runs):
    out = {}
    for cfg in ("149k", "694k"):
        rs = [r for r in runs if r["config"] == cfg]
        if not rs: continue
        arms = {}
        for arm in ARMS:
            name = arm["name"]
            def mean(fn): return round(sum(fn(r["arms"][name]) for r in rs) / len(rs), 4)
            arms[name] = {
                "new_phase_replay_ratio": arm["new_replay"], "interference": arm["interference"],
                "interference_replay_ratio": arm["interference_replay"], "interference_buffer": arm["buffer"], "role": arm["role"],
                "old_retention_after_new_phase_mean": mean(lambda a: a["after_new_phase"]["old_retention_F2_F6"]["accuracy"]),
                "new_facts_after_new_phase_mean": mean(lambda a: a["after_new_phase"]["new_facts"]["accuracy"]),
                "old_retention_final_mean": mean(lambda a: a["after_interference"]["old_retention_F2_F6"]["accuracy"]),
                "new_facts_final_mean": mean(lambda a: a["after_interference"]["new_facts"]["accuracy"]),
                "negative_paraphrase_mean": mean(lambda a: a["negative_baselines"]["by_kind"].get("paraphrase", {}).get("accuracy", 0.0)),
                "negative_confusion_mean": mean(lambda a: a["negative_baselines"]["by_kind"].get("confusion", {}).get("accuracy", 0.0)),
                "negative_combination_mean": mean(lambda a: a["negative_baselines"]["by_kind"].get("combination", {}).get("accuracy", 0.0)),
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
    probes_v3 = load_probes(PROBES_FILE)
    runs = []
    for cfg in configs:
        for seed in seeds:
            t0 = time.perf_counter(); r = run_seed(cfg, seed, out_dir / "checkpoints", probes_v3)
            r["elapsed_seconds"] = round(time.perf_counter() - t0, 2); runs.append(r)
            print(f"finished {cfg} seed{seed} in {r['elapsed_seconds']}s", flush=True)
    # 预算硬校验：同配置所有臂 processed token 必须相同
    budget_ok = True
    for r in runs:
        totals = [a["budget"]["processed_tokens_phases_total"] for a in r["arms"].values()]
        budget_ok = budget_ok and len(set(totals)) == 1 and totals[0] == (NEW_STEPS + INTERFERENCE_STEPS) * BATCH * TRAIN_SEQ_LEN
    if not budget_ok:
        raise AssertionError("processed token budget mismatch across arms")
    report = {
        "version": "v0.4-A", "status": "EXPLORATORY_MULTI_SEED",
        "scope": "回放与干扰预算实验：149k/694k × 3 seeds × 5 arms；严格固定步数与 processed-token 预算；CPU-only；不写真实库",
        "design": {"train_seq_len": TRAIN_SEQ_LEN, "batch": BATCH, "lr": LR, "base_steps": BASE_STEPS,
                   "new_phase_steps": NEW_STEPS, "interference_steps": INTERFERENCE_STEPS,
                   "phase_processed_tokens_expected": (NEW_STEPS + INTERFERENCE_STEPS) * BATCH * TRAIN_SEQ_LEN,
                   "note": "processed token = steps×batch×seq_len，含 padding，全臂严格一致；supervised answer token 随抽取样本不同，单独记录不作等量宣称。"},
        "arms": ARMS, "budget_check_all_equal": budget_ok, "runs": runs, "summary_by_config": summarize(runs),
        "notes": [
            "A=新阶段25%回放→干扰阶段纯噪声；B/C=干扰阶段10%/25%旧事实回放；D=25%旧+新当前事实混合回放；E=新阶段0%回放→干扰阶段25%旧回放（事后补救）。",
            "B/C/D 是干扰阶段的持续保护；E 是旧知识已被冲掉后的事后补救，二者分开解释，不能混为一谈。",
            "回放池只含未修订旧事实 F2–F6；已过时 F1 v1=7天绝不进入当前回放池；D 的混合池中新事实只含当前 F1v2/N1/N2。",
            "干扰阶段前后均评估 F2–F6 旧事实与 F1v2/N1/N2 新事实；冻结 v0.3 的 32 题负基线继续保留并单独报告，不合成总分。",
            "严格单线程（2 线程在本项目早先实测 694k 基座不收敛）；旧知识基座与各臂分开训练、基座 loss/保持率先验收。",
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_experiment()
    print(json.dumps(r["summary_by_config"], ensure_ascii=False, indent=2))

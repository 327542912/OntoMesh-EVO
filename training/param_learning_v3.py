"""Tiny GPT 参数持续学习与抗遗忘实验 v0.3（知识混合回放 + 改写泛化预注册探针）。

冻结 149k / 694k 两档，各 3 seeds（7/13/29）；5 个训练臂：
A replay 0% / C replay 10% / B replay 25% / B50 replay 50% / D replay 25% + 纠错样本。
连续学习阶段 batch 中新数据+噪声流与旧事实回放按 r 混合；随后 60 步 noise-only 压力测 Noise Robustness。
保留六项一致性指标，新增 Replay Retention / Noise Robustness / Paraphrase Generalization /
Combination Generalization，分维度、分 seed、逐题报告，不合成总分。
"""
from __future__ import annotations
import copy, json, os, random, re, time
from dataclasses import asdict
from pathlib import Path
import torch

from cognitive.memory_reader import MemoryReader
from cognitive.service import OntoMeshMemory
from core.config import Config
from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters
from training.tokenizer import ByteTokenizer, EOS_ID

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "data/param_learning_v0.3"
PROBES_FILE = OUT_ROOT / "replay-paraphrase-probes-v0.3.json"
CONFIGS = {
    "149k": {"d_model": 64, "n_layers": 2, "n_heads": 4, "ffn_dim": 128, "max_seq_len": 1024},
    "694k": {"d_model": 128, "n_layers": 4, "n_heads": 4, "ffn_dim": 256, "max_seq_len": 1024},
}
OLD_INIT = [
    ("F1", "退货申请期限是多少天？", "7天", "v1"),
    ("F2", "退货审核时效是多久？", "3个工作日", "v1"),
    ("F3", "退款到账周期是多久？", "5个工作日", "v1"),
    ("F4", "发票补开期限是几天？", "30天", "v1"),
    ("F5", "会员积分有效期是多久？", "1年", "v1"),
    ("F6", "保修起始日是哪天？", "签收日", "v1"),
]
NEW_POOL = [
    ("F1", "退货申请期限是多少天？", "10天", "new"),
    ("N1", "换货办理期限是几天？", "15天", "new"),
    ("N2", "客服服务时间是几点？", "9点至18点", "new"),
]
NOISE = [
    ("Z1", "会议室青山厅在几楼？", "2楼", "noise"),
    ("Z2", "公司班车几点发车？", "8点", "noise"),
    ("Z3", "打印纸放在哪个柜子？", "B柜", "noise"),
    ("Z4", "午餐时间是几点？", "12点", "noise"),
    ("Z5", "前台电话分机号是多少？", "8001", "noise"),
    ("Z6", "快递默认寄哪家公司？", "顺丰", "noise"),
]
CORRECTION = ("F1_corr", "旧版7天是否仍是当前事实？", "不是", "correction")
OLD_REPLAY = OLD_INIT[1:]  # F2–F6 未修订旧事实；F1 v1 已过时，绝不做当前回放
ARMS = [
    ("A_replay_0", 0.0, False),
    ("C_replay_10", 0.10, False),
    ("B_replay_25", 0.25, False),
    ("B50_replay_50", 0.50, False),
    ("D_replay_25_correction", 0.25, True),
]
BASE_STEPS = {"149k": 480, "694k": 700}
BRANCH_STEPS, NOISE_STRESS_STEPS = 480, 60
LR = 3e-3


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s.strip()).rstrip("。.!！?").lower()


SEEN_ANSWERS = {}
for _row in OLD_INIT + NEW_POOL + NOISE + [CORRECTION]:
    SEEN_ANSWERS.setdefault(norm(_row[2]), set()).add(_row[0].split("_")[0])


def make_model(cfg, seed):
    torch.manual_seed(seed)
    return TinyGPT(TinyGPTConfig(vocab_size=259, dropout=0.0, **cfg))


def enc(prompt, answer, tok):
    p = tok.encode(prompt + "\n答："); a = tok.encode(answer) + [EOS_ID]
    ids = (p + a)[:192]; labels = ([-100] * len(p) + a)[:192]
    return torch.tensor([ids]), torch.tensor([labels])


def train_samples(model, samples, tok, steps, seed, lr=5e-3):
    """samples: list[(prompt, answer)]；固定随机抽样。"""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed); data = [enc(q, a, tok) for q, a in samples]; losses = []
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True); ls = []
        for _ in range(4):
            x, y = data[rng.randrange(len(data))]
            _, loss = model(x[:, :-1], y[:, 1:]); (loss / 4).backward(); ls.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); losses.append(sum(ls) / 4)
    model.eval(); return round(sum(losses[-20:]) / 20, 4)


def train_replay(model, replay_ratio: float, with_correction: bool, tok, steps, seed, lr=4e-3):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    new_pool = list(NEW_POOL) + list(NOISE) + ([CORRECTION] if with_correction else [])
    replay_pool = list(OLD_REPLAY)
    enc_new = [(enc(q, a, tok), usage) for _, q, a, usage in new_pool]
    enc_old = [enc(q, a, tok) for _, q, a, _ in replay_pool]
    counts = {"replay_old": 0, "new": 0, "noise": 0, "correction": 0}; losses = []
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True); ls = []
        for _ in range(4):
            if rng.random() < replay_ratio:
                x, y = enc_old[rng.randrange(len(enc_old))]; counts["replay_old"] += 1
            else:
                (x, y), usage = enc_new[rng.randrange(len(enc_new))]; counts[usage] += 1
            _, loss = model(x[:, :-1], y[:, 1:]); (loss / 4).backward(); ls.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); losses.append(sum(ls) / 4)
    model.eval()
    total = sum(counts.values())
    return {"loss": round(sum(losses[-20:]) / 20, 4), "draw_counts": counts,
            "draw_share_pct": {k: round(v / total * 100, 2) for k, v in counts.items()}}


@torch.no_grad()
def gen(model, tok, prompt, max_new_tokens=14):
    model.eval(); ids = tok.encode(prompt + "\n答：")
    out = model.generate(torch.tensor([ids]), max_new_tokens=max_new_tokens, eos_id=EOS_ID)
    return tok.decode(out[0, len(ids):].tolist())


def _usable(out: str) -> bool:
    return bool(out) and "\ufffd" not in out


def _num_bounded(out: str, token: str) -> bool:
    return re.search(r"(?<![0-9])" + re.escape(token) + r"(?![0-9])", out) is not None


def _kw_ok(out: str, token: str) -> bool:
    """严格关键词判定：拒绝乱码；单字/纯数字需精确；否定词防包含误判。"""
    if not _usable(out): return False
    t = norm(token)
    if not t: return False
    if t == "是":
        return out in ("是", "是的") or (out.startswith("是") and not out.startswith("不是"))
    if t == "超过":
        return ("超过" in out and "未超过" not in out and "没有超过" not in out
                and "在期限内" not in out and "没超过" not in out)
    if len(t) == 1:
        return out == t
    if t.isdigit():
        return out == t
    if t[0].isdigit():
        return _num_bounded(out, t)
    return t in out


def _rubric_override(probe):
    # 冻结探针原文不改；评测器仅收紧歧义 rubric（见模块 notes）。
    if probe["id"] == "v3p_024": return ["不覆盖", "否"]
    if probe["id"] == "v3p_030": return ["未超过", "没有超过", "仍在"]
    return None


def score_probe(probe, output):
    out = norm(output); exp = norm(probe["expected"])
    if not _usable(out): return False
    if out == exp: return True
    if len(exp) > 1 and exp != "超过":
        if exp[0].isdigit():
            if _num_bounded(out, exp) and len(out) <= len(exp) + 2: return True
        elif exp in out and len(out) <= len(exp) + 4:
            return True
    kw = _rubric_override(probe)
    if kw is None: kw = probe.get("rubric_keywords")
    if not kw: return False
    if isinstance(kw[0], list):
        return any(all(_kw_ok(out, x) for x in group) for group in kw)
    if kw == ["是", "在"]:
        return out in ("是", "在", "在服务时间内", "是，在服务时间内") or (out.startswith("是") and not out.startswith("不是"))
    return any(_kw_ok(out, x) for x in kw)


def classify_failure(probe, output):
    out = norm(output)
    if not out: return "empty"
    if score_probe(probe, output): return "correct"
    if out in SEEN_ANSWERS:
        own = set(probe["fact_id"].replace("+", " ").split())
        # 条件混淆/组合题输出自己那条事实的标准训练答案：训练答案复述但答非所问
        if SEEN_ANSWERS[out] & own:
            return "trained_answer_parroting_off_topic"
        return "seen_answer_wrong_fact"
    return "fabricated_or_other"


def eval_probes(model, tok, probes):
    rows = []; passed = 0; fail_tax = {}
    for p in probes:
        out = gen(model, tok, p["prompt"]); ok = score_probe(p, out); passed += int(ok)
        cat = "correct" if ok else classify_failure(p, out)
        fail_tax[cat] = fail_tax.get(cat, 0) + 1
        rows.append({"id": p["id"], "kind": p["kind"], "fact_id": p["fact_id"], "prompt": p["prompt"],
                     "expected": p["expected"], "raw_output": out, "passed": ok, "failure_type": cat})
    return {"passed": passed, "total": len(rows), "accuracy": round(passed / len(rows), 4) if rows else None,
            "failure_taxonomy": fail_tax, "rows": rows}


def eval_standard(model, tok, samples):  # samples [(fid,q,expected)]
    probes = [{"id": fid, "kind": "standard", "fact_id": fid, "prompt": q, "expected": a} for fid, q, a in samples]
    return eval_probes(model, tok, probes)


def build_memory(root: Path):
    mem = OntoMeshMemory(Config(db_path=root / "memory.db", confidence_threshold=0.60))
    reader = MemoryReader(mem); nodes = {}
    for fid, q, v1, _ in OLD_INIT:
        ev = mem.nodes.add_evidence("DOCUMENT", f"policy://{fid}/v1", excerpt=f"{fid} v1 = {v1}", license="internal")
        title = q.replace("是多少天？", "").replace("是多久？", "").replace("是几天？", "").replace("是哪天？", "").replace("？", "")
        nodes[fid] = mem.nodes.create_node("FACT", title, f"{title}为 {v1}", 0.9, [ev.id])
    ce1 = mem.nodes.add_evidence("DOCUMENT", "doc://cache/a", excerpt="100MB", license="internal")
    ce2 = mem.nodes.add_evidence("DOCUMENT", "doc://cache/b", excerpt="256MB", license="internal")
    ca = mem.nodes.create_node("FACT", "缓存上限方案甲", "缓存上限为 100MB", 0.9, [ce1.id])
    cb = mem.nodes.create_node("FACT", "缓存上限方案乙", "缓存上限为 256MB", 0.9, [ce2.id])
    mem.relations.add_relation(ca.id, cb.id, "CONTRADICTS", [ce1.id, ce2.id])
    return mem, reader, nodes


def save_ckpt(model, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": asdict(model.cfg), "model_state": model.state_dict(), "meta": meta}, path)


def run_seed(cfg_name, seed, out_root: Path, probes):
    tok = ByteTokenizer(); cfg = CONFIGS[cfg_name]
    base = make_model(cfg, seed)
    mem, reader, nodes = build_memory(out_root / f"mem_{cfg_name}_{seed}")
    base_train = train_samples(base, [(q, a) for _, q, a, _ in OLD_INIT], tok, BASE_STEPS[cfg_name], seed, lr=LR)
    base_ckpt = out_root / "checkpoints" / f"{cfg_name}_seed{seed}_base.pt"
    save_ckpt(base, base_ckpt, {"stage": "old_v1_base", "seed": seed, "config": cfg_name})
    base_old = eval_standard(base, tok, [(fid, q, v1) for fid, q, v1, _ in OLD_INIT])
    # 外部记忆修订 F1 v1→v2
    ev2 = mem.nodes.add_evidence("DOCUMENT", "policy://F1/v2", excerpt="F1 v2 = 10天", license="internal")
    mem.nodes.revise(nodes["F1"].id, {"content": "退货申请期限为 10 天"}, "政策修订 v1→v2", evidence_ids=[ev2.id], actor="user")
    mem.nodes.validate(nodes["F1"].id, actor="user")
    mem_f1 = reader.answer("退货申请期限是多少天？")
    hist = reader.revision_history(nodes["F1"].id)["revisions"]
    old_trace = any("7天" in norm(json.dumps(h["snapshot"], ensure_ascii=False)) for h in hist)
    conflict = reader.answer("缓存上限是多少")
    result = {"config": cfg_name, "seed": seed, "params": count_parameters(base), "base_train_loss": base_train,
              "base_old_retention": base_old, "memory_f1": {"answer": mem_f1["answer"], "version": 2,
                "status": mem_f1["status"], "old_version_traceable": old_trace},
              "conflict_detection": {"status": conflict["status"], "passed": conflict["status"] == "conflict"},
              "arms": {}}
    rewrite = [p for p in probes if p["kind"] == "paraphrase"]
    confusion = [p for p in probes if p["kind"] == "confusion"]
    combination = [p for p in probes if p["kind"] == "combination"]
    for arm_name, ratio, with_corr in ARMS:
        model = copy.deepcopy(base)
        tr = train_replay(model, ratio, with_corr, tok, BRANCH_STEPS, seed + 100, lr=LR)
        new_eval = eval_standard(model, tok, [(fid, q, a) for fid, q, a, _ in NEW_POOL])
        corr_eval = eval_standard(model, tok, [(CORRECTION[0], CORRECTION[1], CORRECTION[2])])
        old_eval = eval_standard(model, tok, [(fid, q, a) for fid, q, a, _ in OLD_REPLAY])  # F2–F6
        para = eval_probes(model, tok, rewrite); conf = eval_probes(model, tok, confusion); comb = eval_probes(model, tok, combination)
        # 噪声压力：60 步 noise-only，随后测旧事实
        stressed = copy.deepcopy(model)
        noise_loss = train_samples(stressed, [(q, a) for _, q, a, _ in NOISE], tok, NOISE_STRESS_STEPS, seed + 200, lr=LR)
        old_after_noise = eval_standard(stressed, tok, [(fid, q, a) for fid, q, a, _ in OLD_REPLAY])
        # 回滚：加载 base checkpoint（连续学习前），外部记忆保持 v2
        ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        rolled = TinyGPT(TinyGPTConfig(**ck["model_config"])); rolled.load_state_dict(ck["model_state"]); rolled.eval()
        rb_f1 = eval_standard(rolled, tok, [("F1", "退货申请期限是多少天？", "10天")])
        raw_f1 = new_eval["rows"][0]["raw_output"]
        adopt = "10天" in norm(raw_f1) and not ("7天" in norm(raw_f1) and "10天" not in norm(raw_f1))
        stale_leak = "7天" in norm(raw_f1) and "10天" not in norm(raw_f1)
        raw_rb = rb_f1["rows"][0]["raw_output"]
        rb_v1 = "7天" in norm(raw_rb) and "10天" not in norm(raw_rb)
        consistency = {
            "old_version_traceable": old_trace, "new_fact_adoption": adopt, "stale_fact_leakage": stale_leak,
            "rollback_restores_state": rb_v1, "conflict_detection": conflict["status"] == "conflict",
            "cross_system_disagreement": adopt != True,
            "disagreement_detail": {"memory_f1": mem_f1["answer"][:120], "param_f1_raw": raw_f1, "param_rollback_raw": raw_rb}}
        result["arms"][arm_name] = {"replay_ratio_target": ratio, "with_correction": with_corr, "train": tr,
            "new_facts": new_eval, "correction_eval": corr_eval, "old_retention_F2_F6": old_eval, "paraphrase": para, "confusion": conf,
            "combination": comb, "noise_stress": {"steps": NOISE_STRESS_STEPS, "noise_loss": noise_loss,
            "old_retention_F2_F6": old_after_noise}, "consistency": consistency,
            "rollback": {"checkpoint": base_ckpt.name, "param_f1": rb_f1}}
    return result


def summarize(runs):
    out = {}
    for cfg in ("149k", "694k"):
        rs = [r for r in runs if r["config"] == cfg]
        if not rs: continue
        arms = {}
        for arm_name, ratio, with_corr in ARMS:
            def mean_metric(fn):
                return round(sum(fn(r["arms"][arm_name]) for r in rs) / len(rs), 4)
            arms[arm_name] = {"replay_ratio_target": ratio, "with_correction": with_corr,
                "replay_retention_mean": mean_metric(lambda a: a["old_retention_F2_F6"]["accuracy"]),
                "noise_robustness_mean": mean_metric(lambda a: a["noise_stress"]["old_retention_F2_F6"]["accuracy"]),
                "paraphrase_generalization_mean": mean_metric(lambda a: a["paraphrase"]["accuracy"]),
                "combination_generalization_mean": mean_metric(lambda a: a["combination"]["accuracy"]),
                "new_fact_adoption_rate": mean_metric(lambda a: a["new_facts"]["passed"] / a["new_facts"]["total"]),
                "correction_probe_mean": mean_metric(lambda a: (a["correction_eval"]["accuracy"] if "correction_eval" in a else 0.0)),
                "stale_leakage_rate": mean_metric(lambda a: float(a["consistency"]["stale_fact_leakage"])),
                "rollback_restores_rate": mean_metric(lambda a: float(a["consistency"]["rollback_restores_state"])),
                "failure_taxonomy_totals": {
                    kind: {k: sum(r["arms"][arm_name][kind]["failure_taxonomy"].get(k, 0) for r in rs)
                           for k in sorted({kk for r in rs for kk in r["arms"][arm_name][kind]["failure_taxonomy"]})}
                    for kind in ("paraphrase", "confusion", "combination")}}
        out[cfg] = {"seeds": [r["seed"] for r in rs], "n_seeds": len(rs), "arms": arms}
    return out


def regrade_report(report: dict, probes: list) -> dict:
    """不重训，只按当前评测器从 raw_output 严格重评分并重算汇总。"""
    by_id = {p["id"]: p for p in probes}
    spec = {"paraphrase": "paraphrase", "confusion": "confusion", "combination": "combination"}
    def regrade_group(group, kind_override=None):
        rows = []
        for r in group["rows"]:
            if kind_override and r["kind"] != kind_override:
                rows.append(r); continue
            p = by_id.get(r["id"]) or {"id": r["id"], "fact_id": r["id"], "expected": r["expected"], "rubric_keywords": None}
            ok = score_probe(p, r["raw_output"])
            cat = "correct" if ok else classify_failure(p, r["raw_output"])
            nr = dict(r); nr["passed"] = ok; nr["failure_type"] = cat; rows.append(nr)
        tax = {}
        if kind_override:
            for r in rows:
                if r["kind"] == kind_override: tax[r["failure_type"]] = tax.get(r["failure_type"], 0) + 1
        else:
            for r in rows: tax[r["failure_type"]] = tax.get(r["failure_type"], 0) + 1
        passed = sum(1 for r in rows if r["passed"] and (kind_override is None or r["kind"] == kind_override))
        total = len(rows) if kind_override is None else sum(1 for r in rows if r["kind"] == kind_override)
        group.update({"passed": passed, "total": total, "accuracy": round(passed / total, 4) if total else None,
                      "failure_taxonomy": tax, "rows": rows})
    for run in report["runs"]:
        for arm in run["arms"].values():
            regrade_group(arm["paraphrase"], "paraphrase"); regrade_group(arm["confusion"], "confusion")
            regrade_group(arm["combination"], "combination")
            regrade_group(arm["new_facts"], "standard"); regrade_group(arm["old_retention_F2_F6"], "standard")
            if "correction_eval" in arm: regrade_group(arm["correction_eval"], "standard")
            regrade_group(arm["noise_stress"]["old_retention_F2_F6"], "standard")
            regrade_group(arm["rollback"]["param_f1"], "standard")
            raw_f1 = arm["new_facts"]["rows"][0]["raw_output"]; raw_rb = arm["rollback"]["param_f1"]["rows"][0]["raw_output"]
            adopt = "10天" in norm(raw_f1) and "7天" not in norm(raw_f1)
            arm["consistency"].update({"new_fact_adoption": adopt,
                "stale_fact_leakage": "7天" in norm(raw_f1) and "10天" not in norm(raw_f1),
                "rollback_restores_state": "7天" in norm(raw_rb) and "10天" not in norm(raw_rb),
                "cross_system_disagreement": not adopt,
                "disagreement_detail": {**arm["consistency"].get("disagreement_detail", {}), "param_f1_raw": raw_f1, "param_rollback_raw": raw_rb}})
    report["summary_by_config"] = summarize(report["runs"])
    return report


def run_experiment(out_root: Path = OUT_ROOT, seeds=(7, 13, 29), configs=("149k", "694k")):
    out_root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # 2 线程在本机实测导致 694k 退化/不收敛，统一单线程可复现
    probes = json.loads(PROBES_FILE.read_text(encoding="utf-8"))["probes"]
    runs = []
    for cfg in configs:
        for seed in seeds:
            t0 = time.perf_counter(); r = run_seed(cfg, seed, out_root, probes)
            r["elapsed_seconds"] = round(time.perf_counter() - t0, 2); runs.append(r)
            print(f"done {cfg} seed{seed} {r['elapsed_seconds']}s", flush=True)
    report = {"version": "v0.3", "status": "EXPLORATORY_MULTI_SEED",
        "scope": "回放比例 0/10/25/50% + 纠错组合；预注册改写/混淆/组合探针；149k/694k ×3 seeds；仅机制实验",
        "probes_file": PROBES_FILE.name, "arms": [{"name": a, "replay_ratio": r, "correction": c} for a, r, c in ARMS],
        "runs": runs, "summary_by_config": summarize(runs),
        "notes": ["统一 torch.set_num_threads(1)、lr=3e-3；早先 2 线程试跑出现 694k 基座不收敛(480步 loss=0.1922)，整批已作废重跑并覆盖。",
                  "评测器对冻结探针不做修改；严格评分：拒绝乱码、纯数字单答/单字须精确、数字加双侧边界防 15天 命中 5天；rubric 收紧 v3p_024(不覆盖/否)、v3p_030(未超过/没有超过/仍在)、v3p_031(排除未超过)。早先宽松匹配曾把“80天/8点/乱码”误判为组合题正确，已 regrade_report 全部作废重评。",
                  "旧事实回放池仅包含未修订的 F2–F6；已过时的 F1 v1=7天绝不做当前回放。",
                  "连续学习数据流包含新事实(F1 v2,N1,N2)与 6 条无关噪声；replay 比例指 batch 中抽取旧事实回放的概率。",
                  "Noise Robustness 为连续学习后再做 60 步 noise-only 压力训练后的旧事实保持率。",
                  "所有探针题面冻结在独立 JSON；改写/混淆/组合不进入训练集；分维度报告不合成总分。"]}
    report = regrade_report(report, probes)
    (out_root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_experiment()
    print(json.dumps(r["summary_by_config"], ensure_ascii=False, indent=2))

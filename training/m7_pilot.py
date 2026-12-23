"""M7 CPU 极小三通道 vs 参数匹配 vanilla 试点（仅工程验证，不是正式架构结论）。"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import torch
from training.data import PackedSplit, load_export
from training.tokenizer import ByteTokenizer
from training.three_channel_gpt import ThreeChannelConfig, make_matched_pair

def _eval_nll(model, ds: PackedSplit) -> float:
    model.eval(); tot = 0.0; ntok = 0
    with torch.no_grad():
        for i in range(len(ds)):
            b = ds.collate([ds[i]])
            _, loss = model(b["input_ids"], b["labels"])
            k = int((b["labels"] != -100).sum())
            tot += float(loss) * k; ntok += k
    model.train()
    return tot / max(1, ntok)

def run_pilot(*, dataset_path: Path | str, out_path: Path | str, steps: int = 120, seeds=(7, 13, 21), eval_every: int | None = None, vanilla_steps_multiplier: float = 1.0):
    ds_path = Path(dataset_path)
    export = load_export(ds_path); tok = ByteTokenizer()
    base = ThreeChannelConfig(max_seq_len=512)
    train_ds = PackedSplit(export["splits"]["train"], tok, base.max_seq_len)
    val_ds = PackedSplit(export["splits"]["val"], tok, base.max_seq_len)
    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        tri, van, info = make_matched_pair(base)
        # 同 seed 下两模型共享同一批 minibatch 索引序列
        g = torch.Generator().manual_seed(seed)
        van_steps = max(1, int(round(steps * float(vanilla_steps_multiplier))))
        batches = [[int(x) for x in torch.randint(0, len(train_ds), (4,), generator=g)] for _ in range(max(steps, van_steps))]
        for name, model in (("three_channel", tri), ("vanilla_matched", van)):
            model_steps = steps if name == "three_channel" else van_steps
            torch.manual_seed(seed)
            # 重新初始化会改变同 seed 模型；仅用当前模型；优化器独立
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=model_steps)
            t0 = time.perf_counter(); last = None; model.train()
            curve = []
            for si, b in enumerate(batches[:model_steps], start=1):
                batch = train_ds.collate([train_ds[int(i)] for i in b])
                _, loss = model(batch["input_ids"], batch["labels"])
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
                last = float(loss.item())
                if eval_every and (si % eval_every == 0 or si == model_steps):
                    curve.append({"step": si, "val_answer_nll": round(_eval_nll(model, val_ds), 6)})
            elapsed = time.perf_counter() - t0
            val = _eval_nll(model, val_ds)
            n_params = sum(p.numel() for p in model.parameters())
            results.append({"seed": seed, "model": name, "n_params": n_params, "steps": model_steps,
                            "final_train_batch_loss": round(last, 6), "val_answer_nll": round(val, 6),
                            "val_bits_per_token": round(val / math.log(2), 6), "elapsed_s": round(elapsed, 3),
                            "eval_curve": curve})
    # 配对差值（tri - vanilla；负值=三通道更好）
    pairs = []
    for seed in seeds:
        t = next(r for r in results if r["seed"] == seed and r["model"] == "three_channel")
        v = next(r for r in results if r["seed"] == seed and r["model"] == "vanilla_matched")
        pairs.append({"seed": seed, "val_nll_delta_tri_minus_vanilla": round(t["val_answer_nll"] - v["val_answer_nll"], 6),
                      "time_ratio_tri_over_vanilla": round(t["elapsed_s"] / max(1e-9, v["elapsed_s"]), 3)})
    report = {
        "format": "ontomesh-m7-cpu-pilot/1", "status": "CPU_PILOT_ONLY_NOT_FORMAL_M7",
        "dataset": str(ds_path), "train_samples": len(train_ds), "val_samples": len(val_ds),
        "config": base.to_dict(), "steps": steps, "seeds": list(seeds), "eval_every": eval_every, "vanilla_steps_multiplier": vanilla_steps_multiplier, "results": results, "paired": pairs,
        "note": "2 核 CPU 极小规模(约0.2M级)/120或指定步数/仅8条val的工程试点；不满足正式 M7 的 GPU 规模、步数与统计要求，不能作为架构优越性结论；上游 1.35M/15000步已得负结果，本试点不改变封存结论。",
    }
    p = Path(out_path)
    if p.exists(): raise FileExistsError(f"输出已存在，拒绝覆盖: {p}")
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

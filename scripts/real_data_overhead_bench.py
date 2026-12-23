#!/usr/bin/env python3
"""真实数据（ontomesh-research v0.3.0）+ 评估生成开销测量 v0.1。

分阶段计时：数据准备、训练、验证 loss、验证集 greedy 生成评估、checkpoint 保存；报告总有效吞吐。
合成推理能力不作结论——Tiny GPT 仅工程测量。输出 data/cpu_pilot/real-data-overhead-v0.1.json。
"""
from __future__ import annotations
import hashlib, json, os, resource, sys, tempfile, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.data import PackedSplit, item_texts, load_export
from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters
from training.tokenizer import ByteTokenizer, EOS_ID

DATA = ROOT / "data/ontomesh-research_v0.3.0.json"
OUT = ROOT / "data/cpu_pilot/real-data-overhead-v0.1.json"


@torch.no_grad()
def greedy_answer(model, tok, prompt, max_new_tokens=16):
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(x, max_new_tokens=max_new_tokens, eos_id=EOS_ID)
    return tok.decode(out[0, len(ids):].tolist())


def main() -> int:
    torch.set_num_threads(os.cpu_count() or 1)
    torch.manual_seed(7)
    t_all = time.perf_counter()
    # 1) 数据准备
    t0 = time.perf_counter()
    export = load_export(DATA)
    tok = ByteTokenizer()
    cfg = TinyGPTConfig(vocab_size=259, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=1024, dropout=0.0)
    max_len = 256
    train_ds = PackedSplit(export["splits"]["train"], tok, max_len)
    val_ds = PackedSplit(export["splits"]["val"], tok, max_len)
    test_ds = PackedSplit(export["splits"]["test"], tok, max_len)
    model = TinyGPT(cfg); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    t_prepare = time.perf_counter() - t0
    # 2) 训练 40 步（B=4）
    steps, B = 40, 4
    rng = torch.Generator().manual_seed(7)
    idxs = list(range(len(train_ds)))
    t0 = time.perf_counter(); total_input_tokens = 0; total_supervised_tokens = 0
    for step in range(steps):
        batch = train_ds.collate([train_ds[idxs[int(torch.randint(0, len(idxs), (1,), generator=rng))]] for _ in range(B)])
        opt.zero_grad(set_to_none=True)
        _, loss = model(batch["input_ids"], batch["labels"])
        loss.backward(); opt.step()
        total_input_tokens += int(batch["input_ids"].numel())
        total_supervised_tokens += int((batch["labels"] != -100).sum())
    t_train = time.perf_counter() - t0
    # 3) 验证 loss（val 8）
    t0 = time.perf_counter(); model.eval(); val_losses = []
    with torch.no_grad():
        for i in range(len(val_ds)):
            b = val_ds.collate([val_ds[i]])
            _, l = model(b["input_ids"], b["labels"]); val_losses.append(float(l.detach()))
    t_val_loss = time.perf_counter() - t0
    # 4) 生成评估（val 8，每条 greedy 最多 16 token）
    t0 = time.perf_counter(); generations = []; gen_tokens = 0
    for item in export["splits"]["val"]:
        prompt, _ = item_texts(item)
        ans = greedy_answer(model, tok, prompt, max_new_tokens=16)
        generations.append({"id": item["id"], "generated_bytes": len(tok.encode(ans))}); gen_tokens += len(tok.encode(ans.strip()))
    t_generate = time.perf_counter() - t0
    # 5) checkpoint
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.pt"
        t0 = time.perf_counter()
        torch.save({"model_config": cfg.to_dict(), "model_state": model.state_dict(), "optimizer_state": opt.state_dict(), "step": steps}, p)
        t_ckpt = time.perf_counter() - t0; ckpt_mb = p.stat().st_size / 1024 / 1024
    total = time.perf_counter() - t_all
    report = {"version": "v0.1", "generated_at": "2026-12-22", "dataset": {
        "file": DATA.name, "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "splits": {"train": len(export["splits"]["train"]), "val": len(export["splits"]["val"]), "test": len(export["splits"]["test"])},
        "note": "test 9 未参与本轮测量（仅最终评估使用）；本轮用 val8 做验证与生成。"},
        "config": {"params": count_parameters(model), "model_config": cfg.to_dict(), "max_seq_len": max_len,
                   "steps": steps, "batch_size": B, "generation_max_new_tokens": 16, "greedy": True},
        "phase_seconds": {"data_prepare": round(t_prepare, 4), "train": round(t_train, 4),
                          "validation_loss": round(t_val_loss, 4), "generation_eval": round(t_generate, 4),
                          "checkpoint_save": round(t_ckpt, 4), "total_pipeline": round(total, 4)},
        "phase_share_pct": {k: round(v / max(1e-9, total) * 100, 2) for k, v in
                            {"data_prepare": t_prepare, "train": t_train, "validation_loss": t_val_loss,
                             "generation_eval": t_generate, "checkpoint_save": t_ckpt}.items()},
        "training": {"steps": steps, "batch_size": B, "total_input_tokens": total_input_tokens,
                     "total_supervised_tokens": total_supervised_tokens,
                     "train_tokens_per_second": round(total_input_tokens / max(1e-9, t_train), 1),
                     "effective_tokens_per_second_with_all_overhead": round(total_input_tokens / max(1e-9, total), 1)},
        "validation": {"loss_mean": round(sum(val_losses) / len(val_losses), 4) if val_losses else None,
                       "generated_samples": len(generations), "generated_bytes": sum(g["generated_bytes"] for g in generations),
                       "generation_bytes_per_second": round(sum(g["generated_bytes"] for g in generations) / max(1e-9, t_generate), 1)},
        "checkpoint": {"size_mb": round(ckpt_mb, 3), "save_seconds": round(t_ckpt, 4)},
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "limits": ["只做 40 步短训练、val8；Tiny GPT 输出不作能力/质量结论。",
                   "真实数据长度与截断会改变每 batch 有效 token 数与吞吐；这里 max_len=256 下实测。"]}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

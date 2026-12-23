#!/usr/bin/env python3
"""CPU 训练能力边界探针（仅测工程吞吐/内存，不评估认知能力，不下载权重）。

对 3 个从零初始化的小型因果 Transformer 配置各执行 1 次前向+反向+AdamW 更新，
记录参数量、耗时、tokens/s 与进程峰值 RSS。合成 token 仅用于测量，不代表学习效果。
输出：data/cpu_pilot/cpu-capacity-v0.1.json
"""
from __future__ import annotations
import json, os, platform, resource, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters

OUT = ROOT / "data/cpu_pilot/cpu-capacity-v0.1.json"
CONFIGS = {
    "smoke_96k": TinyGPTConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=192),
    "small_588k_d128_l4": TinyGPTConfig(d_model=128, n_layers=4, n_heads=4, ffn_dim=256, max_seq_len=192),
    "small_1p87m_d192_l6": TinyGPTConfig(d_model=192, n_layers=6, n_heads=6, ffn_dim=384, max_seq_len=192),
}


def main() -> int:
    torch.set_num_threads(os.cpu_count() or 1)
    torch.manual_seed(7)
    rows = []
    B, T = 2, 64
    for name, cfg in CONFIGS.items():
        model = TinyGPT(cfg)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randint(0, cfg.vocab_size, (B, T))
        y = torch.randint(0, cfg.vocab_size, (B, T))
        opt.zero_grad(set_to_none=True)
        logits, loss = model(x, y)
        loss.backward(); opt.step()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits, loss = model(x, y)
        loss.backward(); opt.step()
        dt = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rows.append({"config": name, "params": n_params, "batch_size": B, "seq_len": T,
                     "step_seconds": round(dt, 3), "tokens_per_second": round(B * T / dt, 1),
                     "peak_rss_mb": round(rss_mb, 1), "step": "forward+backward+AdamW(1 step)",
                     "purpose": "engineering_capacity_only", "cognitive_learning_claim": "none"})
        del model, opt, logits, loss
    report = {"version": "v0.1", "generated_at": "2026-12-22", "environment": {
        "cpu_count": os.cpu_count(), "torch": torch.__version__, "platform": platform.platform()},
        "notes": ["合成随机 token 仅用于测工程吞吐与内存，不用于任何能力/学习结论。",
                  "单次 step 测量，非基准保证；受线程数、内存带宽、调度影响。",
                  "本轮不下载预训练权重、不训练真实模型。"],
        "results": rows}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in rows:
        print(f"{r['config']}: {r['params']:,} params, {r['step_seconds']}s/step, {r['tokens_per_second']} tok/s, peak RSS {r['peak_rss_mb']} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

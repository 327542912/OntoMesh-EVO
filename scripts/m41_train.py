#!/usr/bin/env python3
"""M4.1 CPU 蒸馏管线冒烟训练：TinyGPT + 已审核导出数据集。默认 smoke（~0.15M 参数）。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.train import TrainConfig, run_train  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "data" / "ontomesh-research_v0.2.0.json"))
    ap.add_argument("--out-root", default=str(ROOT / "data" / "m41_runs"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--preset", default="smoke", choices=["smoke", "30m"])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--resume", default=None, help="从 checkpoint 续训（例如 data/m41_runs/<run>/checkpoints/latest.pt）")
    a = ap.parse_args()
    if a.preset == "30m":
        print("警告：30m 预设约 26.4M 参数；当前 2 核/4GB 机器仅作配置/单步冒烟，不是可行的正式训练目标。", file=sys.stderr)
    cfg = TrainConfig(seed=a.seed, steps=a.steps, batch_size=a.batch_size, lr=a.lr,
                      eval_every=a.eval_every, max_seq_len_override=a.max_seq_len)
    m = run_train(dataset_path=a.dataset, out_root=a.out_root, run_name=a.run_name,
                  preset=a.preset, train_cfg=cfg, resume_from=a.resume)
    print(json.dumps({k: m.get(k) for k in ("run_name", "status", "preset", "n_params", "steps_done",
                                            "final_loss", "elapsed_s", "latest_checkpoint", "latest_checkpoint_sha256")},
                     ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

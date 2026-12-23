#!/usr/bin/env python3
"""M5-C Qwen3 SFT/LoRA 训练 CLI（仅加载显式本地模型目录，绝不自动下载；不写真实研究库）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.lora import LoRAConfig  # noqa: E402
from training.qwen_lora import DEFAULT_QWEN_TARGETS, QwenLoraError, run_qwen_sft_lora  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="本地 HuggingFace 模型目录（必须已存在，不会下载）")
    ap.add_argument("--sft-dir", required=True, help="冻结 SFT 目录（含 manifest.json + train_v0.1.jsonl）")
    ap.add_argument("--out-root", default=str(ROOT / "data" / "m5c_qwen_lora_runs"))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--eval-every", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--target-modules", default=",".join(DEFAULT_QWEN_TARGETS))
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--skip-base-digest", action="store_true",
                    help="大模型底座内存/时间不足时可跳过全参数摘要（仍强制 requires_grad=False）")
    a = ap.parse_args()
    targets = tuple(x.strip() for x in a.target_modules.split(",") if x.strip())
    try:
        out = run_qwen_sft_lora(
            model_dir=a.model_dir, sft_dir=a.sft_dir, out_root=a.out_root, run_name=a.run_name,
            lora_cfg=LoRAConfig(rank=a.rank, alpha=a.alpha, dropout=a.dropout, target_modules=targets),
            steps=a.steps, batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay,
            seed=a.seed, eval_every=a.eval_every, verify_base_digest=not a.skip_base_digest,
            dtype=a.dtype,
        )
    except (FileExistsError, QwenLoraError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
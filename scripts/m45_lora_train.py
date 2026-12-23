#!/usr/bin/env python3
"""M4.5/M5-C CPU LoRA 训练与评估 CLI（TinyGPT 底座；不改真实研究库）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.lora import LoRAConfig  # noqa: E402
from training.lora_train import (compare_base_and_lora, evaluate_lora_checkpoint,  # noqa: E402
                                 run_lora_train)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="冻结导出数据集，例如 data/ontomesh-research_v0.3.0.json")
    ap.add_argument("--base-checkpoint", required=True, help="底座 TinyGPT checkpoint 路径")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="冻结底座并训练 LoRA adapter 到全新 run 目录")
    tr.add_argument("--out-root", default=str(ROOT / "data" / "m45_lora_runs"))
    tr.add_argument("--run-name", required=True)
    tr.add_argument("--steps", type=int, default=300)
    tr.add_argument("--batch-size", type=int, default=4)
    tr.add_argument("--lr", type=float, default=3e-3)
    tr.add_argument("--weight-decay", type=float, default=0.0)
    tr.add_argument("--seed", type=int, default=7)
    tr.add_argument("--eval-every", type=int, default=100)
    tr.add_argument("--rank", type=int, default=8)
    tr.add_argument("--alpha", type=float, default=16.0)
    tr.add_argument("--dropout", type=float, default=0.0)
    tr.add_argument("--target-modules", default="qkv,proj,fc1,fc2")
    ev = sub.add_parser("eval", help="加载底座+adapter 评估 val/test")
    ev.add_argument("--adapter-dir", required=True)
    ev.add_argument("--max-new-tokens", type=int, default=48)
    ev.add_argument("--out", default=None)
    cmp = sub.add_parser("compare", help="同底座同解码参数下 base vs LoRA 对照")
    cmp.add_argument("--adapter-dir", required=True)
    cmp.add_argument("--max-new-tokens", type=int, default=48)
    cmp.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.cmd == "train":
        targets = tuple(x.strip() for x in a.target_modules.split(",") if x.strip())
        cfg = LoRAConfig(rank=a.rank, alpha=a.alpha, dropout=a.dropout, target_modules=targets)
        out = run_lora_train(dataset_path=a.dataset, base_checkpoint=a.base_checkpoint,
                             out_root=a.out_root, run_name=a.run_name, lora_cfg=cfg,
                             steps=a.steps, batch_size=a.batch_size, lr=a.lr,
                             weight_decay=a.weight_decay, seed=a.seed, eval_every=a.eval_every)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif a.cmd == "eval":
        out = evaluate_lora_checkpoint(base_checkpoint=a.base_checkpoint, adapter_dir=a.adapter_dir,
                                       dataset_path=a.dataset, max_new_tokens=a.max_new_tokens)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"step": out["step"], "val": out["val"]["metrics"],
                          "test": out["test"]["metrics"], "note": out["note"]}, ensure_ascii=False, indent=2))
    else:
        out = compare_base_and_lora(base_checkpoint=a.base_checkpoint, adapter_dir=a.adapter_dir,
                                    dataset_path=a.dataset, max_new_tokens=a.max_new_tokens)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        s = {"base": {"val": out["base"]["val"]["metrics"], "test": out["base"]["test"]["metrics"]},
             "lora": {"val": out["lora"]["val"]["metrics"], "test": out["lora"]["test"]["metrics"]},
             "note": out["note"]}
        print(json.dumps(s, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
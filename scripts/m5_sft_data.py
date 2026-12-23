#!/usr/bin/env python3
"""M5-C 冻结 Qwen SFT 数据构建/校验 CLI（只读本地 tokenizer 快照，不加载模型、不写真实库）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.sft_dataset import DATASET_PATH, build_sft_dataset, verify_sft_dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="构建不可变 SFT 冻结目录")
    b.add_argument("--dataset", default=str(ROOT / DATASET_PATH))
    b.add_argument("--tokenizer-dir", default=str(ROOT / "data/student_eval/tokenizer_snapshots/qwen3_0_6b"))
    b.add_argument("--out", required=True)
    b.add_argument("--max-seq-len", type=int, default=1024)
    b.add_argument("--model-key", default="qwen3_0_6b")
    v = sub.add_parser("verify", help="校验冻结目录完整性与掩码")
    v.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        try:
            out = build_sft_dataset(dataset_path=a.dataset, tokenizer_dir=a.tokenizer_dir, out_dir=a.out,
                                    max_seq_len=a.max_seq_len, model_key=a.model_key)
        except (FileExistsError, ValueError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            return 2
        print(json.dumps({"ok": True, "out": a.out, "manifest": out}, ensure_ascii=False, indent=2))
        return 0
    out = verify_sft_dataset(a.out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
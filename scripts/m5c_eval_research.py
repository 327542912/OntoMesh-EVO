#!/usr/bin/env python3
"""M5-C Qwen3 在冻结研究数据集 val/test 上的机械评估 CLI（仅本地模型目录，不联网、不写真实库）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.qwen_adapter import QwenProbeAdapter  # noqa: E402
from training.qwen_research_eval import evaluate_qwen_research  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dataset", default=str(ROOT / "data/ontomesh-research_v0.3.0.json"))
    ap.add_argument("--splits", default="val", help="逗号分隔，如 val 或 val,test")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    splits = tuple(x.strip() for x in a.splits.split(",") if x.strip())
    ad = QwenProbeAdapter(model_dir=a.model_dir, model_id=a.model_id, adapter_dir=a.adapter_dir, dtype=a.dtype)
    rep = evaluate_qwen_research(adapter=ad, dataset_path=a.dataset, splits=splits,
                                 max_new_tokens=a.max_new_tokens, out_path=a.out)
    print(json.dumps({"ok": True, "out": a.out, "adapter_id": rep["adapter_id"],
                      "splits": {k: v["metrics"] for k, v in rep["splits"].items()}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
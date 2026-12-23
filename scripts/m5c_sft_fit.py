#!/usr/bin/env python3
"""M5-C 冻结 train64 拟合评估 CLI（本地模型，不联网、不写真实研究库）。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.qwen_adapter import QwenProbeAdapter  # noqa: E402
from training.qwen_sft_fit_eval import evaluate_sft_fitting  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--sft-dir", default=str(ROOT / "data/student_eval/m5c_sft_v0.1"))
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ad = QwenProbeAdapter(model_dir=a.model_dir, model_id=a.model_id, adapter_dir=a.adapter_dir, dtype=a.dtype)
    rep = evaluate_sft_fitting(adapter=ad, sft_dir=a.sft_dir, out_path=a.out)
    print(json.dumps({"ok": True, "out": a.out, "avg_nll_per_token": rep["avg_nll_per_token"],
                      "token_accuracy": rep["token_accuracy"], "elapsed_s": rep["elapsed_s"]}, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

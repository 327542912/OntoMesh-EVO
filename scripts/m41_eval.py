#!/usr/bin/env python3
"""M4.1 评估 CLI：加载 checkpoint，对 val/test 贪婪生成并计算 exact_match / non_empty。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.eval import evaluate_export, save_eval  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", default=str(ROOT / "data" / "ontomesh-research_v0.2.0.json"))
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--out", default=None, help="可选保存完整评估 JSON 路径")
    a = ap.parse_args()
    rep = evaluate_export(checkpoint=a.checkpoint, dataset_path=a.dataset, max_new_tokens=a.max_new_tokens)
    if a.out:
        save_eval(rep, a.out)
    out = {"checkpoint": rep["checkpoint"], "step": rep["step"],
           "val": rep["val"]["metrics"], "test": rep["test"]["metrics"],
           "note": rep["note"]}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

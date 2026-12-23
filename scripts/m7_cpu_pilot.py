#!/usr/bin/env python3
"""M7 CPU 极小试点 CLI：三通道 vs 参数匹配 vanilla（非正式 M7）。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from training.m7_pilot import run_pilot
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default=str(ROOT / "data/ontomesh-research_v0.3.0.json"))
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=120)
ap.add_argument("--eval-every", type=int, default=None)
ap.add_argument("--vanilla-steps-multiplier", type=float, default=1.0)
a = ap.parse_args()
r = run_pilot(dataset_path=a.dataset, out_path=a.out, steps=a.steps, eval_every=a.eval_every, vanilla_steps_multiplier=a.vanilla_steps_multiplier)
print(json.dumps({"ok": True, "out": a.out, "paired": r["paired"], "results": [(x["seed"], x["model"], x["n_params"], x["val_answer_nll"], x["elapsed_s"]) for x in r["results"]]}, ensure_ascii=False, indent=2))

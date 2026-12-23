#!/usr/bin/env python3
"""M5-B/M5-C 中文探针评估 CLI（当前仅开放确定性 stub；真实模型适配器接入后才能作基线）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.probe_eval import (PROBE_PATH, DeterministicStubAdapter, ProbeEvalError,  # noqa: E402
                                 run_probe_eval, verify_probe_eval)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="按冻结解码协议执行 36 题并留档原始输出")
    r.add_argument("--probe", default=str(ROOT / PROBE_PATH))
    r.add_argument("--adapter", required=True, choices=["stub", "qwen-local"],
                   help="stub 仅协议冒烟；qwen-local 加载显式本地模型目录（可配 --adapter-dir）")
    r.add_argument("--model-dir", default=None, help="qwen-local 必填：本地模型目录，绝不联网下载")
    r.add_argument("--adapter-dir", default=None, help="可选：本地 LoRA adapter 目录（M5-C 后评估）")
    r.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    r.add_argument("--out-dir", required=True)
    r.add_argument("--run-name", required=True)
    r.add_argument("--model-id", required=True)
    v = sub.add_parser("verify", help="校验评估产物完整性与行数")
    v.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        try:
            if a.adapter == "stub":
                ad = DeterministicStubAdapter()
                extra = {"adapter_source": "scripts/m5_probe_eval.py:stub"}
            else:
                if not a.model_dir:
                    raise ProbeEvalError("--adapter qwen-local 必须提供 --model-dir（不会自动下载）")
                from training.qwen_adapter import QwenProbeAdapter
                ad = QwenProbeAdapter(model_dir=a.model_dir, model_id=a.model_id,
                                      adapter_dir=a.adapter_dir, dtype=a.dtype)
                extra = {"adapter_source": "scripts/m5_probe_eval.py:qwen-local", **ad.metadata()}
            rep = run_probe_eval(probe_path=a.probe, adapter=ad,
                                 out_dir=a.out_dir, run_name=a.run_name, model_id=a.model_id,
                                 extra_metadata=extra)
        except (FileExistsError, ProbeEvalError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            return 2
        print(json.dumps({"ok": True, "run_name": rep["run_name"],
                          "adapter_is_real_model": rep["adapter_is_real_model"],
                          "raw_outputs_sha256": rep["raw_outputs_sha256"],
                          "per_dimension": rep["per_dimension"],
                          "stability": {k: v for k, v in rep["stability"].items() if k != "groups"}},
                         ensure_ascii=False, indent=2))
        return 0
    res = verify_probe_eval(a.out_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
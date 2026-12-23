#!/usr/bin/env python3
"""M8.2 模型准入检查：空登记表时明确拒绝任何模型；不启动推理服务。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from deployment.model_admission import evaluate_model_admission, load_production_registry  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=str(ROOT / "data/product/production_model_registry_v0.1.json"))
    ap.add_argument("--model-id", default="")
    a = ap.parse_args()
    reg = load_production_registry(a.registry)
    out = {"registry": a.registry, "approved_count": len(reg["approved_models"])}
    if a.model_id:
        out["decision"] = evaluate_model_admission(a.registry, a.model_id, base_dir=ROOT)
    else:
        out["status"] = "NO_PRODUCTION_MODEL_SELECTED" if not reg["approved_models"] else "MODELS_REGISTERED"
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if a.model_id and not out["decision"]["admitted"]:
        return 1
    return 0
if __name__ == "__main__":
    raise SystemExit(main())

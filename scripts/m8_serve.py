#!/usr/bin/env python3
"""M8.6 本地服务启动闸门：预检未通过/无已准入模型时拒绝绑定端口。"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from memory.product_database import product_db_status  # noqa: E402
from deployment.model_admission import load_production_registry, evaluate_model_admission, select_default_model_id  # noqa: E402
from deployment.runtime_bridge import DeploymentRuntime  # noqa: E402
from deployment.local_service import LocalAPIServer, LocalServiceError  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-db", default=str(ROOT/"data/ontomesh_evo.db"))
    ap.add_argument("--product-db", default=str(ROOT/"data/product/ontomesh_product_v0.1.db"))
    ap.add_argument("--registry", default=str(ROOT/"data/product/production_model_registry_v0.1.json"))
    ap.add_argument("--model-id", default="")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    pstatus = product_db_status(a.product_db)
    if not pstatus.get("ok"):
        print("REFUSED: product db not ok"); return 2
    reg = load_production_registry(a.registry)
    if not reg["approved_models"]:
        print("REFUSED: NO_PRODUCTION_MODEL_SELECTED"); return 2
    model_id = a.model_id or select_default_model_id(a.registry)
    dec = evaluate_model_admission(a.registry, model_id, base_dir=ROOT)
    if not dec.get("admitted"):
        print(f"REFUSED: {dec.get('code')}"); return 2
    token = os.environ.get("ONTOMESH_API_TOKEN", "")
    if len(token) < 32:
        print("REFUSED: ONTOMESH_API_TOKEN missing or shorter than 32 chars"); return 2
    try:
        bridge = DeploymentRuntime(research_db_path=a.research_db, product_db_path=a.product_db,
                                   registry_path=a.registry, model_id=model_id, base_dir=ROOT)
        bridge.start()
        srv = LocalAPIServer(bridge, token=token, host="127.0.0.1", port=a.port)
    except (LocalServiceError, Exception) as exc:
        print(f"REFUSED: {type(exc).__name__}: {exc}"); return 2
    print(f"LISTENING http://127.0.0.1:{srv.address[1]} model={model_id}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0
if __name__ == "__main__":
    raise SystemExit(main())

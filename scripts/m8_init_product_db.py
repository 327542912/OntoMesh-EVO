#!/usr/bin/env python3
"""M8.1：创建/核验独立产品数据库。拒绝覆盖、拒绝指向真实研究库、不启动服务。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from memory.product_database import create_product_database, product_db_status  # noqa: E402
RESEARCH_DB = ROOT / "data/ontomesh_evo.db"

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data/product/ontomesh_product_v0.1.db"))
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--manifest-out", default=None)
    a = ap.parse_args()
    path = Path(a.db)
    res = product_db_status(path) if a.verify_only else create_product_database(path, research_db_path=RESEARCH_DB)
    if a.manifest_out:
        out = Path(a.manifest_out)
        if out.exists(): raise SystemExit(f"manifest 已存在，拒绝覆盖: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1
if __name__ == "__main__":
    raise SystemExit(main())

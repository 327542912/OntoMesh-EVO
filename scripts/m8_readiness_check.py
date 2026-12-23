#!/usr/bin/env python3
"""M8.5 上线预检：核对研究库只读、产品库隔离、备份可验、模型准入；不启动服务。"""
from __future__ import annotations
import argparse, hashlib, json, sqlite3, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from memory.product_database import product_db_status  # noqa: E402
from deployment.model_admission import load_production_registry, evaluate_model_admission  # noqa: E402
from deployment.backup_restore import verify_backup, sha256_file  # noqa: E402

def _research(path: Path):
    if not path.is_file(): return {"exists": False, "ok": False}
    with sqlite3.connect("file:" + str(path.resolve()) + "?mode=ro", uri=True) as c:
        ok = c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        ver = int(c.execute("PRAGMA user_version").fetchone()[0])
        n = c.execute("SELECT count(*) FROM knowledge_events").fetchone()[0] if ver >= 1 else None
    return {"exists": True, "ok": bool(ok), "schema_version": ver, "sha256": sha256_file(path),
            "knowledge_events": n, "readonly_expected": True}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-db", default=str(ROOT/"data/ontomesh_evo.db"))
    ap.add_argument("--product-db", default=str(ROOT/"data/product/ontomesh_product_v0.1.db"))
    ap.add_argument("--registry", default=str(ROOT/"data/product/production_model_registry_v0.1.json"))
    ap.add_argument("--backup-manifest", action="append", default=[])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    research = _research(Path(a.research_db))
    product = product_db_status(Path(a.product_db))
    reg = load_production_registry(a.registry)
    approved = sorted(reg["approved_models"])
    admission = [evaluate_model_admission(a.registry, m, base_dir=ROOT) for m in approved]
    if not approved:
        model_state = {"production_model_ready": False, "code": "NO_PRODUCTION_MODEL_SELECTED"}
    else:
        ok = any(x.get("admitted") for x in admission)
        model_state = {"production_model_ready": ok, "code": "ADMITTED" if ok else "MODEL_NOT_ADMITTED",
                       "decisions": admission}
    backups = []
    for mf in a.backup_manifest:
        p = Path(mf); bp = p.with_name(p.name.replace(".manifest.json", "")) if p.name.endswith(".manifest.json") else p
        # 通过 manifest 内部 backup_path 核验
        try:
            md = json.loads(p.read_text(encoding="utf-8")); bp = Path(md.get("backup_path", bp))
            backups.append({"manifest": str(p), **verify_backup(bp, p)})
        except Exception as exc:
            backups.append({"manifest": str(p), "ok": False, "reason": str(exc)})
    checks = {
        "research_db_ok": research.get("ok") is True and research.get("schema_version") == 7,
        "product_db_ok": product.get("ok") is True,
        "backups_ok": all(b.get("ok") for b in backups) if backups else None,
        "production_model_ready": model_state["production_model_ready"],
    }
    ready = checks["research_db_ok"] and checks["product_db_ok"] and checks["production_model_ready"] and checks["backups_ok"] is not False
    out = {"format": "ontomesh-m8-readiness/1", "deployment_ready": bool(ready),
           "blocked_reason": None if ready else ("NO_PRODUCTION_MODEL_SELECTED" if not checks["production_model_ready"] else "PREFLIGHT_CHECK_FAILED"),
           "checks": checks, "research_db": research, "product_db": product,
           "model": model_state, "backups": backups,
           "network_service_started": False, "note": "预检不启动服务；无已准入固定基线时禁止上线。"}
    if a.out:
        p = Path(a.out)
        if p.exists(): raise SystemExit(f"输出已存在，拒绝覆盖: {p}")
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(out, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if ready else 2
if __name__ == "__main__":
    raise SystemExit(main())

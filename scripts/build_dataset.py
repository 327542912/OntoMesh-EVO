#!/usr/bin/env python3
"""M3 端到端：DatasetBuilder → DataFilter → (人工批准) → DatasetRegistry 导出。
用法：python3 scripts/build_dataset.py [--db PATH] [--name NAME --version VER] [--approve] [--out out.json]
不带 --approve 时只跑到 PENDING_REVIEW（人工审核队列），不生成数据集。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cognitive.service import OntoMeshMemory  # noqa: E402
from core.config import Config, PROJECT_ROOT  # noqa: E402
from learning.data_filter import DataFilter  # noqa: E402
from learning.dataset_builder import DatasetBuilder  # noqa: E402
from learning.dataset_registry import DatasetRegistry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--name", default="ontomesh-seed")
    ap.add_argument("--version", default="v0.1")
    ap.add_argument("--approve", action="store_true", help="由本人（reviewer=user）批准全部 FILTER_PASSED 样本")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mem = OntoMeshMemory(Config(db_path=Path(a.db)) if a.db else Config.from_env())
    builder = DatasetBuilder(mem)
    samples = builder.build_all()
    print("built:", builder.save(samples))
    flt = DataFilter(mem)
    res = flt.run(samples)
    print(f"filter: total={res['total']} pending_review={res['pending_review']} rejected={res['rejected']}")
    for r in res["results"]:
        if not r.passed:
            print("  REJECT", r.sample_id, r.issues)
    if not a.approve:
        print("未带 --approve：样本停在 PENDING_REVIEW，等待人工审核。")
        return 0
    approved = []
    for r in res["results"]:
        if r.passed:
            approved.append(flt.review(r.sample_id, True, reviewer="user").id)
    reg = DatasetRegistry(mem)
    ds = reg.create(a.name, a.version, approved, seed=7)
    print("dataset:", json.dumps({k: ds[k] for k in ("id", "name", "version", "manifest_hash", "stats")}, ensure_ascii=False))
    print("verify:", reg.verify(ds["id"]) or "OK")
    payload = reg.export(ds["id"])
    out = Path(a.out) if a.out else PROJECT_ROOT / "data" / f"{a.name}_{a.version}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported -> {out}  digest={reg.export_digest(payload)[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

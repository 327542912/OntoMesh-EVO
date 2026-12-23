#!/usr/bin/env python3
"""M8.4 备份/核验/恢复 CLI：不修改源库；拒绝覆盖；恢复只到全新路径。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from deployment.backup_restore import backup_database, verify_backup, restore_backup, BackupError  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backup-product", "backup-research"):
        b = sub.add_parser(name); b.add_argument("--source", required=True); b.add_argument("--out", required=True); b.add_argument("--manifest", default=None)
    v = sub.add_parser("verify"); v.add_argument("--backup", required=True); v.add_argument("--manifest", required=True)
    r = sub.add_parser("restore"); r.add_argument("--backup", required=True); r.add_argument("--manifest", required=True); r.add_argument("--target", required=True); r.add_argument("--source", default=None)
    a = ap.parse_args()
    try:
        if a.cmd.startswith("backup-"):
            kind = "PRODUCT_DB" if a.cmd == "backup-product" else "RESEARCH_DB_READONLY_SNAPSHOT"
            res = backup_database(a.source, a.out, db_kind=kind, manifest_path=a.manifest)
        elif a.cmd == "verify":
            res = verify_backup(a.backup, a.manifest)
        else:
            res = restore_backup(a.backup, a.manifest, a.target, source_path=a.source)
    except (BackupError, FileExistsError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)); return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1

if __name__ == "__main__":
    raise SystemExit(main())

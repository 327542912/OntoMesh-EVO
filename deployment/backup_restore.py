"""M8.4 安全备份/核验/恢复：SQLite 在线备份、SHA256 清单、拒绝覆盖、恢复后完整性校验。

不修改源库（研究库与产品库均以只读 URI 打开）；恢复只写到全新目标路径。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

BACKUP_FORMAT = "ontomesh-db-backup/1"


class BackupError(RuntimeError):
    pass


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ro_connect(path: Path) -> sqlite3.Connection:
    uri = "file:" + quote(str(path.resolve())) + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _db_facts(conn: sqlite3.Connection) -> dict[str, Any]:
    integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
    tables = sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ))
    return {
        "integrity_ok": integrity == ["ok"],
        "integrity_result": integrity[:5],
        "application_id": int(conn.execute("PRAGMA application_id").fetchone()[0]),
        "schema_version": int(conn.execute("PRAGMA user_version").fetchone()[0]),
        "tables": tables,
    }


def backup_database(source_path: Path | str, backup_path: Path | str, *,
                    db_kind: str, manifest_path: Path | str | None = None) -> dict[str, Any]:
    """从一个只读连接做 SQLite 在线备份到全新路径，并写不可覆盖 manifest。"""
    src_p = Path(source_path)
    dst_p = Path(backup_path)
    if not src_p.is_file():
        raise BackupError(f"源库不存在: {src_p}")
    if dst_p.exists():
        raise FileExistsError(f"备份已存在，拒绝覆盖: {dst_p}")
    man_p = Path(manifest_path) if manifest_path is not None else dst_p.with_name(dst_p.name + ".manifest.json")
    if man_p.exists():
        raise FileExistsError(f"备份清单已存在，拒绝覆盖: {man_p}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(dst_p.name + f".tmp-{os.getpid()}")
    tmp.unlink(missing_ok=True)
    try:
        with _ro_connect(src_p) as src, sqlite3.connect(tmp) as dst:
            before = _db_facts(src)
            src.backup(dst)
            dst.commit()
        with _ro_connect(tmp) as chk:
            after = _db_facts(chk)
        if not after["integrity_ok"]:
            raise BackupError(f"备份完整性检查失败: {after['integrity_result']}")
        if after["application_id"] != before["application_id"] or after["schema_version"] != before["schema_version"]:
            raise BackupError("备份前后 application_id/schema_version 不一致")
        os.chmod(tmp, 0o600)
        os.replace(tmp, dst_p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        man_p.unlink(missing_ok=True)
        raise
    manifest = {
        "format": BACKUP_FORMAT,
        "db_kind": db_kind,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_path": str(src_p.resolve()),
        "source_sha256": sha256_file(src_p),
        "backup_path": str(dst_p.resolve()),
        "backup_sha256": sha256_file(dst_p),
        "backup_size": dst_p.stat().st_size,
        **after,
    }
    man_p.parent.mkdir(parents=True, exist_ok=True)
    man_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(man_p, 0o600)
    return {"ok": True, "backup": str(dst_p), "manifest": str(man_p), **manifest}


def verify_backup(backup_path: Path | str, manifest_path: Path | str) -> dict[str, Any]:
    b = Path(backup_path)
    m = Path(manifest_path)
    if not m.is_file():
        return {"ok": False, "reason": "MANIFEST_MISSING"}
    try:
        man = json.loads(m.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "reason": "MANIFEST_INVALID", "detail": str(exc)}
    if man.get("format") != BACKUP_FORMAT:
        return {"ok": False, "reason": "MANIFEST_FORMAT_MISMATCH"}
    if not b.is_file():
        return {"ok": False, "reason": "BACKUP_MISSING"}
    actual = sha256_file(b)
    if actual != man.get("backup_sha256"):
        return {"ok": False, "reason": "BACKUP_SHA256_MISMATCH", "actual": actual}
    try:
        with _ro_connect(b) as conn:
            facts = _db_facts(conn)
    except sqlite3.Error as exc:
        return {"ok": False, "reason": "SQLITE_ERROR", "detail": str(exc)}
    if not facts["integrity_ok"]:
        return {"ok": False, "reason": "INTEGRITY_CHECK_FAILED", "detail": facts["integrity_result"]}
    if facts["schema_version"] != man.get("schema_version") or facts["application_id"] != man.get("application_id"):
        return {"ok": False, "reason": "IDENTITY_MISMATCH", "facts": facts}
    if facts["tables"] != man.get("tables"):
        return {"ok": False, "reason": "TABLE_SET_MISMATCH"}
    return {"ok": True, "reason": "VERIFIED", "backup_sha256": actual, "schema_version": facts["schema_version"],
            "application_id": facts["application_id"], "tables": facts["tables"], "db_kind": man.get("db_kind")}


def restore_backup(backup_path: Path | str, manifest_path: Path | str, target_path: Path | str,
                   *, source_path: Path | str | None = None) -> dict[str, Any]:
    """核验后恢复到全新路径；拒绝覆盖已有目标库或写回原源库。"""
    check = verify_backup(backup_path, manifest_path)
    if not check.get("ok"):
        raise BackupError(f"备份核验失败，拒绝恢复: {check}")
    b = Path(backup_path).resolve()
    target = Path(target_path)
    if source_path is not None and target.resolve() == Path(source_path).resolve():
        raise BackupError("禁止恢复到原源库路径")
    if target.exists():
        raise FileExistsError(f"恢复目标已存在，拒绝覆盖: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".restore-{os.getpid()}")
    tmp.unlink(missing_ok=True)
    try:
        shutil.copyfile(b, tmp)
        if sha256_file(tmp) != check["backup_sha256"]:
            raise BackupError("恢复临时文件哈希不一致")
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    with _ro_connect(target) as conn:
        facts = _db_facts(conn)
    if not facts["integrity_ok"] or facts["schema_version"] != check["schema_version"]:
        raise BackupError("恢复后完整性检查失败")
    return {"ok": True, "restored_to": str(target.resolve()), "backup_sha256": check["backup_sha256"],
            "restored_sha256": sha256_file(target), **facts}

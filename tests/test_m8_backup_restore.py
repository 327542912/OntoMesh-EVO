"""M8.4 备份/核验/恢复：源库只读、哈希清单、拒绝覆盖、篡改拒绝。"""
from __future__ import annotations
import hashlib, json, shutil
from pathlib import Path
import pytest
from deployment.backup_restore import backup_database, verify_backup, restore_backup, BackupError, sha256_file
from memory.product_database import create_product_database, ProductDatabase
from cognitive.session_store import SessionStore

ROOT = Path(__file__).resolve().parent.parent


def test_backup_verify_restore_product_db_roundtrip(tmp_path):
    p = tmp_path / "product.db"; create_product_database(p)
    s = SessionStore(ProductDatabase(p)).create_session("user:qiu", "备份测试")
    bdir = tmp_path / "backups"; b = bdir / "product.db.bak"; man = bdir / "product.db.bak.manifest.json"
    src_hash_before = sha256_file(p)
    info = backup_database(p, b, db_kind="PRODUCT_DB", manifest_path=man)
    assert info["ok"] and info["integrity_ok"]
    assert sha256_file(p) == src_hash_before  # 备份不修改源库
    v = verify_backup(b, man); assert v["ok"] is True
    # 拒绝覆盖已有备份
    with pytest.raises(FileExistsError):
        backup_database(p, b, db_kind="PRODUCT_DB", manifest_path=man)
    # 恢复到全新路径，数据可用
    target = tmp_path / "restored" / "product.db"
    r = restore_backup(b, man, target, source_path=p)
    assert r["ok"] and r["restored_sha256"] == info["backup_sha256"]
    got = SessionStore(ProductDatabase(target)).get_session(s.id, "user:qiu")
    assert got is not None and got.title == "备份测试"
    # 拒绝覆盖已有恢复目标
    with pytest.raises(FileExistsError):
        restore_backup(b, man, target, source_path=p)


def test_tampered_backup_and_manifest_refused(tmp_path):
    p = tmp_path / "product.db"; create_product_database(p)
    b = tmp_path / "product.bak"; man = tmp_path / "product.manifest.json"
    backup_database(p, b, db_kind="PRODUCT_DB", manifest_path=man)
    # 篡改备份文件
    b.write_bytes(b.read_bytes() + b"x")
    v = verify_backup(b, man); assert v["ok"] is False and v["reason"] == "BACKUP_SHA256_MISMATCH"
    with pytest.raises(BackupError):
        restore_backup(b, man, tmp_path / "restored.db", source_path=p)
    # 篡改 manifest 的哈希
    b2 = tmp_path / "product2.bak"; man2 = tmp_path / "product2.manifest.json"
    backup_database(p, b2, db_kind="PRODUCT_DB", manifest_path=man2)
    d = json.loads(man2.read_text()); d["backup_sha256"] = "0" * 64; man2.write_text(json.dumps(d))
    assert verify_backup(b2, man2)["ok"] is False


def test_research_backup_is_readonly_and_does_not_change_source(tmp_path):
    src = tmp_path / "research_copy.db"
    shutil.copyfile(ROOT / "data/ontomesh_evo.db", src)
    before = sha256_file(src)
    b = tmp_path / "research.bak"; man = tmp_path / "research.manifest.json"
    info = backup_database(src, b, db_kind="RESEARCH_DB_READONLY_SNAPSHOT", manifest_path=man)
    assert info["ok"] and info["schema_version"] == 7
    assert sha256_file(src) == before
    assert verify_backup(b, man)["ok"] is True
    with pytest.raises(BackupError):
        restore_backup(b, man, src, source_path=src)

"""D3-B 真实研究库只读护栏测试（只读 mode=ro；绝不迁移/写入/checkpoint）。"""
from __future__ import annotations

import sqlite3

import pytest

from tests.d3_b_helpers import REAL_DB, REAL_DB_SHA256, sha256_file


def snapshot_db(path):
    out = {}
    for p in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
        out[str(p)] = (p.exists(), p.stat().st_size if p.exists() else None, sha256_file(p) if p.exists() else None)
    return out


def assert_guard_unverifiable_if_wal_present(path):
    """WAL/SHM 无法安全只读核验时报告 GUARD_UNVERIFIABLE（禁止 checkpoint/切换日志模式）。"""
    wal = path.with_name(path.name + "-wal")
    shm = path.with_name(path.name + "-shm")
    if wal.exists() or shm.exists():
        raise RuntimeError("GUARD_UNVERIFIABLE: WAL/SHM present; refusing unsafe readonly verification")


def test_real_db_baseline_and_readonly_connect_unchanged():
    assert REAL_DB.exists(), "真实研究库缺失，不能跳过护栏测试"
    before = snapshot_db(REAL_DB)
    assert sha256_file(REAL_DB) == REAL_DB_SHA256
    conn = sqlite3.connect(f"file:{REAL_DB}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 7
        assert conn.execute("SELECT COUNT(*) FROM knowledge_events").fetchone()[0] == 84
        assert conn.execute("SELECT COUNT(*) FROM knowledge_proposals").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM knowledge_nodes").fetchone()[0] == 42
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "tool_authorizations" not in tables
        assert "assistant_sessions" not in tables and "assistant_turns" not in tables
    finally:
        conn.close()
    after = snapshot_db(REAL_DB)
    assert after == before
    assert sha256_file(REAL_DB) == REAL_DB_SHA256


def test_real_db_guard_flags_wal_or_shm_without_mutation(tmp_path):
    # 构造临时 WAL/SHM 状态，验证护栏拒绝而非悄悄 checkpoint/改写（不触碰真实库目录）
    tmp = tmp_path / "guard_probe.db"
    tmp_wal = tmp.with_name(tmp.name + "-wal")
    tmp_shm = tmp.with_name(tmp.name + "-shm")
    for f in (tmp, tmp_wal, tmp_shm):
        if f.exists():
            f.unlink()
    try:
        tmp.write_bytes(b"placeholder")
        tmp_wal.write_bytes(b"wal")
        with pytest.raises(RuntimeError, match="GUARD_UNVERIFIABLE"):
            assert_guard_unverifiable_if_wal_present(tmp)
        assert tmp_wal.read_bytes() == b"wal"
        assert not tmp_shm.exists()
    finally:
        for f in (tmp, tmp_wal, tmp_shm):
            if f.exists():
                f.unlink()
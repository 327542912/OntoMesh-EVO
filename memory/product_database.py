"""M8.1 独立产品数据库：仅含助手会话/个人任务表，与只读研究库物理隔离。

不复制研究知识表；不自动迁移真实研究库；不提供生产模型自动接入。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memory.database import Database, SCHEMA_V10_STATEMENTS, SCHEMA_V11_STATEMENTS

PRODUCT_SCHEMA_VERSION = 2
PRODUCT_FORMAT = "ontomesh-product-db/1"
PRODUCT_APPLICATION_ID = 0x4F4D5031  # "OMP1"
PRODUCT_TABLES = ("assistant_sessions", "assistant_turns", "assistant_events", "personal_tasks", "personal_task_events", "product_meta")
FORBIDDEN_RESEARCH_TABLES = ("knowledge_nodes", "knowledge_events", "knowledge_proposals", "evidence", "training_samples")

_PRODUCT_SQL = [
    "CREATE TABLE IF NOT EXISTS product_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS assistant_events (
        id TEXT PRIMARY KEY,
        event_type TEXT NOT NULL,
        actor TEXT NOT NULL,
        target_type TEXT NOT NULL,
        target_id TEXT NOT NULL,
        payload TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    "CREATE TRIGGER IF NOT EXISTS trg_assistant_events_no_update BEFORE UPDATE ON assistant_events BEGIN SELECT RAISE(ABORT, 'ASSISTANT_EVENT_IMMUTABLE'); END",
    "CREATE TRIGGER IF NOT EXISTS trg_assistant_events_no_delete BEFORE DELETE ON assistant_events BEGIN SELECT RAISE(ABORT, 'ASSISTANT_EVENT_IMMUTABLE'); END",
    *SCHEMA_V10_STATEMENTS,
    *SCHEMA_V11_STATEMENTS,
]


class ProductDatabase(Database):
    """独立产品库连接；schema 与真实研究库不同，不创建研究/训练表。"""

    def init_schema(self) -> None:
        if self.readonly:
            raise RuntimeError("只读 ProductDatabase 禁止初始化 schema")
        conn = self.connect()
        try:
            conn.executescript(";\n".join(_PRODUCT_SQL))
            conn.execute("BEGIN")
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for k, v in (
                ("format", PRODUCT_FORMAT),
                ("schema_version", str(PRODUCT_SCHEMA_VERSION)),
                ("deployment_line", "M8"),
                ("research_db_isolated", "1"),
                ("production_model_selected", "0"),
                ("created_at_utc", now),
            ):
                conn.execute("INSERT OR IGNORE INTO product_meta(key, value) VALUES(?, ?)", (k, v))
            conn.execute(f"PRAGMA application_id = {PRODUCT_APPLICATION_ID}")
            conn.execute(f"PRAGMA user_version = {PRODUCT_SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def create_product_database(path: Path | str, *, research_db_path: Path | str | None = None) -> dict[str, Any]:
    """在新路径创建独立产品库；拒绝覆盖已有文件或指向研究库。"""
    target = Path(path)
    if research_db_path is not None and _same_path(target, Path(research_db_path)):
        raise ValueError("产品库路径不能与真实研究库相同（禁止共用研究库）")
    if target.exists():
        raise FileExistsError(f"产品库已存在，拒绝覆盖: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp-{os.getpid()}")
    tmp.unlink(missing_ok=True)
    try:
        db = ProductDatabase(tmp)
        db.init_schema()
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return product_db_status(target)


def product_db_status(path: Path | str) -> dict[str, Any]:
    """只读核验产品库边界；不迁移、不写入。"""
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "exists": False, "ok": False, "reason": "FILE_MISSING"}
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        app_id = int(conn.execute("PRAGMA application_id").fetchone()[0])
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        meta = dict(conn.execute("SELECT key, value FROM product_meta").fetchall()) if "product_meta" in tables else {}
        missing = sorted(set(PRODUCT_TABLES) - tables)
        forbidden = sorted(t for t in FORBIDDEN_RESEARCH_TABLES if t in tables)
        checks = {
            "application_id": app_id == PRODUCT_APPLICATION_ID,
            "schema_version": version == PRODUCT_SCHEMA_VERSION,
            "required_tables": not missing,
            "no_research_tables": not forbidden,
            "meta_format": meta.get("format") == PRODUCT_FORMAT,
            "meta_isolated": meta.get("research_db_isolated") == "1",
            "no_production_model_auto_wired": meta.get("production_model_selected") == "0",
        }
        return {
            "path": str(p), "exists": True, "ok": all(checks.values()), "checks": checks,
            "application_id": app_id, "schema_version": version,
            "tables": sorted(tables), "missing_tables": missing, "forbidden_research_tables": forbidden,
            "meta": meta, "sha256": _sha256_file(p), "size": p.stat().st_size,
        }
    finally:
        conn.close()

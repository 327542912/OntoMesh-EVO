#!/usr/bin/env python3
"""初始化 SQLite 数据库并打印表/计数。用法：python3 scripts/init_db.py [db_path]"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import Config  # noqa: E402
from memory.database import Database  # noqa: E402
from memory.repository import Repository  # noqa: E402


def main() -> int:
    cfg = Config.from_env()
    db_path = Path(sys.argv[1]) if len(sys.argv) > 1 else cfg.db_path
    db = Database(db_path)
    db.init_schema()
    repo = Repository(db)
    with db.connect() as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    print(f"db: {db_path}")
    print(f"schema_version: {db.schema_version()}")
    print(f"tables ({len(tables)}): {', '.join(tables)}")
    print(f"counts: {repo.counts()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
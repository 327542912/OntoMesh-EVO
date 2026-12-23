"""C12 真实子进程崩溃辅助脚本（仅测试）。"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cognitive.personal_task_store import PersonalTaskStore
from memory.database import Database

def main():
    mode, db_path, title, key = sys.argv[1:5]
    original_write_unit = Database.write_unit
    class CrashDB(Database):
        def write_unit(self, *a, **kw):
            inner = original_write_unit(self, *a, **kw)
            class Wrapper:
                def __enter__(self_in):
                    return inner.__enter__()
                def __exit__(self_in, exc_type, exc, tb):
                    if mode.endswith("before"):
                        os._exit(19)
                    result = inner.__exit__(exc_type, exc, tb)
                    os._exit(20)
            return Wrapper()
    store = PersonalTaskStore(CrashDB(db_path))
    store.create_task(owner_id="user:alice", title=title, actor="user:alice", request_key=key)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

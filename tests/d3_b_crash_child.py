"""B12 真实子进程崩溃辅助脚本（仅测试用）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.d3_b_helpers import contract_api, make_answer, make_identity


def main() -> int:
    mode, db_path, sid, query, key, expected = sys.argv[1:7]
    api = contract_api()
    Database = api.Database
    original_write_unit = Database.write_unit

    class CrashDatabase(Database):
        def write_unit(self, *args, **kwargs):
            inner = original_write_unit(self, *args, **kwargs)

            class Wrapper:
                def __enter__(self_inner):
                    return inner.__enter__()

                def __exit__(self_inner, exc_type, exc, tb):
                    if mode == "before_commit":
                        # 崩溃发生于事务提交前：不调用 inner.__exit__，进程退出导致回滚
                        os._exit(17)
                    result = inner.__exit__(exc_type, exc, tb)
                    if mode == "after_commit":
                        # 崩溃发生于提交成功之后
                        os._exit(18)
                    return result

            return Wrapper()

    store = api.SessionStore(CrashDatabase(db_path))
    ident = make_identity(api, session_id=sid, query=query)
    store.append_turn(
        sid, "user:alice", query, make_answer(api, "崩溃回答"), request_key=key,
        request_identity=ident, expected_last_turn_index=int(expected),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
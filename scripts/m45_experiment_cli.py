#!/usr/bin/env python3
"""M4.5 实验追踪 CLI：导入既有 CPU run_manifest/eval_report，或查询实验记录。

必须显式传入 `--db`，不默认连接真实研究库。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memory.database import Database  # noqa: E402
from training.experiment_tracker import ExperimentError, ExperimentTracker  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="M4.5 实验追踪元数据 CLI（不启动训练、不加载模型）")
    ap.add_argument("--db", required=True, help="显式指定元数据库路径（项目独立 DB，不要指向真实研究库）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import-run", help="导入 completed run_manifest.json（含可选 eval_report.json）")
    imp.add_argument("--manifest", required=True)
    imp.add_argument("--eval-report", default=None)
    imp.add_argument("--actor", default="user:qiu")
    imp.add_argument("--role", default="STUDENT", choices=["STUDENT", "ONTOMESH_STUDENT"])
    imp.add_argument("--base-model", default="tinygpt-smoke")
    imp.add_argument("--license", default="internal-project")
    getp = sub.add_parser("get", help="查询一条实验及其制品校验")
    getp.add_argument("--job-id", required=True)
    sub.add_parser("list", help="列出已导入的实验")
    a = ap.parse_args()

    db_path = Path(a.db).resolve()
    if not db_path.exists():
        print(json.dumps({"ok": False, "error": f"元数据库不存在（本 CLI 不自动建库）: {db_path}"}, ensure_ascii=False))
        return 2
    db = Database(db_path)  # Database 构造不建表；元数据库由 init_schema 显式初始化
    tracker = ExperimentTracker(db)
    try:
        if a.cmd == "import-run":
            out = tracker.import_run(a.manifest, eval_report_path=a.eval_report, actor=a.actor,
                                     role=a.role, base_model=a.base_model, license=a.license)
            print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=2))
        elif a.cmd == "get":
            out = tracker.get_experiment(a.job_id)
            if out is None:
                print(json.dumps({"ok": False, "error": "实验不存在"}, ensure_ascii=False))
                return 1
            print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=2))
        else:
            print(json.dumps({"ok": True, "experiments": tracker.list_experiments()}, ensure_ascii=False, indent=2))
    except ExperimentError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
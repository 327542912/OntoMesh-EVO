#!/usr/bin/env python3
"""M4 自主学习调度 CLI（纯 CPU）：发现知识缺口 → 任务队列 → 只读审阅包 → 人工裁决。

用法：
  python3 scripts/autonomy_cli.py scan            # 扫描缺口并幂等入队
  python3 scripts/autonomy_cli.py list --status QUEUED
  python3 scripts/autonomy_cli.py execute-next    # 领取一个任务并生成审阅包（→ WAITING_HUMAN）
  python3 scripts/autonomy_cli.py resolve <task_id> --decision DONE|REJECTED --note "..."
  python3 scripts/autonomy_cli.py summary
  python3 scripts/autonomy_cli.py cancel <task_id> --note "..."
  python3 scripts/autonomy_cli.py retry <task_id> --note "..."
  python3 scripts/autonomy_cli.py events <task_id>
全局参数 --json 输出 JSON；--db 指定数据库路径（默认按 Config / ONTOMESH_EVO_DB）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cognitive.service import OntoMeshMemory  # noqa: E402
from core.config import Config  # noqa: E402
from learning.autonomy import AutonomyScheduler  # noqa: E402


def _print(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, ensure_ascii=False, indent=2))
        return
    if isinstance(obj, dict) and "tasks" in obj:
        tasks = obj.pop("tasks")
        print(json.dumps(obj, ensure_ascii=False, indent=2))
        for t in tasks:
            print(f"{t['id']} [{t['status']}] p={t['priority']} {t['gap_type']} → {t['task_type']} :: {t['title']}")
        return
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None, help="数据库路径（缺省按 Config/环境变量）")
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan")
    p_list = sub.add_parser("list")
    p_list.add_argument("--status", default=None)
    p_next = sub.add_parser("execute-next")
    p_res = sub.add_parser("resolve")
    p_res.add_argument("task_id")
    p_res.add_argument("--decision", choices=["DONE", "REJECTED"], required=True)
    p_res.add_argument("--note", default="")
    p_res.add_argument("--actor", default="user")
    p_can = sub.add_parser("cancel")
    p_can.add_argument("task_id")
    p_can.add_argument("--note", default="")
    p_can.add_argument("--actor", default="user")
    p_ret = sub.add_parser("retry")
    p_ret.add_argument("task_id")
    p_ret.add_argument("--note", default="")
    p_ret.add_argument("--actor", default="user")
    sub.add_parser("summary")
    p_ev = sub.add_parser("events")
    p_ev.add_argument("task_id")
    for sp in sub.choices.values():
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    a = ap.parse_args()

    cfg = Config(db_path=Path(a.db).expanduser()) if a.db else Config.from_env()
    mem = OntoMeshMemory(cfg)
    sched = AutonomyScheduler(mem)

    if a.cmd == "scan":
        _print(sched.scan(), a.json); return 0
    if a.cmd == "list":
        tasks = sched.list_tasks(a.status)
        _print({"count": len(tasks), "tasks": tasks}, a.json); return 0
    if a.cmd == "execute-next":
        task = sched.execute_next()
        if task is None:
            print(json.dumps({"message": "队列为空，无可执行任务（先运行 scan）"}, ensure_ascii=False))
            return 0
        _print(task, a.json); return 0
    if a.cmd == "resolve":
        try:
            task = sched.resolve(a.task_id, a.decision, note=a.note, actor=a.actor)
        except (KeyError, ValueError) as e:
            print(f"错误：{e}", file=sys.stderr); return 2
        _print(task, a.json); return 0
    if a.cmd == "cancel":
        try:
            task = sched.cancel(a.task_id, note=a.note, actor=a.actor)
        except (KeyError, ValueError) as e:
            print(f"错误：{e}", file=sys.stderr); return 2
        _print(task, a.json); return 0
    if a.cmd == "retry":
        try:
            task = sched.retry(a.task_id, note=a.note, actor=a.actor)
        except (KeyError, ValueError) as e:
            print(f"错误：{e}", file=sys.stderr); return 2
        _print(task, a.json); return 0
    if a.cmd == "summary":
        _print(sched.summary(), a.json); return 0
    if a.cmd == "events":
        _print({"task_id": a.task_id, "events": sched.events(a.task_id)}, a.json); return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
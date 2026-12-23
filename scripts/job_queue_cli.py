#!/usr/bin/env python3
"""M4 v0.3 训练任务队列治理 CLI（CPU 元数据层，不启动训练）。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.config import Config  # noqa: E402
from memory.database import Database  # noqa: E402
from learning.job_queue import TrainingJobQueue, JobQueueError  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--db", default=None); ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enqueue"); e.add_argument("--model-version-id", required=True); e.add_argument("--config-json", default="{}")
    e.add_argument("--priority", type=int, default=50); e.add_argument("--timeout-seconds", type=int, default=0)
    e.add_argument("--idempotency-key", default=""); e.add_argument("--authorized-by", default="user")
    e.add_argument("--requested-by", default="scheduler"); e.add_argument("--blocked-reason", default="")
    for name in ("start", "cancel", "retry", "release"):
        p = sub.add_parser(name); p.add_argument("job_id"); p.add_argument("--actor", default="user"); p.add_argument("--note", default="")
    f = sub.add_parser("finish"); f.add_argument("job_id"); f.add_argument("--status", choices=["SUCCEEDED", "FAILED"], required=True)
    f.add_argument("--metrics-json", default="{}"); f.add_argument("--error", default=""); f.add_argument("--actor", default="trainer")
    b = sub.add_parser("block"); b.add_argument("job_id"); b.add_argument("--reason", required=True); b.add_argument("--actor", default="scheduler")
    sub.add_parser("check-timeouts"); sub.add_parser("next"); sub.add_parser("list"); sub.add_parser("summary")
    l = sub.add_parser("list-status"); l.add_argument("status")
    ev = sub.add_parser("events"); ev.add_argument("job_id")
    # optional --status for list
    sub.choices["list"].add_argument("--status", default=None)
    sub.choices["check-timeouts"].add_argument("--now-iso", default=None)
    a = ap.parse_args()
    cfg = Config(db_path=Path(a.db).expanduser()) if a.db else Config.from_env()
    db = Database(cfg.db_path); db.init_schema(); q = TrainingJobQueue(db)
    try:
        if a.cmd == "enqueue":
            obj = q.enqueue(model_version_id=a.model_version_id, config=json.loads(a.config_json), priority=a.priority,
                            timeout_seconds=a.timeout_seconds, idempotency_key=a.idempotency_key,
                            requested_by=a.requested_by, authorized_by=a.authorized_by, blocked_reason=a.blocked_reason)
        elif a.cmd == "start": obj = q.start(a.job_id, actor=a.actor)
        elif a.cmd == "finish": obj = q.finish(a.job_id, status=a.status, metrics=json.loads(a.metrics_json), error=a.error, actor=a.actor)
        elif a.cmd == "cancel": obj = q.cancel(a.job_id, actor=a.actor, note=a.note)
        elif a.cmd == "retry": obj = q.retry(a.job_id, actor=a.actor, note=a.note)
        elif a.cmd == "block": obj = q.mark_blocked(a.job_id, a.reason, actor=a.actor)
        elif a.cmd == "release": obj = q.release(a.job_id, actor=a.actor)
        elif a.cmd == "check-timeouts": obj = {"timed_out": q.check_timeouts(now_iso=a.now_iso)}
        elif a.cmd == "next": obj = q.next_runnable() or {}
        elif a.cmd == "list": obj = {"count": len(q.list_jobs(a.status)), "jobs": q.list_jobs(a.status)}
        elif a.cmd == "summary": obj = q.summary()
        elif a.cmd == "events": obj = {"job_id": a.job_id, "events": q.events(a.job_id)}
        else: return 1
    except (KeyError, JobQueueError) as e:
        print(f"错误：{e}", file=sys.stderr); return 2
    print(json.dumps(obj, ensure_ascii=False, indent=2)); return 0

if __name__ == "__main__":
    raise SystemExit(main())

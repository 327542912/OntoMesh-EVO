#!/usr/bin/env python3
"""M4 v0.3 Teacher 数据审核 CLI（CPU，不加载模型）。
用法：python3 scripts/teacher_review_cli.py [--db DB] [--json] create|verify|submit|packet|approve|reject|list|approved|events ...
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.config import Config  # noqa: E402
from memory.database import Database  # noqa: E402
from learning.teacher_review import TeacherReviewStore, TeacherReviewError  # noqa: E402
from learning.sample_importer import import_teacher_item, trace_item  # noqa: E402
from cognitive.service import OntoMeshMemory  # noqa: E402

def _out(obj, as_json):
    print(json.dumps(obj, ensure_ascii=False, indent=2) if as_json else json.dumps(obj, ensure_ascii=False, indent=2))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None); ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    for f in ("prompt", "raw-response", "producer", "license"):
        c.add_argument(f"--{f}" if f != "raw-response" else "--raw-response", required=True)
    c.add_argument("--model-repo", default=""); c.add_argument("--model-revision", default="")
    c.add_argument("--source-ref", default=""); c.add_argument("--sample-type", default="")
    c.add_argument("--source-type", default="TEACHER_OUTPUT")
    v = sub.add_parser("verify"); v.add_argument("item_id"); v.add_argument("--verifier", required=True)
    v.add_argument("--checks-json", required=True); v.add_argument("--failure-reason", default="")
    v.add_argument("--passed", action="store_true")
    s = sub.add_parser("submit"); s.add_argument("item_id"); s.add_argument("--actor", default="verifier")
    p = sub.add_parser("packet"); p.add_argument("item_id")
    a = sub.add_parser("approve"); a.add_argument("item_id"); a.add_argument("--reviewer", default="user"); a.add_argument("--note", default="")
    r = sub.add_parser("reject"); r.add_argument("item_id"); r.add_argument("--reviewer", default="user"); r.add_argument("--note", default="")
    l = sub.add_parser("list"); l.add_argument("--status", default=None)
    sub.add_parser("approved")
    e = sub.add_parser("events"); e.add_argument("item_id")
    imp = sub.add_parser("import-item"); imp.add_argument("item_id")
    trc = sub.add_parser("trace"); trc.add_argument("item_id")
    args = ap.parse_args()
    cfg = Config(db_path=Path(args.db).expanduser()) if args.db else Config.from_env()
    db = Database(cfg.db_path); db.init_schema()
    st = TeacherReviewStore(db)
    mem = OntoMeshMemory(Config(db_path=Path(args.db).expanduser()) if args.db else Config.from_env())
    try:
        if args.cmd == "create":
            obj = st.create_item(prompt=args.prompt, raw_response=args.raw_response, producer=args.producer,
                                 model_repo=args.model_repo, model_revision=args.model_revision,
                                 source_ref=args.source_ref, license=args.license, sample_type=args.sample_type,
                                 source_type=args.source_type)
        elif args.cmd == "verify":
            obj = st.record_verification(args.item_id, verifier=args.verifier, checks=json.loads(args.checks_json),
                                         passed=args.passed, failure_reason=args.failure_reason)
        elif args.cmd == "submit": obj = st.submit_for_review(args.item_id, actor=args.actor)
        elif args.cmd == "packet": obj = st.review_packet(args.item_id)
        elif args.cmd == "approve": obj = st.approve(args.item_id, reviewer=args.reviewer, note=args.note)
        elif args.cmd == "reject": obj = st.reject(args.item_id, reviewer=args.reviewer, note=args.note)
        elif args.cmd == "list": obj = {"count": len(st.list_items(args.status)), "items": st.list_items(args.status)}
        elif args.cmd == "approved": obj = {"count": len(st.approved_training_candidates()), "items": st.approved_training_candidates()}
        elif args.cmd == "events": obj = {"item_id": args.item_id, "events": st.events(args.item_id)}
        elif args.cmd == "import-item": obj = import_teacher_item(mem, args.item_id)
        elif args.cmd == "trace": obj = trace_item(mem, args.item_id)
        else: return 1
    except (KeyError, TeacherReviewError, PermissionError, ValueError) as e:
        print(f"错误：{e}", file=sys.stderr); return 2
    _out(obj, args.json); return 0

if __name__ == "__main__":
    raise SystemExit(main())

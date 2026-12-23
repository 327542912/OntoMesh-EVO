#!/usr/bin/env python3
"""M4.1 模型版本登记/评估记录/晋级/回滚 CLI（元数据层，不加载权重）。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.config import Config  # noqa: E402
from memory.database import Database  # noqa: E402
from training.registry import ModelRegistry  # noqa: E402

def _holdout_metrics_from_report(path: str) -> dict:
    rep = json.loads(Path(path).read_text(encoding="utf-8"))
    v, t = rep["val"]["metrics"], rep["test"]["metrics"]
    return {"val_exact_match": v["exact_match"], "test_exact_match": t["exact_match"],
            "val_non_empty_rate": v["non_empty_rate"], "test_non_empty_rate": t["non_empty_rate"],
            "val_n": v["n"], "test_n": t["n"]}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_reg = sub.add_parser("register")
    p_reg.add_argument("--model-id", required=True); p_reg.add_argument("--name", required=True)
    p_reg.add_argument("--role", default="STUDENT"); p_reg.add_argument("--base-model", default="")
    p_reg.add_argument("--path", default=""); p_reg.add_argument("--license", default="internal")
    p_ev = sub.add_parser("record-eval")
    p_ev.add_argument("model_id"); p_ev.add_argument("--suite", default="m41_holdout")
    p_ev.add_argument("--report", default=None, help="m41_eval.py --out 的 JSON")
    p_ev.add_argument("--metrics-json", default=None, help='例如 regression: {"passed": true}')
    p_ev.add_argument("--actor", default="evaluator")
    p_pr = sub.add_parser("promote"); p_pr.add_argument("model_id"); p_pr.add_argument("--note", default="")
    p_rb = sub.add_parser("rollback"); p_rb.add_argument("model_id"); p_rb.add_argument("--note", default="")
    sub.add_parser("list")
    p_e = sub.add_parser("events"); p_e.add_argument("model_id")
    a = ap.parse_args()
    cfg = Config(db_path=Path(a.db).expanduser()) if a.db else Config.from_env()
    db = Database(cfg.db_path); db.init_schema()
    reg = ModelRegistry(db)
    if a.cmd == "register":
        print(json.dumps(reg.register(model_id=a.model_id, name=a.name, role=a.role, base_model=a.base_model,
                                      path=a.path, license=a.license), ensure_ascii=False, indent=2)); return 0
    if a.cmd == "record-eval":
        if a.report:
            metrics = _holdout_metrics_from_report(a.report)
        elif a.metrics_json:
            metrics = json.loads(a.metrics_json)
        else:
            print("需要 --report 或 --metrics-json", file=sys.stderr); return 2
        try:
            print(json.dumps(reg.record_evaluation(a.model_id, a.suite, metrics, actor=a.actor), ensure_ascii=False, indent=2))
        except (KeyError, ValueError) as e:
            print(f"错误：{e}", file=sys.stderr); return 2
        return 0
    if a.cmd == "promote":
        try: print(json.dumps(reg.promote(a.model_id, note=a.note), ensure_ascii=False, indent=2))
        except (KeyError, ValueError) as e: print(f"错误：{e}", file=sys.stderr); return 2
        return 0
    if a.cmd == "rollback":
        try: print(json.dumps(reg.rollback(a.model_id, note=a.note), ensure_ascii=False, indent=2))
        except (KeyError, ValueError) as e: print(f"错误：{e}", file=sys.stderr); return 2
        return 0
    if a.cmd == "list":
        print(json.dumps(reg.list_models(), ensure_ascii=False, indent=2)); return 0
    if a.cmd == "events":
        print(json.dumps(reg.events(a.model_id), ensure_ascii=False, indent=2)); return 0
    return 1

if __name__ == "__main__":
    raise SystemExit(main())

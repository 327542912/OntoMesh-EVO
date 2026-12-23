#!/usr/bin/env python3
"""M6 持续参数学习周期元数据 CLI（显式 --db；不训练、不自动晋级、不写真实研究库）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from memory.database import Database  # noqa: E402
from training.continual_cycle import (build_cycle_gate, build_rollback_plan, create_cycle_record,  # noqa: E402
                                      record_human_decision)
from training.model_artifacts import ArtifactRegistry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--cycle-root", required=True)
    c.add_argument("--base-model-id", required=True)
    c.add_argument("--adapter-model-id", required=True)
    c.add_argument("--config", required=True, help="JSON 字符串或 JSON 文件")
    c.add_argument("--parent-record", default=None)
    g = sub.add_parser("gate")
    g.add_argument("--cycle-record", required=True)
    g.add_argument("--val-base", required=True)
    g.add_argument("--val-candidate", required=True)
    g.add_argument("--test-candidate", required=True)
    g.add_argument("--test-base", default=None)
    g.add_argument("--blind-score", default=None)
    g.add_argument("--out", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--cycle-record", required=True)
    d.add_argument("--gate-report", required=True)
    d.add_argument("--decision", required=True, choices=["RETAIN", "REJECT"])
    d.add_argument("--approver", required=True)
    d.add_argument("--reason", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--authorized-approvers", default=str(ROOT / "data/m6_cycles/authorized_principals_v0.1.json"))
    r = sub.add_parser("rollback-plan")
    r.add_argument("--cycle-record", required=True)
    a = ap.parse_args()
    if a.cmd == "rollback-plan":
        reg = ArtifactRegistry(Database(a.db))
        out = build_rollback_plan(cycle_record=a.cycle_record, registry=reg)
    else:
        reg = ArtifactRegistry(Database(a.db))
        if a.cmd == "create":
            raw = a.config
            cfg = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).is_file() else json.loads(raw)
            out = create_cycle_record(registry=reg, cycle_root=a.cycle_root, base_model_id=a.base_model_id,
                                      adapter_model_id=a.adapter_model_id, cycle_config=cfg,
                                      parent_cycle_record=a.parent_record)
        elif a.cmd == "gate":
            out = build_cycle_gate(cycle_record=a.cycle_record, val_base_report=a.val_base,
                                   val_candidate_report=a.val_candidate, test_candidate_report=a.test_candidate,
                                   test_base_report=a.test_base, blind_score_path=a.blind_score, out_path=a.out)
        else:
            out = record_human_decision(cycle_record=a.cycle_record, gate_report=a.gate_report,
                                        decision=a.decision, approver=a.approver, reason=a.reason, out_path=a.out,
                                        authorized_approvers_path=a.authorized_approvers)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
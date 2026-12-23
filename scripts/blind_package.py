#!/usr/bin/env python3
"""B 阶段盲评包工具：生成匿名盲评包 / 校验评分表 / 按 Teacher 汇总（不合成总分）。

用法：
  python3 scripts/blind_package.py build --runs data/teacher_runs/run_a data/teacher_runs/run_b \
      --questions data/benchmarks/ontomesh-teacher-benchmark-v0.1/ontomesh-teacher-benchmark-v0.1.questions.json \
      --out data/eval_packages/<package_id> --seed 7
  python3 scripts/blind_package.py check --sheet <scoring_sheet.json> --bundle <blind_bundle.json>
  python3 scripts/blind_package.py summarize --sheet <scoring_sheet.json> --bundle <blind_bundle.json> --map <blind_map.PRIVATE.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learning.blind_eval import build_blind_package, summarize_scores, validate_scoring_sheet  # noqa: E402


def _load(p: str) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--runs", nargs="+", required=True)
    b.add_argument("--questions", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--answer-key", default=None, help="答案密钥（只用于读取 source_group_id，不进入盲评包）")
    c = sub.add_parser("check")
    c.add_argument("--sheet", required=True)
    c.add_argument("--bundle", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--sheet", required=True)
    s.add_argument("--bundle", required=True)
    s.add_argument("--map", required=True)
    s.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.cmd == "build":
        try:
            res = build_blind_package([Path(x) for x in a.runs], Path(a.questions), Path(a.out), seed=a.seed,
                                      answer_key_path=Path(a.answer_key) if a.answer_key else None)
        except (FileExistsError, ValueError) as e:
            print("构建失败：", e); return 2
        print(json.dumps(res, ensure_ascii=False, indent=2)); return 0
    if a.cmd == "check":
        ps = validate_scoring_sheet(_load(a.sheet), _load(a.bundle))
        print("check:", "OK" if not ps else f"{len(ps)} 个问题")
        for p in ps[:30]:
            print(" -", p)
        return 0 if not ps else 1
    if a.cmd == "summarize":
        rep = summarize_scores(_load(a.sheet), _load(a.bundle), _load(a.map))
        text = json.dumps(rep, ensure_ascii=False, indent=2)
        if a.out:
            Path(a.out).write_text(text + "\n", encoding="utf-8"); print("summary ->", a.out)
        else:
            print(text)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
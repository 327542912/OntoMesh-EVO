#!/usr/bin/env python3
"""B 阶段：按冻结基准题库跑候选 Teacher 并留档原始输出。

示例（DeepSeek 官方 API，OpenAI 兼容）：
  export DEEPSEEK_API_KEY=...
  python3 scripts/run_teacher_benchmark.py --run-id deepseek-chat_20261222 \
      --teacher-id deepseek-chat-api --model deepseek-chat \
      --base-url https://api.deepseek.com/v1 \
      --license-archive data/licenses/teacher_license_archive/deepseek.md
先试运行（不调用、不写盘）加 --dry-run。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learning.teacher_runner import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, run_benchmark, verify_run  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "data" / "benchmarks" / "ontomesh-teacher-benchmark-v0.1" / "ontomesh-teacher-benchmark-v0.1.questions.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="调用时使用的模型名（写进留档）")
    ap.add_argument("--model-version", default="", help="声明/查到的模型版本或快照说明（写进留档，真实运行必填）")
    ap.add_argument("--teacher-id", default=None)
    ap.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--out-root", default=str(ROOT / "data" / "teacher_runs"))
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--license-archive", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    api_key = os.environ.get(a.api_key_env, "")
    if not a.dry_run and not api_key:
        print(f"缺少 API key：请设置环境变量 {a.api_key_env}（不会写入磁盘）"); return 2
    try:
        res = run_benchmark(run_id=a.run_id, questions_path=Path(a.questions), base_url=a.base_url, model=a.model,
                            api_key=api_key, out_root=Path(a.out_root), teacher_id=a.teacher_id,
                            temperature=a.temperature, max_tokens=a.max_tokens, top_p=a.top_p, seed=a.seed,
                            timeout=a.timeout, max_retries=a.max_retries, license_archive_ref=a.license_archive,
                            model_version=a.model_version, dry_run=a.dry_run)
    except FileExistsError as e:
        print("拒绝覆盖：", e); return 3
    except ValueError as e:
        print("校验失败：", e); return 4
    if a.dry_run:
        print(json.dumps(res, ensure_ascii=False, indent=2)); return 0
    run_dir = Path(a.out_root) / a.run_id
    print("run ->", run_dir)
    print(json.dumps({k: res[k] for k in ("run_id", "teacher_id", "model", "counts", "raw_sha256", "status")}, ensure_ascii=False, indent=2))
    ps = verify_run(run_dir)
    print("verify:", "OK" if not ps else ps)
    return 0 if not ps else 1


if __name__ == "__main__":
    raise SystemExit(main())
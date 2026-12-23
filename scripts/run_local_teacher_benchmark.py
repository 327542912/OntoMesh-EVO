#!/usr/bin/env python3
"""本地权重路线（DEEPSEEK_LOCAL_WEIGHTS）真实推理入口：先过 GPU 门禁，再调用 LocalTeacherAdapter + 冻结 runner。

当前阶段硬约束：
- 本机不满足门禁时立即以退出码 2 拒绝并列出原因（不创建运行目录、不下载权重、不联网）；
- 需要人工用 --confirm-real-run 显式确认才会真正发起推理；缺省只做门禁+adapter 装配检查（不发请求）；
- 绝不读取任何 API key 环境变量；base_url 默认本机 vLLM。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learning.gpu_gate import GpuEnvironmentError, probe_environment, require_model_ready  # noqa: E402
from learning.teacher_adapter import LocalTeacherAdapter  # noqa: E402
from learning.teacher_runner import run_benchmark  # noqa: E402

QUESTIONS = ROOT / "data" / "benchmarks" / "ontomesh-teacher-benchmark-v0.1" / "ontomesh-teacher-benchmark-v0.1.questions.json"
RUNS_DIR = ROOT / "data" / "teacher_eval" / "runs"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model-id", default="DeepSeek-R1-Distill-Qwen-7B",
                    help="candidate_models_v0.1.json 中的 id（门禁按它查部署估算）")
    ap.add_argument("--model-path", required=True, help="本地权重目录（或 huggingface 仓库缓存路径）")
    ap.add_argument("--revision", default="", help="权重对应 commit/revision（真实运行必填）")
    ap.add_argument("--precision", choices=["bf16", "fp8", "4bit"], default="bf16")
    ap.add_argument("--backend", choices=["vllm", "sglang", "llamacpp_server", "openai_compatible_local"], default="vllm")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model-name", default="local-model")
    ap.add_argument("--allow-private-network", action="store_true")
    ap.add_argument("--confirm-real-run", action="store_true", help="必须显式确认才会发起真实推理")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-root", default=str(RUNS_DIR))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    checks = {"real_run_confirmed": a.confirm_real_run, "weights_downloaded": False}
    try:
        fit = require_model_ready(a.model_id, precision=a.precision, backend=a.backend, env=probe_environment())
    except GpuEnvironmentError as e:
        out = {"blocked": True, "gate": "GPU_ENV_GATE", "reasons": e.reasons, **checks}
        print(json.dumps(out, ensure_ascii=False, indent=2) if a.json else
              "门禁拒绝（GPU_ENV_GATE）：\n  - " + "\n  - ".join(e.reasons) + "\n未创建运行目录，未发起任何推理。")
        return 2
    checks["gate"] = fit
    if not a.revision:
        print("拒绝：真实运行前必须提供 --revision（与 LICENSE 归档/权重 commit 一致）。")
        return 2
    adapter = LocalTeacherAdapter(model_path=a.model_path, revision=a.revision, backend=a.backend,
                                  base_url=a.base_url, served_model_name=a.served_model_name,
                                  quantization=a.precision, allow_private_network=a.allow_private_network)
    if a.dry_run or not a.confirm_real_run:
        out = run_benchmark(run_id=a.run_id, questions_path=QUESTIONS, out_root=Path(a.out_root),
                            adapter=adapter, dry_run=True)
        out.update(checks)
        out["note"] = "缺省为 dry-run：已过门禁并装配 adapter，但未创建运行目录、未发请求。真实运行加 --confirm-real-run。"
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    manifest = run_benchmark(run_id=a.run_id, questions_path=QUESTIONS, out_root=Path(a.out_root), adapter=adapter)
    print(json.dumps({"run_id": a.run_id, "status": manifest["status"], "counts": manifest["counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
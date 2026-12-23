#!/usr/bin/env python3
"""GPU 环境门禁 CLI：输出当前主机硬件 + 各候选模型是否满足最低部署估算。

用法：
  python3 scripts/gpu_env_check.py                 # 探测并评估全部候选（bf16/默认精度）
  python3 scripts/gpu_env_check.py --model DeepSeek-R1-Distill-Qwen-7B --precision bf16 --backend vllm
  python3 scripts/gpu_env_check.py --json
退出码：0 = 指定模型（或任一候选）满足；1 = 不满足（拒绝启动，原因逐条打印）。不下载权重、不加载模型、不联网。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learning.gpu_gate import check_model_fit, load_catalog, probe_environment  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", help="候选模型 id 或 all")
    ap.add_argument("--precision", choices=["bf16", "fp8", "4bit"], default=None,
                    help="精度；缺省按模型默认（distill 用 bf16，R1/V3 用 fp8）")
    ap.add_argument("--backend", default=None, help="vllm / sglang / llamacpp_server / transformers")
    ap.add_argument("--disk-path", default=None, help="评估磁盘剩余空间所用的路径（默认项目根）")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    env = probe_environment(Path(a.disk_path) if a.disk_path else None)
    cat = load_catalog()
    model_ids = [m["id"] for m in cat["models"]] if a.model == "all" else [a.model]
    results = []
    for mid in model_ids:
        prec = a.precision or ("fp8" if mid in ("DeepSeek-R1", "DeepSeek-V3-0324") else "bf16")
        results.append(check_model_fit(mid, env, precision=prec, backend=a.backend, catalog=cat))
    payload = {"environment": env, "results": results}
    if a.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("=== 当前环境 ===")
        print(f"GPU 数量: {env['gpu_count']}｜合计显存: {env['total_vram_gb']} GB｜最大单卡: {env['max_single_gpu_gb']} GB")
        if env["gpus"]:
            for g in env["gpus"]:
                print(f"  - GPU{g['index']}: {g['name']} {g['memory_total_mb']} MiB cc={g['compute_cap']}")
        else:
            print(f"  未检测到 GPU：{env['nvidia_smi_error']}")
        print(f"系统内存: {env['ram_gb']} GB｜磁盘剩余({env['disk_path']}): {env['disk_free_gb']} GB｜Python {env['python']}")
        print(f"torch: {env['torch_version']} cuda={env['torch_cuda_available']}｜框架: {env['frameworks']}")
        print("\n=== 候选模型门禁（估算，非官方硬性要求） ===")
        for r in results:
            print(f"[{'PASS' if r['ok'] else 'REJECT'}] {r['model']} @ {r['precision']}  (24题筛选适用={r.get('screening_24q_suitable')})")
            if r["requirements"]:
                q = r["requirements"]
                print(f"    估算需求：≥{q.get('min_gpu_count', 1)} 卡 / 合计显存 ≥{q.get('min_vram_gb')} GB / 内存 ≥{q.get('ram_gb')} GB / 磁盘 ≥{q.get('disk_gb')} GB")
            for why in r["reasons"]:
                print(f"    - {why}")
            if not r["ok"]:
                print("    → 拒绝启动")
    return 0 if any(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
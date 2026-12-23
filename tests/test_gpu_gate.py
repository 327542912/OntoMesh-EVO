"""GPU 环境门禁验收测试：CPU/无 GPU 必须拒绝并输出原因；满足时通过；框架/CUDA 条件校验。"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from learning.gpu_gate import (GpuEnvironmentError, check_model_fit, load_catalog, probe_environment,
                               require_model_ready)

ROOT = Path(__file__).resolve().parent.parent


def _env(n=8, vram_mb=81559, ram_gb=512, disk_gb=10000, torch="2.5.1", cuda=True,
         frameworks=None, smi_error=None):
    frameworks = frameworks if frameworks is not None else {"vllm": "0.8.5", "sglang": None, "llama_cpp": None, "transformers": "4.51.0"}
    return {"gpus": [{"index": i, "name": "NVIDIA H100 80GB HBM3", "memory_total_mb": vram_mb, "compute_cap": "9.0"} for i in range(n)],
            "gpu_count": n, "total_vram_gb": round(n * vram_mb / 1024, 1), "max_single_gpu_gb": round(vram_mb / 1024, 1),
            "nvidia_smi_error": smi_error, "ram_gb": ram_gb, "disk_free_gb": disk_gb, "disk_path": "/",
            "python": "3.12.11", "platform": "Linux-test", "torch_version": torch,
            "torch_cuda_available": cuda, "frameworks": frameworks}


def test_real_environment_has_no_gpu_and_all_rejected():
    env = probe_environment()
    assert env["gpu_count"] == 0
    cat = load_catalog()
    for m in cat["models"]:
        prec = "fp8" if m["id"] in ("DeepSeek-R1", "DeepSeek-V3-0324") else "bf16"
        r = check_model_fit(m["id"], env, precision=prec, catalog=cat)
        assert r["ok"] is False
        assert any("未检测到 NVIDIA GPU" in x for x in r["reasons"])
        assert any("内存不足" in x for x in r["reasons"])


def test_current_machine_7b_rejected_with_specific_reasons():
    r = check_model_fit("DeepSeek-R1-Distill-Qwen-7B", probe_environment(), precision="bf16")
    assert r["ok"] is False
    joined = "；".join(r["reasons"])
    assert "显存不足" in joined and "系统内存不足" in joined and "未检测到 NVIDIA GPU" in joined
    assert r["requirements"]["min_vram_gb"] == 24


def test_require_model_ready_raises_with_reasons():
    with pytest.raises(GpuEnvironmentError) as ei:
        require_model_ready("DeepSeek-R1-Distill-Qwen-7B", "bf16")
    assert len(ei.value.reasons) >= 3
    assert "拒绝启动" in str(ei.value)


def test_8xh100_passes_7b_bf16():
    r = check_model_fit("DeepSeek-R1-Distill-Qwen-7B", _env(), "bf16", backend="vllm")
    assert r["ok"] is True and r["reasons"] == []
    assert r["screening_24q_suitable"] is True


def test_single_24gb_4090_boundary():
    e = _env(n=1, vram_mb=24564, ram_gb=64, disk_gb=200, frameworks={"vllm": "0.8.5"})
    assert check_model_fit("DeepSeek-R1-Distill-Qwen-7B", e, "bf16", backend="vllm")["ok"] is True
    r14 = check_model_fit("DeepSeek-R1-Distill-Qwen-14B", e, "bf16", backend="vllm")
    assert r14["ok"] is False and any("显存不足" in x for x in r14["reasons"])
    r14q = check_model_fit("DeepSeek-R1-Distill-Qwen-14B", _env(n=1, vram_mb=24564, ram_gb=64, disk_gb=200,
                                                               frameworks={"vllm": "0.8.5"}), "4bit")
    # 4bit 估算显存 ~10–12GB，单卡 24GB 通过；但 4bit_est 的 ram 需求 32GB，64GB 足够
    assert r14q["ok"] is True


def test_32b_requires_80gb_single_or_dual_48():
    r = check_model_fit("DeepSeek-R1-Distill-Qwen-32B", _env(n=1, vram_mb=24564), "bf16")
    assert r["ok"] is False
    r_ok = check_model_fit("DeepSeek-R1-Distill-Qwen-32B", _env(n=1, vram_mb=81559), "bf16", backend="vllm")
    assert r_ok["ok"] is True


def test_full_r1_requires_multigpu_and_671b_assets():
    r1 = check_model_fit("DeepSeek-R1", _env(n=1, vram_mb=81559), "fp8")
    assert r1["ok"] is False
    assert any("GPU 数量不足" in x for x in r1["reasons"])
    assert any("显存不足" in x for x in r1["reasons"])
    assert r1["requirements"]["min_gpu_count"] == 8 and r1["requirements"]["disk_gb"] >= 690
    assert check_model_fit("DeepSeek-R1", _env(n=8, vram_mb=141000), "fp8", backend="vllm")["ok"] is True
    assert check_model_fit("DeepSeek-R1", _env(n=8), "fp8", backend="vllm")["ok"] is False  # 8×80GB=637<800
    v3 = check_model_fit("DeepSeek-V3-0324", _env(n=4, vram_mb=141000), "fp8")
    assert v3["ok"] is False  # 4×H200 141GB < 8 卡要求
    assert check_model_fit("DeepSeek-V3-0324", _env(n=8, vram_mb=141000), "fp8", backend="vllm")["ok"] is True


def test_ram_disk_shortage_reasons():
    e = _env(n=1, vram_mb=81559, ram_gb=8, disk_gb=10)
    r = check_model_fit("DeepSeek-R1-Distill-Qwen-7B", e, "bf16")
    assert r["ok"] is False
    txt = "；".join(r["reasons"])
    assert "系统内存不足" in txt and "磁盘剩余不足" in txt


def test_cpu_torch_and_missing_framework_reasons():
    e = _env(torch="2.15.0+cpu", cuda=False, frameworks={"vllm": None})
    r = check_model_fit("DeepSeek-R1-Distill-Qwen-7B", e, "bf16", backend="vllm")
    assert r["ok"] is False
    txt = "；".join(r["reasons"])
    assert "推理框架未安装：vllm" in txt
    e2 = _env(torch="2.15.0+cpu", cuda=False)
    r2 = check_model_fit("DeepSeek-R1-Distill-Qwen-7B", e2, "bf16", backend="vllm")
    assert r2["ok"] is False and any("CUDA 不可用" in x for x in r2["reasons"])
    r3 = check_model_fit("DeepSeek-R1-Distill-Qwen-7B", _env(torch=None), "bf16", backend="sglang")
    assert r3["ok"] is False and any("torch" in x for x in r3["reasons"])


def test_unknown_model_and_unsupported_precision():
    e = _env()
    assert check_model_fit("no-such-model", e, "bf16")["ok"] is False
    r = check_model_fit("DeepSeek-R1-Distill-Qwen-7B", e, "fp8")
    assert r["ok"] is False and "没有 fp8" in r["reasons"][0]


def test_cli_json_and_exit_code():
    cp = subprocess.run([sys.executable, "scripts/gpu_env_check.py", "--json"],
                        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert cp.returncode == 1
    data = json.loads(cp.stdout)
    assert data["environment"]["gpu_count"] == 0
    assert len(data["results"]) == 5
    assert all(not r["ok"] for r in data["results"])



def test_local_run_script_blocked_on_this_machine(tmp_path):
    run_id = "should-not-exist-blocked"
    cp = subprocess.run([sys.executable, "scripts/run_local_teacher_benchmark.py", "--run-id", run_id,
                         "--model-path", "/nonexistent/weights", "--revision", "abc1234", "--json",
                         "--out-root", str(tmp_path)],
                        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert cp.returncode == 2
    data = json.loads(cp.stdout)
    assert data["blocked"] is True and data["gate"] == "GPU_ENV_GATE"
    assert any("未检测到 NVIDIA GPU" in x for x in data["reasons"])
    assert list(tmp_path.iterdir()) == []  # 门禁拒绝：不创建任何运行目录/文件

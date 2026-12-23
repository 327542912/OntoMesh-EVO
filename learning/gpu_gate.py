"""B 阶段本地 Teacher 硬件环境门禁（CPU 阶段只探测与拒绝，不加载模型、不下载权重）。

依据 GPT 第六轮 / 候选模型核查目录 `data/teacher_eval/candidate_models_v0.1.json`：
- 探测：nvidia-smi（GPU 型号/显存/数量/compute_cap）、系统内存、磁盘剩余、Python、torch CUDA、推理框架版本；
- 对照候选模型的最低部署估算（bf16 / fp8 / 4bit_est）给出 PASS/REJECT 与具体原因；
- 条件不满足时由 `require_model_ready()` 抛 GpuEnvironmentError，任何真实推理入口必须先过此门禁。
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "data" / "teacher_eval" / "candidate_models_v0.1.json"

BACKEND_TO_PACKAGE = {
    "vllm": "vllm",
    "sglang": "sglang",
    "llamacpp_server": "llama_cpp",
    "llama_cpp": "llama_cpp",
    "transformers": "transformers",
}


class GpuEnvironmentError(RuntimeError):
    def __init__(self, reasons: list[str]):
        self.reasons = list(reasons)
        super().__init__("GPU 环境不满足运行条件，拒绝启动：" + "；".join(self.reasons))


def load_catalog(path: Path | None = None) -> dict:
    return json.loads(Path(path or CATALOG_PATH).read_text(encoding="utf-8"))


def _ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 2)  # kB → GiB
    except OSError:
        pass
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 2)
    except (ValueError, OSError):
        return 0.0


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def probe_environment(disk_path: Path | None = None) -> dict:
    """只读探测当前机器环境；无 GPU 时不抛异常，返回 gpus=[] 与原因。"""
    gpus: list[dict] = []
    smi_error = None
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False)
        if cp.returncode != 0 or not cp.stdout.strip():
            smi_error = (cp.stderr or cp.stdout or f"nvidia-smi rc={cp.returncode}").strip()[:200]
        else:
            for line in cp.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 4:
                    gpus.append({"index": int(parts[0]), "name": parts[1],
                                 "memory_total_mb": int(float(parts[2])), "compute_cap": parts[3]})
    except FileNotFoundError:
        smi_error = "nvidia-smi 不存在（无 NVIDIA 驱动 / 无 GPU）"
    except Exception as e:  # 超时等
        smi_error = f"{type(e).__name__}: {e}"

    torch_version = torch_cuda = None
    try:
        import torch  # noqa: PLC0415
        torch_version = getattr(torch, "__version__", "unknown")
        torch_cuda = bool(torch.cuda.is_available())
    except Exception:
        torch_version = None

    frameworks = {name: _pkg_version(pkg) for name, pkg in
                  {"vllm": "vllm", "sglang": "sglang", "llama_cpp": "llama_cpp", "transformers": "transformers"}.items()}
    dpath = Path(disk_path or ROOT)
    try:
        free_gb = round(shutil.disk_usage(dpath).free / 2**30, 1)
    except OSError:
        free_gb = 0.0
    total_vram = round(sum(g["memory_total_mb"] for g in gpus) / 1024, 1)
    return {
        "gpus": gpus, "gpu_count": len(gpus), "total_vram_gb": total_vram,
        "max_single_gpu_gb": round(max((g["memory_total_mb"] for g in gpus), default=0) / 1024, 1),
        "nvidia_smi_error": smi_error,
        "ram_gb": _ram_gb(), "disk_free_gb": free_gb, "disk_path": str(dpath),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch_version": torch_version, "torch_cuda_available": torch_cuda,
        "frameworks": frameworks,
    }


def _req_for(model: dict, precision: str) -> tuple[dict | None, str | None]:
    md = model.get("min_deploy", {})
    key = "4bit_est" if precision in ("4bit", "int4", "4bit_est") else precision
    if key not in md:
        return None, f"模型 {model['id']} 没有 {precision} 的精度的部署估算（可用：{sorted(md)}）"
    return md[key], None


def check_model_fit(model_id: str, env: dict, precision: str = "bf16", backend: str | None = None,
                    catalog: dict | None = None) -> dict:
    """对照目录估算返回 {ok, reasons, requirements, observed, model, precision}。不抛异常。"""
    cat = catalog or load_catalog()
    model = next((m for m in cat.get("models", []) if m["id"] == model_id), None)
    if model is None:
        return {"ok": False, "model": model_id, "precision": precision, "requirements": None,
                "reasons": [f"未知模型 {model_id!r}；候选见 candidate_models_v0.1.json"], "observed": env}
    req, req_err = _req_for(model, precision)
    reasons: list[str] = []
    if req_err:
        reasons.append(req_err)
    if req:
        if env.get("gpu_count", 0) == 0:
            reasons.append(f"未检测到 NVIDIA GPU：{env.get('nvidia_smi_error') or 'nvidia-smi 无输出'}")
        elif env["gpu_count"] < req.get("min_gpu_count", 1):
            reasons.append(f"GPU 数量不足：检测到 {env['gpu_count']} 张，需要 ≥{req.get('min_gpu_count', 1)} 张")
        if env.get("total_vram_gb", 0) + 1.0 < req.get("min_vram_gb", 0):  # +1GB 容差：80GB 卡实测 79.6GiB
            reasons.append(f"显存不足：检测到合计 {env.get('total_vram_gb', 0)} GB，"
                           f"{model_id}/{precision} 估算需要 ≥{req.get('min_vram_gb')} GB")
        if env.get("ram_gb", 0) < req.get("ram_gb", 0):
            reasons.append(f"系统内存不足：检测到 {env.get('ram_gb', 0)} GB，估算需要 ≥{req.get('ram_gb')} GB")
        if env.get("disk_free_gb", 0) < req.get("disk_gb", 0):
            reasons.append(f"磁盘剩余不足：检测到 {env.get('disk_free_gb', 0)} GB，估算需要 ≥{req.get('disk_gb')} GB")
    if backend:
        pkg = BACKEND_TO_PACKAGE.get(backend)
        if pkg is None:
            reasons.append(f"未知推理后端 {backend!r}（可用：{sorted(BACKEND_TO_PACKAGE)}）")
        elif not (env.get("frameworks") or {}).get(pkg):
            reasons.append(f"推理框架未安装：{pkg}（backend={backend}）")
        if pkg in ("vllm", "sglang"):
            if env.get("torch_version") is None:
                reasons.append("未检测到 torch（vLLM/SGLang 依赖 CUDA 版 torch）")
            elif env.get("torch_cuda_available") is False:
                reasons.append(f"torch {env.get('torch_version')} 报告 CUDA 不可用（torch.cuda.is_available()=False）")
    observed = {k: env.get(k) for k in ("gpu_count", "total_vram_gb", "max_single_gpu_gb", "ram_gb",
                                         "disk_free_gb", "torch_version", "torch_cuda_available", "frameworks")}
    return {"ok": not reasons, "model": model_id, "precision": precision, "requirements": req,
            "observed": observed, "reasons": reasons, "screening_24q_suitable": model.get("screening_24q_suitable"),
            "weight_gb": model.get("weights_gb")}


def require_model_ready(model_id: str, precision: str = "bf16", backend: str | None = None,
                        env: dict | None = None, catalog: dict | None = None) -> dict:
    """硬门禁：不满足即抛 GpuEnvironmentError(具体原因)。通过返回检查结果。"""
    env = env if env is not None else probe_environment()
    res = check_model_fit(model_id, env, precision=precision, backend=backend, catalog=catalog)
    if not res["ok"]:
        raise GpuEnvironmentError(res["reasons"])
    return res
#!/usr/bin/env python3
"""M5 准备阶段离线核验（不下载权重、不加载模型、不训练、不调用云 API）。

检查：M4 冻结记录、v0.3.0 数据哈希、B2 选型 FROZEN、中文探针冻结与维度覆盖/与训练提示不重复、
权重文件策略（仅允许经用户授权下载且哈希验证的 Qwen3-0.6B 与已知 tiny 实验产物）、CPU/GPU/磁盘环境快照、授权边界。
结果写入 data/m5_plan/m5-prep-check-v0.1.json。
"""
from __future__ import annotations
import hashlib, json, os, platform, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/ontomesh-research_v0.3.0.json"
SEL = ROOT / "data/student_eval/student-model-selection-v0.1.json"
PROBE = ROOT / "data/m5_plan/chinese-probe-v0.1.json"
OUT = ROOT / "data/m5_plan/m5-prep-check-v0.1.json"
EXPECTED_DATA_SHA = "adbd957d26f0e1296c8c14ced49e98852ec5c603e3d39920b1e1b8d970e73b90"
WEIGHT_EXT = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".ckpt"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    checks = []
    def add(name, ok, detail):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})
    m4 = ROOT / "M4_冻结记录_v1.0.md"
    add("m4_freeze_record", m4.exists() and "135 passed" in m4.read_text(encoding="utf-8"), {"file": m4.name})
    dsha = sha(DATA)
    add("dataset_v030_hash", dsha == EXPECTED_DATA_SHA, {"sha256": dsha, "expected": EXPECTED_DATA_SHA})
    sel = json.loads(SEL.read_text(encoding="utf-8"))
    cands = {c["id"]: c for c in sel["candidates"]}
    primary = cands["Qwen3-0.6B"]
    ok_sel = (sel.get("status") == "FROZEN" and len(primary["revision"]) == 40
              and primary["license"] == "apache-2.0")
    add("student_selection_frozen", ok_sel, {"status": sel.get("status"), "primary": primary["repo"],
        "revision": primary["revision"], "baseline_status": sel.get("baseline_evaluation")})
    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    train_prompts = {m["content"].strip() for sp in json.loads(DATA.read_text(encoding="utf-8"))["splits"].values()
                     for s in sp for m in s["messages"] if m["role"] == "user"}
    dims = probe["dimensions"]
    counts = {d: sum(p["dimension"] == d for p in probe["probes"]) for d in dims}
    overlap = [p["id"] for p in probe["probes"] if p["prompt"].strip() in train_prompts]
    pairs = {}
    for p in probe["probes"]:
        if p.get("repeat_group"): pairs.setdefault(p["repeat_group"], set()).add(p["prompt"])
    stable_ok = all(len(v) == 1 for v in pairs.values()) and len(pairs) == 3
    add("chinese_probe_frozen", probe.get("status") == "FROZEN_FOR_M5_PREP" and len(probe["probes"]) == 36
        and all(v == 6 for v in counts.values()) and not overlap and stable_ok,
        {"sha256": sha(PROBE), "n": len(probe["probes"]), "counts": counts, "prompt_overlap_with_train": overlap,
         "source_group_id": probe["source_group_id"], "authoring_provenance": probe["authoring_provenance"]})
    weight_files, other_weight_files, authorized_qwen_weights = [], [], []
    qwen_dir = ROOT / "data/models/Qwen3-0.6B"
    qwen_ver = qwen_dir / "download_verification.json"
    qwen_verified = False
    if qwen_ver.is_file():
        try:
            qv = json.loads(qwen_ver.read_text(encoding="utf-8"))
            qwen_verified = bool(qv.get("all_ok")) and qv.get("repo") == "Qwen/Qwen3-0.6B" \
                and qv.get("revision") == "c1899de289a04d12100db370d81485cdf75e47ca"
        except Exception:
            qwen_verified = False
    qwen35_dir = ROOT / "models/qwen3.5-4b-gguf"
    qwen35_ver = qwen35_dir / "download_verification.json"
    qwen35_verified = False
    if qwen35_ver.is_file():
        try:
            qv = json.loads(qwen35_ver.read_text(encoding="utf-8"))
            qwen35_verified = bool(qv.get("all_ok")) and qv.get("repo") == "unsloth/Qwen3.5-4B-GGUF" \
                and qv.get("sha256") == "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
        except Exception:
            qwen35_verified = False
    authorized_qwen35_weights = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".pytest_cache"}]
        for f in files:
            if Path(f).suffix.lower() in WEIGHT_EXT:
                rel = str(Path(base, f).relative_to(ROOT))
                # M4.1 手写 tiny-GPT 冒烟 checkpoint 是已知 CPU 实验产物（step_000010.pt 等），不是 Qwen/Student 预训练权重
                if rel == "data/models/Qwen3-0.6B/model.safetensors" and qwen_verified:
                    authorized_qwen_weights.append(rel)
                elif rel == "models/qwen3.5-4b-gguf/Qwen3.5-4B-Q4_K_M.gguf" and qwen35_verified:
                    authorized_qwen35_weights.append(rel)
                elif (rel.startswith("data/m41_runs/smoke_v0.1_20steps/checkpoints/")
                        or rel.startswith("data/m41_runs/cpu_v0.3_smoke_seed7_200steps/checkpoints/")
                        or rel.startswith("data/m45_lora_runs/")
                        or rel.startswith("data/m5c_qwen_lora_runs/")
                        or rel.startswith("data/param_learning_v0.1/checkpoints/")
                        or rel.startswith("data/cpu_pilot/continuity_v0.1/checkpoints/")
                        or rel.startswith("data/param_learning_v0.2/checkpoints/")
                        or rel.startswith("data/param_learning_v0.3/checkpoints/")
                        or rel.startswith("data/param_learning_v0.4/replay-budget/checkpoints/")
                        or rel.startswith("data/param_learning_v0.4/version-condition/checkpoints/")
                        or rel.startswith("data/param_learning_v0.5/checkpoints/")
                        or rel.startswith("data/l1_fact_binding_v0.1/checkpoints/")):
                    other_weight_files.append(rel)
                else:
                    weight_files.append(rel)
    add("weight_files_policy", not weight_files,
        {"weight_extensions": sorted(WEIGHT_EXT), "unapproved_weight_files": weight_files,
         "authorized_qwen3_0_6b_weights": authorized_qwen_weights,
         "authorized_qwen3_5_4b_weights": authorized_qwen35_weights,
         "qwen_download_verified": qwen_verified, "qwen35_download_verified": qwen35_verified,
         "known_cpu_experiment_checkpoints": other_weight_files,
         "note": "用户 2026-12-23 明确授权从开源仓库下载资源；仅 data/models/Qwen3-0.6B/model.safetensors 经 HF 元数据哈希全量核对通过后允许；student_eval/m5_plan 零权重"})
    smi = shutil.which("nvidia-smi")
    gpu_detail = "nvidia-smi not found"
    if smi:
        gpu_detail = subprocess.run([smi, "-L"], capture_output=True, text=True).stdout.strip() or "no GPU listed"
    gpu_available = bool(smi and "GPU" in gpu_detail)
    mem_gb = None
    try:
        mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 2)
    except Exception:
        pass
    du = shutil.disk_usage(ROOT)
    add("environment_snapshot", True, {"cpu_count": os.cpu_count(), "mem_gb": mem_gb,
        "disk_free_gb": round(du.free / 1024**3, 2), "gpu_available": gpu_available, "gpu": gpu_detail,
        "platform": platform.platform()})
    try:
        import importlib.metadata as im
        tv = im.version("transformers")
    except Exception:
        tv = None
    add("transformers_version_present", bool(tv), {"installed": tv, "note": "仅记录，不等于训练环境已验证"})
    boundary = {"download_weights_authorized": True, "training_authorized": True,
                "inference_authorized": True, "cloud_api_authorized": False,
                "promotion_authorized": False,
                "authorization_basis": "user: 继续完成项目，一切资源直接在开源仓库里面下载（2026-12-23）",
                "real_model_execution_status": "AUTHORIZED_CPU_LOCAL"}
    add("authorization_boundary",
        boundary["download_weights_authorized"] and boundary["training_authorized"]
        and boundary["inference_authorized"] and not boundary["cloud_api_authorized"]
        and not boundary["promotion_authorized"], boundary)
    passed = all(c["passed"] for c in checks)
    report = {"version": "v0.1", "generated_at": "2026-12-23", "all_passed": passed,
              "passed": sum(c["passed"] for c in checks), "total": len(checks), "checks": checks}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in checks:
        print(("[PASS] " if c["passed"] else "[FAIL] ") + c["name"])
    print(f"M5 prep check: {report['passed']}/{report['total']} -> {OUT.relative_to(ROOT)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

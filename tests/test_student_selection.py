"""M4.1-B2 学生底座选型证据完整性回归（不联网、不下载权重）。"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEL = ROOT / "data/student_eval/student-model-selection-v0.1.json"


def test_selection_evidence_hashes_match_snapshots():
    d = json.loads(SEL.read_text(encoding="utf-8"))
    assert d["status"] == "FROZEN"
    assert d["decision"]["primary"]["id"] == "Qwen3-0.6B"
    assert d["decision"]["primary"]["license"] == "apache-2.0"
    assert len(d["candidates"]) == 4
    for m in d["candidates"]:
        for rf, hf in (("license_file", "license_sha256"), ("readme_file", "readme_sha256"),
                       ("config_file", "config_sha256"), ("tokenizer_config_file", "tokenizer_config_sha256")):
            p = ROOT / m[rf]
            assert p.exists() and p.stat().st_size > 0
            assert hashlib.sha256(p.read_bytes()).hexdigest() == m[hf], (m["id"], rf)


def test_selection_has_training_and_gpu_boundaries():
    d = json.loads(SEL.read_text(encoding="utf-8"))
    assert "train 64" in d["training_plan"]["usage"]
    assert d["gpu_unblock_conditions"]["forbidden_now"]
    assert d["chinese_capability_eval_plan"]["status"].startswith("方案已定，尚未执行")


def test_offline_preflight_passed_without_training_authorization():
    d = json.loads(SEL.read_text(encoding="utf-8"))
    r = json.loads((ROOT / "data/student_eval/student-preflight-v0.1.json").read_text(encoding="utf-8"))
    assert r["all_passed"] is True
    assert r["training_authorized"] is False
    assert r["weight_files_present"] == []
    assert d["baseline_evaluation"]["status"] == "NOT_RUN_BLOCKED_GPU"
    # tokenizer 快照绝不是权重文件
    for p in (ROOT / "data/student_eval/tokenizer_snapshots").rglob("*"):
        assert p.suffix.lower() not in {".safetensors", ".bin", ".pt", ".pth", ".gguf"}

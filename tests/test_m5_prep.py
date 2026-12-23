"""M5 准备阶段：探针冻结/覆盖/与训练无重叠，离线预检 8/8 且授权边界不放开。"""
import hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "data/m5_plan/chinese-probe-v0.1.json"
DATA = ROOT / "data/ontomesh-research_v0.3.0.json"


def test_probe_frozen_36_six_dims_and_source_group():
    d = json.loads(PROBE.read_text(encoding="utf-8"))
    assert d["status"] == "FROZEN_FOR_M5_PREP" and d["source_group_id"] == "probe_zh_v1"
    assert len(d["probes"]) == 36
    assert all(sum(p["dimension"] == dim for p in d["probes"]) == 6 for dim in d["dimensions"])
    assert "not_training" not in d["intended_use"] and "not training data" in d["intended_use"]
    # 稳定性重复组：3 组，每组两次同题
    groups = {}
    for p in d["probes"]:
        if p.get("repeat_group"):
            groups.setdefault(p["repeat_group"], []).append(p)
    assert len(groups) == 3 and all(len(v) == 2 and v[0]["prompt"] == v[1]["prompt"] for v in groups.values())


def test_probe_prompts_do_not_overlap_training_prompts():
    probes = json.loads(PROBE.read_text(encoding="utf-8"))["probes"]
    data = json.loads(DATA.read_text(encoding="utf-8"))
    train_users = {m["content"].strip() for s in data["splits"]["train"]
                   for m in s["messages"] if m["role"] == "user"}
    assert not [p["id"] for p in probes if p["prompt"].strip() in train_users]
    assert len({p["id"] for p in probes}) == 36


def test_m5_prep_check_all_pass_with_download_training_authorization_only():
    r = subprocess.run([sys.executable, "scripts/m5_prep_check.py"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rep = json.loads((ROOT / "data/m5_plan/m5-prep-check-v0.1.json").read_text(encoding="utf-8"))
    assert rep["all_passed"] and rep["passed"] == rep["total"] == 8
    b = next(c for c in rep["checks"] if c["name"] == "authorization_boundary")["detail"]
    for k in ("download_weights_authorized", "training_authorized", "inference_authorized"):
        assert b[k] is True
    for k in ("cloud_api_authorized", "promotion_authorized"):
        assert b[k] is False
    assert b["real_model_execution_status"] == "AUTHORIZED_CPU_LOCAL"
    probe = next(c for c in rep["checks"] if c["name"] == "chinese_probe_frozen")["detail"]
    assert probe["sha256"] == hashlib.sha256(PROBE.read_bytes()).hexdigest()
    assert probe["n"] == 36 and not probe["prompt_overlap_with_train"]

"""M8.2 固定基线准入：空表拒绝实验模型、哈希绑定、越界/实验 adapter 拒绝、网关加载。"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pytest
from deployment.model_admission import evaluate_model_admission, load_production_registry, select_default_model_id, REGISTRY_FORMAT
from deployment.gateway import FixedBaselineGateway, ModelNotAdmittedError
from model.adapter import EchoAdapter

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "data/product/production_model_registry_v0.1.json"


def _write_reg(tmp_path, entry):
    p = tmp_path / "registry.json"
    p.write_text(json.dumps({"format": REGISTRY_FORMAT, "approved_models": {"base_approved": entry}}, ensure_ascii=False))
    return p


def test_empty_registry_denies_step32_and_gateway(tmp_path):
    empty = tmp_path / "empty_registry.json"
    empty.write_text(json.dumps({"format": REGISTRY_FORMAT, "approved_models": {}}))
    assert load_production_registry(empty)["approved_models"] == {}
    d = evaluate_model_admission(empty, "lora_49a14a099fc93e7a")
    assert d["admitted"] is False and d["code"] == "NO_PRODUCTION_MODEL_SELECTED"
    gw = FixedBaselineGateway(registry_path=empty, model_id="lora_49a14a099fc93e7a")
    with pytest.raises(ModelNotAdmittedError):
        gw.initialize()


def test_approved_entry_requires_weights_hash_and_authorized_approval(tmp_path):
    weights = tmp_path / "weights.bin"; weights.write_bytes(b"fixed-baseline-weights")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    base = {
        "status": "APPROVED", "approval": {"approved_by": "user:qiu", "approved_at": "2026-12-23T08:00:00Z"},
        "weights_path": "weights.bin", "weights_sha256": sha,
    }
    reg = _write_reg(tmp_path, base)
    assert evaluate_model_admission(reg, "base_approved", base_dir=tmp_path)["admitted"] is True
    # GGUF 权重自动推断 llama.cpp 后端
    gg = tmp_path / "model.gguf"; gg.write_bytes(b"gguf")
    gentry = dict(base, weights_path="model.gguf", weights_sha256=hashlib.sha256(gg.read_bytes()).hexdigest(),
                  inference={"n_ctx": 2048})
    gd = evaluate_model_admission(_write_reg(tmp_path, gentry), "base_approved", base_dir=tmp_path)
    assert gd["admitted"] is True and gd["adapter_kind"] == "llamacpp" and gd["inference"]["n_ctx"] == 2048
    reg = _write_reg(tmp_path, base)
    # tamper weights
    weights.write_bytes(b"tampered")
    assert evaluate_model_admission(reg, "base_approved", base_dir=tmp_path)["code"] == "WEIGHTS_HASH_MISMATCH"
    # unauthorized approver
    weights.write_bytes(b"fixed-baseline-weights")
    bad = dict(base); bad["approval"] = {"approved_by": "model:auto", "approved_at": "2026-12-23T08:00:00Z"}
    assert evaluate_model_admission(_write_reg(tmp_path, bad), "base_approved", base_dir=tmp_path)["code"] == "APPROVAL_NOT_AUTHORIZED"
    # experiment adapter forbidden
    exp = dict(base); exp["adapter_id"] = "lora_49a14a099fc93e7a"; exp["promotion_state"] = "NOT_PROMOTED"
    assert evaluate_model_admission(_write_reg(tmp_path, exp), "base_approved", base_dir=tmp_path)["code"] == "EXPERIMENT_ADAPTER_FORBIDDEN"
    # path escape
    esc = dict(base); esc["weights_path"] = "../outside.bin"
    assert evaluate_model_admission(_write_reg(tmp_path, esc), "base_approved", base_dir=tmp_path)["code"] == "WEIGHTS_PATH_ESCAPE"


def test_gateway_loads_only_admitted_fixed_baseline(tmp_path):
    weights = tmp_path / "weights.bin"; weights.write_bytes(b"fixed-baseline-weights")
    entry = {"status": "APPROVED", "approval": {"approved_by": "user:qiu", "approved_at": "2026-12-23T08:00:00Z"},
             "weights_path": "weights.bin", "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    reg = _write_reg(tmp_path, entry)
    gw = FixedBaselineGateway(registry_path=reg, model_id="base_approved", adapter_factory=lambda: EchoAdapter("fixed-base"), base_dir=tmp_path)
    info = gw.initialize()
    assert info["ok"] is True and info["decision"]["admitted"] is True
    out = gw.chat([{"role": "user", "content": "你好"}])
    assert "你好" in out.text
    # 不可热切换：再次 initialize 前已加载状态不变
    assert gw.describe()["loaded"] is True


def test_gateway_passes_resolved_model_dir_to_adapter_factory(tmp_path):
    weights = tmp_path / "weights.bin"; weights.write_bytes(b"fixed-baseline-weights")
    entry = {"status": "APPROVED", "approval": {"approved_by": "user:qiu", "approved_at": "2026-12-23T08:00:00Z"},
             "weights_path": "weights.bin", "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    reg = _write_reg(tmp_path, entry)
    captured = {}
    def factory(decision):
        captured.update(decision); return EchoAdapter("fixed-base")
    gw = FixedBaselineGateway(registry_path=reg, model_id="base_approved", adapter_factory=factory, base_dir=tmp_path)
    info = gw.initialize()
    assert info["ok"] and captured["model_path"] == str(tmp_path.resolve())


def test_select_default_model_prefers_default_production_flag(tmp_path):
    p = tmp_path / "registry.json"
    p.write_text(json.dumps({"format": REGISTRY_FORMAT, "approved_models": {
        "a_model": {"status": "APPROVED"},
        "z_model": {"status": "APPROVED", "default_production": True},
    }}))
    assert select_default_model_id(p) == "z_model"
    p.write_text(json.dumps({"format": REGISTRY_FORMAT, "approved_models": {"a_model": {"status": "APPROVED"}}}))
    assert select_default_model_id(p) == "a_model"
    p.write_text(json.dumps({"format": REGISTRY_FORMAT, "approved_models": {}}))
    assert select_default_model_id(p) == ""

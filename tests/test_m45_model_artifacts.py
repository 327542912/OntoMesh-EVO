"""M4.5 Checkpoint / LoRA Adapter 元数据登记、完整性校验与回滚接口测试（仅临时库/临时文件）。"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from core.config import Config
from memory.database import Database
from training.model_artifacts import (
    ArtifactError, ArtifactRegistry, ArtifactVerificationError, digest_artifact_path,
    make_artifact_manifest,
)
from training.registry import ModelRegistry

ROOT = Path(__file__).resolve().parent.parent


def _db(tmp_path: Path) -> Database:
    db = Database(tmp_path / "m45.db")
    db.init_schema()
    return db


def _file(tmp_path: Path, name: str = "model.pt", data: bytes = b"weights-v1") -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _lora_dir(tmp_path: Path) -> Path:
    d = tmp_path / "adapter"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"lora-tensor-data")
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8")
    return d


def _passing_evals(reg: ModelRegistry, mid: str):
    reg.record_evaluation(mid, "m41_holdout", {
        "val_exact_match": 0.25, "test_exact_match": 0.20,
        "val_non_empty_rate": 1.0, "test_non_empty_rate": 1.0,
    })
    reg.record_evaluation(mid, "m41_regression", {"passed": True})


def test_register_checkpoint_manifest_and_idempotent_no_overwrite(tmp_path):
    db = _db(tmp_path)
    reg = ArtifactRegistry(db)
    p = _file(tmp_path, "ckpt.pt", b"checkpoint-bytes")
    res = reg.register_checkpoint(
        path=p, name="CPU 训练 600 步", role="STUDENT", base_model="tinygpt-smoke",
        license="MIT", dataset_sha256="sha256:" + "a" * 64,
        training_config={"steps": 600, "seed": 7, "lr": 0.003},
        metrics={"val_exact_match": 0.25}, actor="user:qiu",
    )
    assert res["already_registered"] is False and res["verification"]["ok"] is True
    mid = res["model"]["id"]
    assert mid.startswith("ckpt_") and len(mid) == 21
    art = res["artifact"]
    assert art["kind"] == "CHECKPOINT" and art["entry_type"] == "file"
    assert art["content_sha256"] == digest_artifact_path(p)["content_sha256"]
    assert art["manifest"]["role"] == "STUDENT"
    assert art["manifest"]["base_model"] == "tinygpt-smoke"
    assert art["manifest"]["training_config"] == {"steps": 600, "seed": 7, "lr": 0.003}
    assert res["model"]["metrics"]["val_exact_match"] == 0.25
    row = reg.models.get(mid)
    assert row["status"] == "REGISTERED" and row["path"] == str(p.resolve())
    assert [e["event_type"] for e in reg.events(mid)] == ["REGISTERED"]
    # 重复登记同一制品：幂等返回既有版本，不覆盖、不重复事件
    again = reg.register_checkpoint(
        path=p, name="另一名称", role="STUDENT", base_model="tinygpt-smoke",
        license="MIT", dataset_sha256="sha256:" + "a" * 64,
        training_config={"lr": 0.003, "seed": 7, "steps": 600},
        metrics={"val_exact_match": 0.25}, actor="user:qiu",
    )
    assert again["already_registered"] is True and again["model"]["id"] == mid
    assert again["model"]["name"] == "CPU 训练 600 步"
    assert len(reg.list_artifacts()) == 1
    assert [e["event_type"] for e in reg.events(mid)] == ["REGISTERED"]


def test_register_checkpoint_without_license_allowed_but_lora_requires_governance_fields(tmp_path):
    db = _db(tmp_path); reg = ArtifactRegistry(db)
    p = _file(tmp_path)
    res = reg.register_checkpoint(path=p, base_model="tinygpt")
    assert res["verification"]["ok"] is True
    d = _lora_dir(tmp_path)
    good_adapter = {"method": "LORA", "rank": 16, "alpha": 32, "target_modules": ["q_proj", "k_proj"]}
    for kwargs, msg in [
        (dict(base_model="", license="Apache-2.0", adapter=good_adapter), "base_model"),
        (dict(base_model="Qwen3-0.6B", license="", adapter=good_adapter), "license"),
        (dict(base_model="Qwen3-0.6B", license="Apache-2.0", adapter={**good_adapter, "method": "QLORA"}), "LORA"),
        (dict(base_model="Qwen3-0.6B", license="Apache-2.0", adapter={**good_adapter, "rank": 0}), "rank"),
        (dict(base_model="Qwen3-0.6B", license="Apache-2.0", adapter={**good_adapter, "rank": True}), "rank"),
        (dict(base_model="Qwen3-0.6B", license="Apache-2.0", adapter={**good_adapter, "target_modules": []}), "target_modules"),
        (dict(base_model="Qwen3-0.6B", license="Apache-2.0", adapter={**good_adapter, "alpha": -1}), "alpha"),
    ]:
        with pytest.raises(ArtifactError):
            reg.register_lora_adapter(path=d, **kwargs)
    assert len(reg.list_artifacts(kind="LORA_ADAPTER")) == 0


def test_register_lora_directory_manifest_verify_and_tamper_detection(tmp_path):
    db = _db(tmp_path); reg = ArtifactRegistry(db)
    d = _lora_dir(tmp_path)
    res = reg.register_lora_adapter(
        path=d, name="Qwen3 LoRA r16", base_model="Qwen/Qwen3-0.6B@c1899de",
        license="Apache-2.0", adapter={"method": "LORA", "rank": 16, "alpha": 32,
                                       "target_modules": ["v_proj", "q_proj", "q_proj"]},
        dataset_sha256="sha256:" + "b" * 64,
        training_config={"epochs": 1, "max_length": 1024, "lr": 1e-4, "seed": 7},
    )
    assert res["verification"]["ok"] is True
    mid = res["model"]["id"]
    assert mid.startswith("lora_")
    art = res["artifact"]
    assert art["entry_type"] == "directory" and art["manifest"]["file_count"] == 2
    adapter = art["manifest"]["adapter"]
    assert adapter == {"method": "LORA", "rank": 16, "alpha": 32,
                       "target_modules": ["q_proj", "v_proj"]}  # 去重+排序规范化
    # 修改目录中任一文件：校验失败且不自动修复/覆盖
    (d / "adapter_model.safetensors").write_bytes(b"tampered")
    v = reg.verify_artifact(mid)
    assert v["ok"] is False and any("摘要不匹配" in r for r in v["reasons"])
    assert reg.models.get(mid)["status"] == "REGISTERED"
    # 缺失路径
    (d / "adapter_model.safetensors").unlink()
    v2 = reg.verify_artifact(mid)
    assert v2["ok"] is False


def test_training_config_canonical_hash_and_input_validation(tmp_path):
    db = _db(tmp_path); reg = ArtifactRegistry(db)
    p1 = _file(tmp_path, "a.pt", b"same")
    p2 = _file(tmp_path, "b.pt", b"same")
    cfg_a = {"seed": 7, "nested": {"b": 2, "a": 1}}
    cfg_b = {"nested": {"a": 1, "b": 2}, "seed": 7}
    m1, h1 = make_artifact_manifest(kind="CHECKPOINT", role="STUDENT", path=p1, training_config=cfg_a)
    m2, h2 = make_artifact_manifest(kind="CHECKPOINT", role="STUDENT", path=p2, training_config=cfg_b)
    assert h1 == h2 and m1["training_config_sha256"] == m2["training_config_sha256"]
    assert m1["content_sha256"] == m2["content_sha256"]
    with pytest.raises(ArtifactError):
        make_artifact_manifest(kind="CHECKPOINT", role="STUDENT", path=p1,
                               training_config={"bad": float("nan")})
    with pytest.raises(ArtifactError):
        make_artifact_manifest(kind="CHECKPOINT", role="STUDENT", path=p1,
                               dataset_sha256="md5:abc")
    with pytest.raises(ArtifactError):
        make_artifact_manifest(kind="CHECKPOINT", role="UNKNOWN", path=p1)
    with pytest.raises(ArtifactError):
        make_artifact_manifest(kind="CHECKPOINT", role="STUDENT", path=tmp_path / "missing.pt")
    with pytest.raises(ArtifactError):
        reg.register_checkpoint(path=tmp_path, role="STUDENT")  # 目录不是 checkpoint 文件


def test_manifest_hash_and_id_tamper_detected_readonly(tmp_path):
    db = _db(tmp_path); reg = ArtifactRegistry(db)
    p = _file(tmp_path)
    res = reg.register_checkpoint(path=p, base_model="tinygpt", training_config={"steps": 10})
    mid = res["model"]["id"]
    # 直接篡改 DB 中清单字段（模拟元数据篡改）
    with db.transaction() as conn:
        row = conn.execute("SELECT metrics FROM model_versions WHERE id=?", (mid,)).fetchone()
        m = json.loads(row["metrics"])
        m["artifact"]["manifest"]["role"] = "BASE"
        conn.execute("UPDATE model_versions SET metrics=? WHERE id=?", (json.dumps(m), mid))
    v = reg.verify_artifact(mid)
    assert v["ok"] is False
    assert "manifest_hash 与规范清单不一致" in v["reasons"]
    assert any("role 与登记行不一致" in r for r in v["reasons"])
    # 再次用原清单登记同一 id：DB 元数据不同，必须拒绝覆盖
    with pytest.raises(ArtifactError):
        reg.register_checkpoint(path=p, base_model="tinygpt", training_config={"steps": 10})


def test_rollback_interface_requires_integrity_gate_license_and_human_actor(tmp_path):
    db = _db(tmp_path); reg = ArtifactRegistry(db)
    p1 = _file(tmp_path, "v1.pt", b"v1")
    p2 = _file(tmp_path, "v2.pt", b"v2")
    a = reg.register_checkpoint(path=p1, name="v1", base_model="tinygpt")
    b = reg.register_checkpoint(path=p2, name="v2", base_model="tinygpt")
    id_a, id_b = a["model"]["id"], b["model"]["id"]
    _passing_evals(reg.models, id_a); _passing_evals(reg.models, id_b)
    reg.models.promote(id_a, actor="user:qiu")
    reg.models.promote(id_b, actor="user:qiu")
    assert reg.models.get(id_a)["status"] == "ROLLED_BACK"
    assert reg.models.get(id_b)["status"] == "ACTIVE"
    # 非人工主体不能回滚
    with pytest.raises(ValueError):
        reg.rollback_artifact(id_a, actor="model:auto", note="x")
    # 目标制品被篡改 → 拒绝回滚，状态保持不变
    p1.write_bytes(b"v1-tampered")
    with pytest.raises(ArtifactVerificationError):
        reg.rollback_artifact(id_a, actor="user:qiu", note="回滚 v1")
    assert reg.models.get(id_a)["status"] == "ROLLED_BACK"
    assert reg.models.get(id_b)["status"] == "ACTIVE"
    # 恢复原文件后校验通过，允许回滚（仍受既有评估门禁约束）
    p1.write_bytes(b"v1")
    assert reg.verify_artifact(id_a)["ok"] is True
    rolled = reg.rollback_artifact(id_a, actor="user:qiu", note="回滚 v1")
    assert rolled["status"] == "ACTIVE"
    assert reg.models.get(id_b)["status"] == "ROLLED_BACK"
    ev = [e["event_type"] for e in reg.events(id_a)]
    assert "ROLLED_BACK_TO" in ev
    # 未通过评估门禁的制品即使完整也不能回滚
    p3 = _file(tmp_path, "v3.pt", b"v3")
    c = reg.register_checkpoint(path=p3, name="v3", base_model="tinygpt")
    with pytest.raises(ValueError):
        reg.rollback_artifact(c["model"]["id"], actor="user:qiu")


def test_list_artifacts_filters_and_ignores_non_artifact_model_versions(tmp_path):
    db = _db(tmp_path); reg = ArtifactRegistry(db)
    p = _file(tmp_path)
    ck = reg.register_checkpoint(path=p, role="STUDENT")
    d = _lora_dir(tmp_path)
    lo = reg.register_lora_adapter(
        path=d, base_model="Qwen3-0.6B", license="Apache-2.0",
        adapter={"rank": 8, "target_modules": ["q_proj"]}, role="STUDENT",
    )
    # 既有普通模型登记不被当作 M4.5 制品
    reg.models.register(model_id="plain_model", name="plain", role="BASE")
    assert reg.get_artifact("plain_model") is None
    assert reg.verify_artifact("plain_model")["ok"] is False
    assert len(reg.list_artifacts()) == 2
    assert {x["artifact"]["kind"] for x in reg.list_artifacts()} == {"CHECKPOINT", "LORA_ADAPTER"}
    assert [x["model"]["id"] for x in reg.list_artifacts(kind="LORA_ADAPTER")] == [lo["model"]["id"]]
    assert [x["model"]["id"] for x in reg.list_artifacts(kind="CHECKPOINT")] == [ck["model"]["id"]]
    assert reg.list_artifacts(role="BASE") == []
    checked = reg.list_artifacts(verify=True)
    assert all(x["verification"]["ok"] for x in checked)
    with pytest.raises(ArtifactError):
        reg.list_artifacts(kind="UNKNOWN")


def test_cli_register_verify_and_readonly_real_db_untouched(tmp_path):
    db_path = tmp_path / "cli.db"
    p = _file(tmp_path, "cli.pt", b"cli-weights")
    script = ROOT / "scripts" / "m45_model_artifacts_cli.py"
    cp = subprocess.run(
        [sys.executable, str(script), "--db", str(db_path), "register-checkpoint",
         "--path", str(p), "--name", "CLI checkpoint", "--base-model", "tinygpt",
         "--training-config", json.dumps({"steps": 3})],
        capture_output=True, text=True, timeout=30,
    )
    assert cp.returncode == 0, cp.stderr
    out = json.loads(cp.stdout)
    assert out["verification"]["ok"] is True and out["already_registered"] is False
    mid = out["model"]["id"]
    cp2 = subprocess.run([sys.executable, str(script), "--db", str(db_path), "verify", mid],
                         capture_output=True, text=True, timeout=30)
    assert cp2.returncode == 0 and json.loads(cp2.stdout)["ok"] is True
    # 真实研究库只读检查与哈希不变（CLI 不默认连接真实库）
    real = ROOT / "data" / "ontomesh_evo.db"
    before = hashlib.sha256(real.read_bytes()).hexdigest()
    assert before == "e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad"
    ro = Database(real, readonly=True)
    with ro.cursor() as conn:
        assert conn.execute("SELECT COUNT(*) FROM model_versions WHERE id LIKE 'ckpt_%' OR id LIKE 'lora_%'").fetchone()[0] == 0
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 7
    assert hashlib.sha256(real.read_bytes()).hexdigest() == before
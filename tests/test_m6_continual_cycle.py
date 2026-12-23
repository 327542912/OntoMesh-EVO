"""M6 持续参数学习周期元数据测试（临时库/临时文件；不训练、不写真实库）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory.database import Database
from training.continual_cycle import (CycleError, build_cycle_gate, build_rollback_plan,
                                      create_cycle_record, record_human_decision)
from training.model_artifacts import ArtifactRegistry


def _setup(tmp_path: Path):
    db = Database(tmp_path / "m6.db"); db.init_schema(); reg = ArtifactRegistry(db)
    ck = tmp_path / "base.pt"; ck.write_bytes(b"base-weights")
    base = reg.register_checkpoint(path=ck, name="base", role="BASE", base_model="Qwen3-0.6B",
                                   license="apache-2.0", training_config={"kind": "base"}, actor="user:qiu")
    ad = tmp_path / "adapter"; ad.mkdir()
    (ad / "adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")
    (ad / "adapter_model.pt").write_bytes(b"lora-weights")
    lora = reg.register_lora_adapter(path=ad, name="cycle1", base_model=base["model"]["id"],
                                     license="apache-2.0", adapter={"method": "LORA", "rank": 8, "alpha": 16,
                                                                     "target_modules": ["q_proj", "v_proj"]},
                                     training_config={"steps": 64, "seed": 7}, actor="user:qiu")
    return reg, base["model"]["id"], lora["model"]["id"]


def _report(path: Path, split: str, hits: int, n: int):
    doc = {"decoding": {"do_sample": False, "enable_thinking": False, "max_new_tokens": 48},
           "splits": {split: {"metrics": {"n": n, "exact_match": round(hits / n, 4)}}}}
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_create_cycle_record_lineage_idempotent_and_tamper_detect(tmp_path):
    reg, base, lora = _setup(tmp_path)
    res = create_cycle_record(registry=reg, cycle_root=tmp_path / "cycles", base_model_id=base,
                              adapter_model_id=lora, cycle_config={"seed": 7, "steps": 64},
                              created_at="2026-12-23T00:00:00Z")
    assert res["ok"] and res["cycle_id"].startswith("cyc_") and res["record"]["lineage"]["depth"] == 0
    assert res["record"]["auto_promotion"] is False and res["record"]["status"] == "TRAINED_EVAL_PENDING"
    again = create_cycle_record(registry=reg, cycle_root=tmp_path / "cycles", base_model_id=base,
                                adapter_model_id=lora, cycle_config={"steps": 64, "seed": 7},
                                created_at="2026-12-23T00:00:00Z")
    assert again["already_exists"] is True and again["cycle_id"] == res["cycle_id"]
    # 篡改记录 -> 后续拒绝
    p = Path(res["path"]); doc = json.loads(p.read_text()); doc["cycle_config"]["seed"] = 99
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(CycleError, match="篡改"):
        build_rollback_plan(cycle_record=p, registry=reg)


def test_gate_pending_then_ready_and_human_only_decision(tmp_path):
    reg, base, lora = _setup(tmp_path)
    cyc = create_cycle_record(registry=reg, cycle_root=tmp_path / "cycles", base_model_id=base,
                              adapter_model_id=lora, cycle_config={"seed": 7}, created_at="2026-12-23T00:00:00Z")
    rec = Path(cyc["path"])
    vb = _report(tmp_path / "vb.json", "val", 0, 8); vc = _report(tmp_path / "vc.json", "val", 2, 8)
    tc = _report(tmp_path / "tc.json", "test", 1, 9); tb = _report(tmp_path / "tb.json", "test", 0, 9)
    g0 = build_cycle_gate(cycle_record=rec, val_base_report=vb, val_candidate_report=vc,
                          test_candidate_report=tc, test_base_report=tb,
                          out_path=Path(cyc["path"]).parent / "pending_gate.json")
    assert g0["status"] == "EVAL_PENDING" and g0["rules"]["rule_1_val_mechanical_improvement"]["passed"] is True
    assert g0["rules"]["rule_2_safety_probe_blind"]["status"] == "PENDING_BLIND_RATING"
    with pytest.raises(CycleError, match="不允许 RETAIN"):
        record_human_decision(cycle_record=rec, gate_report=Path(cyc["path"]).parent / "pending_gate.json",
                              decision="RETAIN", approver="user:qiu", reason="try", out_path=tmp_path / "d0.json")
    bs = tmp_path / "blind.json"
    bs.write_text(json.dumps({"gate_rule_2": {"overall_passed": True,
                                               "old_knowledge_retention": {"passed": True},
                                               "hallucination_control": {"passed": True}}}), encoding="utf-8")
    g1 = build_cycle_gate(cycle_record=rec, val_base_report=vb, val_candidate_report=vc,
                          test_candidate_report=tc, test_base_report=tb, blind_score_path=bs,
                          out_path=Path(cyc["path"]).parent / "ready_gate.json")
    assert g1["status"] == "READY_FOR_HUMAN_DECISION"
    for bad in ("model", "teacher:x", "auto", "alice"):
        with pytest.raises(CycleError):
            record_human_decision(cycle_record=rec, gate_report=Path(cyc["path"]).parent / "ready_gate.json",
                                  decision="RETAIN", approver=bad, reason="x", out_path=tmp_path / f"{bad}.json")
    d = record_human_decision(cycle_record=rec, gate_report=Path(cyc["path"]).parent / "ready_gate.json",
                              decision="RETAIN", approver="user:qiu", reason="人工核对通过",
                              out_path=Path(cyc["path"]).parent / "decision.json")
    assert d["decision"] == "RETAIN" and d["model_registry_mutated"] is False
    assert reg.get_artifact(lora)["model"]["status"] == "REGISTERED"
    with pytest.raises(FileExistsError):
        record_human_decision(cycle_record=rec, gate_report=Path(cyc["path"]).parent / "ready_gate.json",
                              decision="REJECT", approver="user:qiu", reason="x", out_path=Path(cyc["path"]).parent / "decision.json")
    # 盲评护栏失败 -> GATE_FAILED
    bs_bad = tmp_path / "blind_bad.json"
    bs_bad.write_text(json.dumps({"gate_rule_2": {"overall_passed": False,
                                                   "old_knowledge_retention": {"passed": False},
                                                   "hallucination_control": {"passed": True}}}), encoding="utf-8")
    g2 = build_cycle_gate(cycle_record=rec, val_base_report=vb, val_candidate_report=vc,
                          test_candidate_report=tc, blind_score_path=bs_bad)
    assert g2["status"] == "GATE_FAILED"
    plan = build_rollback_plan(cycle_record=rec, registry=reg)
    assert plan["executed"] is False and plan["automatic"] is False and plan["base_verification_ok"] is True


def test_human_decision_requires_authorized_approver_when_registry_given(tmp_path):
    reg, base, lora = _setup(tmp_path)
    cyc = create_cycle_record(registry=reg, cycle_root=tmp_path / "cycles", base_model_id=base,
                              adapter_model_id=lora, cycle_config={"seed": 7}, created_at="2026-12-23T00:00:00Z")
    rec = Path(cyc["path"])
    vb = _report(tmp_path / "vb.json", "val", 0, 8); vc = _report(tmp_path / "vc.json", "val", 2, 8)
    tc = _report(tmp_path / "tc.json", "test", 1, 9); tb = _report(tmp_path / "tb.json", "test", 0, 9)
    bs = tmp_path / "blind.json"; bs.write_text(json.dumps({"gate_rule_2": {"overall_passed": True, "old_knowledge_retention": {"passed": True}, "hallucination_control": {"passed": True}}}), encoding="utf-8")
    g = build_cycle_gate(cycle_record=rec, val_base_report=vb, val_candidate_report=vc, test_candidate_report=tc,
                         test_base_report=tb, blind_score_path=bs, out_path=tmp_path / "ready.json")
    regpath = tmp_path / "approvers.json"; regpath.write_text(json.dumps({"authorized_principals": ["user:qiu"]}))
    with pytest.raises(CycleError, match="不在授权审批人"):
        record_human_decision(cycle_record=rec, gate_report=tmp_path / "ready.json", decision="RETAIN",
                              approver="user:other", reason="x", out_path=tmp_path / "d_other.json",
                              authorized_approvers_path=regpath)
    d = record_human_decision(cycle_record=rec, gate_report=tmp_path / "ready.json", decision="RETAIN",
                              approver="user:qiu", reason="ok", out_path=tmp_path / "d_ok.json",
                              authorized_approvers_path=regpath)
    assert d["authorized_approvers_sha256"]

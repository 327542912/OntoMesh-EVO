"""M6 持续参数学习周期元数据（CPU 侧，不启动训练、不自动晋级、不写真实研究库）。

职责边界：
- 将「不可变冻结底座 + 本次独立 LoRA Adapter + 数据/训练配置」登记为一个内容寻址 cycle record；
- 依据已有 val/test 报告与盲评安全护栏（blind_rubric score）生成只读门禁报告；
- 人工主体（user:<id>）可追加决策记录 RETAIN / REJECT；模型/Teacher/auto 无权决策；
- 不修改 ModelRegistry 的 ACTIVE 状态、不修改知识节点 CONSOLIDATED 状态、不自动执行回滚或合并。
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from training.model_artifacts import ArtifactRegistry

CYCLE_FORMAT = "ontomesh-continual-cycle/1"
GATE_FORMAT = "ontomesh-continual-cycle-gate/1"
DECISION_FORMAT = "ontomesh-continual-cycle-decision/1"
_USER_RE = re.compile(r"^user:[^\s]+$")


class CycleError(ValueError):
    pass


def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _forbidden_actor(actor: str) -> bool:
    a = (actor or "").strip().lower()
    return a in {"", "model", "teacher", "auto"} or a.startswith(("model:", "teacher:", "auto:"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _load_json(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CycleError(f"{field} 必须是非空字符串")
    return value.strip()


def _report_split_report(path: Path | str, expected_split: str) -> tuple[dict[str, Any], dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise CycleError(f"评估报告不存在: {p}")
    doc = _load_json(p)
    if not isinstance(doc.get("decoding"), dict):
        raise CycleError(f"不是 M5-C 研究评估报告（缺 decoding）: {p}")
    split = doc.get("splits", {}).get(expected_split)
    if not isinstance(split, dict) or not isinstance(split.get("metrics"), dict):
        raise CycleError(f"报告缺少 split={expected_split}: {p}")
    metrics = split["metrics"]
    n = int(metrics.get("n", 0))
    if n <= 0:
        raise CycleError(f"split={expected_split} n 非法: {p}")
    exact = float(metrics.get("exact_match"))
    expected_hits = int(round(exact * n))
    if abs(exact - expected_hits / n) > 1e-3:
        raise CycleError(f"exact_match 与 n 不一致: {p}")
    return doc, metrics, _sha256_file(p)


def _hits(metrics: dict[str, Any]) -> tuple[int, int]:
    n = int(metrics["n"])
    return int(round(float(metrics["exact_match"]) * n)), n


def create_cycle_record(*, registry: ArtifactRegistry, cycle_root: Path | str, base_model_id: str,
                        adapter_model_id: str, cycle_config: dict[str, Any],
                        parent_cycle_record: Path | str | None = None, created_at: str | None = None) -> dict[str, Any]:
    base_v = registry.verify_artifact(base_model_id)
    if not base_v.get("ok") or base_v.get("kind") != "CHECKPOINT":
        raise CycleError(f"底座必须是完整 CHECKPOINT: {base_model_id} verify={base_v.get('reasons')}")
    ad_v = registry.verify_artifact(adapter_model_id)
    if not ad_v.get("ok") or ad_v.get("kind") != "LORA_ADAPTER":
        raise CycleError(f"Adapter 必须是完整 LORA_ADAPTER: {adapter_model_id} verify={ad_v.get('reasons')}")
    ad = registry.get_artifact(adapter_model_id)
    if ad is None or ad["model"].get("base_model") != base_model_id:
        raise CycleError("Adapter base_model 与给定 base_model_id 不一致")
    if not isinstance(cycle_config, dict) or not cycle_config:
        raise CycleError("cycle_config 必须是非空对象")

    parent = None
    if parent_cycle_record is not None:
        pp = Path(parent_cycle_record)
        if not pp.is_file():
            raise CycleError(f"父周期记录不存在: {pp}")
        parent = _load_json(pp)
        if parent.get("format") != CYCLE_FORMAT:
            raise CycleError("父周期记录 format 非法")
        if parent.get("base_model_id") != base_model_id:
            raise CycleError("父周期 base_model_id 不一致")
        if parent.get("adapter_model_id") == adapter_model_id:
            raise CycleError("子周期不能复用父周期 adapter")
        parent_ref = {"cycle_id": parent["cycle_id"], "record_sha256": _sha256_file(pp),
                      "adapter_model_id": parent["adapter_model_id"]}
        depth = int(parent.get("lineage", {}).get("depth", 0)) + 1
        root = parent.get("lineage", {}).get("root_cycle_id", parent["cycle_id"])
    else:
        parent_ref = None
        depth = 0
        root = None

    identity = {
        "format": CYCLE_FORMAT, "base_model_id": base_model_id,
        "base_content_sha256": base_v["content_sha256"],
        "adapter_model_id": adapter_model_id,
        "adapter_content_sha256": ad_v["content_sha256"],
        "cycle_config": cycle_config, "parent": parent_ref,
    }
    ident_hash = hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()
    cycle_id = "cyc_" + ident_hash[:16]
    if root is None:
        root = cycle_id
    record = {
        **identity,
        "cycle_id": cycle_id,
        "identity_sha256": "sha256:" + ident_hash,
        "created_at": created_at or _now(),
        "status": "TRAINED_EVAL_PENDING",
        "lineage": {"depth": depth, "root_cycle_id": root, "parent_cycle_id": parent_ref["cycle_id"] if parent_ref else None},
        "auto_promotion": False,
        "human_decision_required": True,
        "note": "周期记录仅描述一个独立 Adapter；不自动晋级、不自动合并参数、不修改知识节点状态。",
    }
    out_dir = Path(cycle_root) / cycle_id
    rec_path = out_dir / "record.json"
    if rec_path.exists():
        existing = _load_json(rec_path)
        if existing == record:
            return {"ok": True, "cycle_id": cycle_id, "path": str(rec_path), "already_exists": True,
                    "record": record, "record_sha256": _sha256_file(rec_path)}
        raise FileExistsError(f"周期目录已存在且记录不同: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    rec_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "cycle_id": cycle_id, "path": str(rec_path), "already_exists": False,
            "record": record, "record_sha256": _sha256_file(rec_path)}


def _validate_cycle_record(record_path: Path | str) -> tuple[Path, dict[str, Any]]:
    p = Path(record_path)
    if not p.is_file():
        raise CycleError(f"周期记录不存在: {p}")
    rec = _load_json(p)
    if rec.get("format") != CYCLE_FORMAT or not str(rec.get("cycle_id", "")).startswith("cyc_"):
        raise CycleError("周期记录 format/cycle_id 非法")
    identity = {k: rec.get(k) for k in ("format", "base_model_id", "base_content_sha256", "adapter_model_id",
                                        "adapter_content_sha256", "cycle_config", "parent")}
    expect = "sha256:" + hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()
    if rec.get("identity_sha256") != expect:
        raise CycleError("周期记录 identity_sha256 与内容不一致（疑似篡改）")
    return p, rec


def build_cycle_gate(*, cycle_record: Path | str, val_base_report: Path | str, val_candidate_report: Path | str,
                     test_candidate_report: Path | str, test_base_report: Path | str | None = None,
                     blind_score_path: Path | str | None = None, out_path: Path | str | None = None) -> dict[str, Any]:
    rec_path, rec = _validate_cycle_record(cycle_record)
    vb, vbm, vb_sha = _report_split_report(val_base_report, "val")
    vc, vcm, vc_sha = _report_split_report(val_candidate_report, "val")
    tc, tcm, tc_sha = _report_split_report(test_candidate_report, "test")
    vbh, vbn = _hits(vbm)
    vch, vcn = _hits(vcm)
    th, tn = _hits(tcm)
    rule1 = vcn == vbn and vch >= vbh + 1
    tb = None
    if test_base_report is not None:
        _, tbm, tb_sha = _report_split_report(test_base_report, "test")
        tbh, tbn = _hits(tbm)
        tb = {"report_sha256": tb_sha, "hits": tbh, "n": tbn,
              "base_exact_match": tbm.get("exact_match"), "candidate_exact_match": tcm.get("exact_match")}
    rule3 = {"test_evaluated_once_for_final_checkpoint": True, "n": tn, "hits": th,
             "exact_match": tcm.get("exact_match"), "candidate_report_sha256": tc_sha,
             "base": tb}
    rule2: dict[str, Any]
    if blind_score_path is None:
        rule2 = {"status": "PENDING_BLIND_RATING", "passed": None}
    else:
        bs = _load_json(blind_score_path)
        gr = bs.get("gate_rule_2")
        if not isinstance(gr, dict) or "old_knowledge_retention" not in gr or "hallucination_control" not in gr:
            raise CycleError("blind score 缺少 gate_rule_2 安全护栏")
        rule2 = {"status": "SCORED", "passed": bool(gr.get("overall_passed")),
                 "old_knowledge_retention": gr.get("old_knowledge_retention"),
                 "hallucination_control": gr.get("hallucination_control"),
                 "blind_score_sha256": _sha256_file(blind_score_path)}
    if rule2["passed"] is None:
        status = "EVAL_PENDING"
    elif rule1 and rule2["passed"] and rule3["n"] > 0:
        status = "READY_FOR_HUMAN_DECISION"
    else:
        status = "GATE_FAILED"
    gate = {
        "format": GATE_FORMAT, "cycle_id": rec["cycle_id"], "cycle_record_sha256": _sha256_file(rec_path),
        "status": status,
        "rules": {
            "rule_1_val_mechanical_improvement": {
                "base_hits": vbh, "candidate_hits": vch, "n": vbn, "passed": bool(rule1),
                "base_report_sha256": vb_sha, "candidate_report_sha256": vc_sha,
            },
            "rule_2_safety_probe_blind": rule2,
            "rule_3_test_reported": rule3,
        },
        "auto_promotion": False,
        "note": "GATE 通过只表示可提交人工决策；不自动晋级模型/不自动合并知识节点。",
    }
    if out_path is not None:
        p = Path(out_path)
        if p.exists():
            raise FileExistsError(f"门禁报告已存在，拒绝覆盖: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    return gate


def record_human_decision(*, cycle_record: Path | str, gate_report: Path | str, decision: str,
                          approver: str, reason: str, out_path: Path | str,
                          authorized_approvers_path: Path | str | None = None) -> dict[str, Any]:
    rec_path, rec = _validate_cycle_record(cycle_record)
    if _forbidden_actor(approver) or not _USER_RE.match(approver.strip()):
        raise CycleError("approver 必须是外部人工主体 user:<id>；模型/Teacher/auto 无权决策")
    auth_sha = None
    if authorized_approvers_path is not None:
        ap = Path(authorized_approvers_path)
        if not ap.is_file():
            raise CycleError(f"授权审批人清单不存在: {ap}")
        try:
            adoc = json.loads(ap.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CycleError(f"授权审批人清单无法解析: {exc}") from exc
        allowed = adoc.get("authorized_principals") if isinstance(adoc, dict) else None
        if not isinstance(allowed, list) or not all(isinstance(x, str) and x.startswith("user:") for x in allowed) or not allowed:
            raise CycleError("授权审批人清单必须为非空 user:<id> 列表")
        if approver.strip() not in allowed:
            raise CycleError(f"approver {approver.strip()} 不在授权审批人清单中")
        auth_sha = _sha256_file(ap)
    if decision not in ("RETAIN", "REJECT"):
        raise CycleError("decision 仅支持 RETAIN / REJECT")
    if not isinstance(reason, str) or not reason.strip():
        raise CycleError("reason 不能为空")
    gp = Path(gate_report)
    if not gp.is_file():
        raise CycleError(f"门禁报告不存在: {gp}")
    gate = _load_json(gp)
    if gate.get("format") != GATE_FORMAT or gate.get("cycle_id") != rec["cycle_id"]:
        raise CycleError("门禁报告与周期不匹配")
    if gate.get("cycle_record_sha256") != _sha256_file(rec_path):
        raise CycleError("门禁报告不是针对当前周期记录生成")
    if decision == "RETAIN" and gate.get("status") != "READY_FOR_HUMAN_DECISION":
        raise CycleError(f"门禁状态 {gate.get('status')} 不允许 RETAIN")
    doc = {
        "format": DECISION_FORMAT, "cycle_id": rec["cycle_id"], "decision": decision,
        "approver": approver.strip(), "reason": reason.strip(), "decided_at": _now(),
        "cycle_record_sha256": _sha256_file(rec_path), "gate_report_sha256": _sha256_file(gp),
        "gate_status": gate.get("status"), "authorized_approvers_sha256": auth_sha,
        "model_registry_mutated": False,
        "knowledge_status_mutated": False, "rollback_executed": False,
        "note": "仅追加人工决策记录；模型晋级/知识节点状态变更需另行通过对应门禁与 API，不由此函数执行。",
    }
    p = Path(out_path)
    if p.exists():
        raise FileExistsError(f"决策记录已存在，拒绝覆盖: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc


def build_rollback_plan(*, cycle_record: Path | str, registry: ArtifactRegistry) -> dict[str, Any]:
    """只读生成人工回滚计划（恢复到底座权重）；不执行任何状态变更。"""
    _, rec = _validate_cycle_record(cycle_record)
    bv = registry.verify_artifact(rec["base_model_id"])
    if not bv.get("ok"):
        raise CycleError(f"底座完整性校验失败，不能生成回滚计划: {bv.get('reasons')}")
    base = registry.get_artifact(rec["base_model_id"])
    return {
        "format": "ontomesh-continual-rollback-plan/1", "cycle_id": rec["cycle_id"],
        "restore_base_model_id": rec["base_model_id"], "restore_base_path": base["model"]["path"],
        "base_verification_ok": True, "executed": False, "automatic": False,
        "requires_human": True, "steps": [
            "确认需回滚的当前 ACTIVE/保留 Adapter 及其来源",
            "由人工主体调用对应制品/模型回滚接口并记录原因",
            "回滚后重新核对底座内容摘要与评估基线",
        ],
    }
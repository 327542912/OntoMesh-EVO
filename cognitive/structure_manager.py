"""Knowledge Structure Manager（M1）：提议 → 校验 → 应用。

V0.1 只做四类最简校验（计划 §6C）：
  1. required_fields  字段完整性（类型合法、标题/正文非空且不超长）
  2. source           来源校验（evidence_ids 非空且每条证据都在证据表里）
  3. confidence       置信度阈值（仅准入信号，不代表事实正确）
  4. duplicate        简单重复检测（规范化正文指纹命中存量节点）
复杂符号/因果冲突校验明确推迟到 V0.2。

D3-A2：在 A1 WriteUnit 基础上实现原子审批 API ``apply_proposal_once``：
- 单 WriteUnit + BEGIN IMMEDIATE 完成校验、实体/修订/关系、PROPOSAL_* 事件与提议终态；
- ``knowledge_proposals`` 持久化裁决元数据，非空 idempotency_key 由数据库部分唯一索引兜底；
- 请求指纹覆盖 proposal_id、裁决动作、审批者、kind、实际 payload（及 reason/expected_version）；
- 同一 key 同一请求可重放（零写入），同 key 不同请求拒绝，不同 key 终态拒绝；
- 旧 ``apply_structure`` 委托同一原子引擎，保留旧返回/异常语义，并使用 ``legacy:<proposal_id>`` 键。
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from typing import Any

from core.config import Config
from core.types import (
    Evidence, IssueSeverity, KnowledgeEvent, KnowledgeNode, NodeStatus, NodeType,
    ValidationIssue, ValidationReport,
)
from memory.repository import ProposalStateConflict, Repository, utc_now

_WS_RE = re.compile(r"\s+")

# 裁决 API 动作 -> 持久化的 decision 枚举
_ACTION_ALIASES = {
    "APPROVE": "APPROVE",
    "APPROVED": "APPROVE",
    "REJECT": "REJECT",
    "REJECTED": "REJECT",
}


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip().lower()


def content_fingerprint(title: str, content: str) -> str:
    """标题 + 规范化正文的 sha256 前 32 位，用于重复检测与内容变更判断。"""
    raw = normalize_text(title) + "\n" + normalize_text(content)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def proposal_payload_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def proposal_request_fingerprint(proposal_id: str, action: str, approver: str,
                                 kind: str, payload: dict[str, Any],
                                 reason: str = "", expected_version: int | None = None) -> str:
    """幂等请求指纹：同一 key 但不同提议/动作/审批者/实际参数时不可复用旧授权。"""
    body = {
        "proposal_id": proposal_id,
        "action": action,
        "approver": approver,
        "kind": kind,
        "payload": payload,
        "reason": reason,
        "expected_version": expected_version,
    }
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _normalize_action(decision: str) -> str:
    if not isinstance(decision, str):
        raise ValueError("decision 必须是 'APPROVE' 或 'REJECT'")
    action = _ACTION_ALIASES.get(decision.strip().upper())
    if action is None:
        raise ValueError("decision 必须是 'APPROVE' 或 'REJECT'")
    return action


def _validate_approver(approver: str) -> str:
    if not isinstance(approver, str):
        raise ApproverNotAuthorized("approver 必须是人类审批者 user 或 user:<id>")
    value = approver.strip()
    if value == "user":
        return value
    if value.startswith("user:") and len(value) > len("user:") and not any(ch.isspace() for ch in value):
        return value
    raise ApproverNotAuthorized(
        f"approver 必须是人类审批者 user 或 user:<id>；不接受 {approver!r}"
    )


def _validate_idempotency_key(idempotency_key: str) -> str:
    if not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise ValueError("idempotency_key 必须是非空字符串")
    return idempotency_key.strip()


def _new_event_id() -> str:
    return f"evt_{uuid.uuid4().hex[:12]}"


def _error_code(exc: BaseException) -> str:
    if isinstance(exc, sqlite3.OperationalError):
        msg = str(exc).lower()
        if "locked" in msg or "busy" in msg:
            return "DATABASE_BUSY"
        return "SQLITE_OPERATIONAL_ERROR"
    if isinstance(exc, sqlite3.IntegrityError):
        msg = str(exc).lower()
        if "knowledge_proposals.idempotency_key" in msg or "uq_knowledge_proposals_idempotency_key" in msg:
            return "IDEMPOTENCY_KEY_CONFLICT"
        return "SQLITE_INTEGRITY_ERROR"
    if isinstance(exc, sqlite3.Error):
        return "SQLITE_ERROR"
    return type(exc).__name__.upper()


def _is_idempotency_unique_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return ("knowledge_proposals.idempotency_key" in msg
            or "uq_knowledge_proposals_idempotency_key" in msg)


def validate_structure(subject: dict[str, Any] | KnowledgeNode, repo: Repository,
                       config: Config, conn: sqlite3.Connection | None = None) -> ValidationReport:
    """对节点候选做 V0.1 四类校验。任何 ERROR 都意味着 passed=False（保留 CANDIDATE）。

    conn 非空时，校验读取复用调用方事务连接（同一快照），不另开 cursor。
    """
    d = subject.to_dict() if isinstance(subject, KnowledgeNode) else dict(subject)
    report = ValidationReport(target_type="node", target_id=str(d.get("id") or ""))
    add = lambda code, msg, field="", sev=IssueSeverity.ERROR.value: report.issues.append(
        ValidationIssue(code=code, message=msg, severity=sev, field=field))

    # --- 1. required_fields ---
    report.checks_run.append("required_fields")
    valid_types = {t.value for t in NodeType}
    if d.get("node_type") not in valid_types:
        add("invalid_node_type", f"node_type 必须是 {sorted(valid_types)} 之一", "node_type")
    title = (d.get("title") or "").strip()
    content = (d.get("content") or "").strip()
    if not title:
        add("missing_title", "标题为空", "title")
    elif len(title) > config.max_title_chars:
        add("title_too_long", f"标题超过 {config.max_title_chars} 字", "title")
    if not content:
        add("missing_content", "正文为空", "content")
    elif len(content) > config.max_content_chars:
        add("content_too_long", f"正文超过 {config.max_content_chars} 字", "content")
    conf = d.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool):
        add("invalid_confidence", "confidence 必须是数字", "confidence")

    # --- 2. source ---
    report.checks_run.append("source")
    ev_ids = d.get("evidence_ids") or []
    if not ev_ids:
        add("missing_source", "没有任何证据来源（evidence_ids 为空）", "evidence_ids")
    else:
        missing = repo.missing_evidence_ids(ev_ids, conn=conn)
        if missing:
            add("unknown_evidence", f"引用了不存在的证据: {missing}", "evidence_ids")

    # --- 3. confidence threshold ---
    report.checks_run.append("confidence")
    if isinstance(conf, (int, float)) and not isinstance(conf, bool):
        if not (0.0 <= float(conf) <= 1.0):
            add("confidence_out_of_range", "confidence 必须在 [0,1]", "confidence")
        elif float(conf) < config.confidence_threshold:
            add("confidence_below_threshold",
                f"置信度 {conf:.2f} 低于准入阈值 {config.confidence_threshold:.2f}", "confidence")

    # --- 4. duplicate ---
    report.checks_run.append("duplicate")
    if title and content:
        fp = content_fingerprint(title, content)
        self_id = d.get("id")
        dup = [n for n in repo.find_nodes(content_hash=fp, conn=conn)
               if n.id != self_id and n.status != NodeStatus.DEPRECATED.value]
        if dup:
            add("duplicate_content", f"与存量节点内容重复: {[n.id for n in dup]}", "content")

    return report


class ProposalError(Exception):
    pass


class ProposalAlreadyDecided(ProposalError):
    def __init__(self, proposal_id: str, status: str, decision: str = "",
                 decided_by: str = "", decided_at: str = ""):
        self.proposal_id = proposal_id
        self.status = status
        self.decision = decision
        self.decided_by = decided_by
        self.decided_at = decided_at
        super().__init__(
            f"提议 {proposal_id} 已处于终态（{status}），不可重复审批"
        )


class IdempotencyKeyConflict(ProposalError):
    code = "IDEMPOTENCY_KEY_CONFLICT"

    def __init__(self, proposal_id: str, idempotency_key: str):
        self.proposal_id = proposal_id
        self.idempotency_key = idempotency_key
        super().__init__(
            f"幂等键 {idempotency_key!r} 已被其他提议使用，不能复用于 {proposal_id}"
        )


class IdempotencyRequestMismatch(ProposalError):
    code = "IDEMPOTENCY_KEY_MISMATCH"

    def __init__(self, proposal_id: str, idempotency_key: str):
        self.proposal_id = proposal_id
        self.idempotency_key = idempotency_key
        super().__init__(
            f"幂等键 {idempotency_key!r} 已绑定到提议 {proposal_id} 的另一请求指纹"
        )


class ApproverNotAuthorized(ProposalError):
    code = "APPROVER_NOT_AUTHORIZED"


# 兼容别名
ApproverNotAllowed = ApproverNotAuthorized


class ProposalVersionConflict(ProposalError):
    code = "PROPOSAL_VERSION_CONFLICT"

    def __init__(self, proposal_id: str, node_id: str, expected_version: Any, current_version: int):
        self.proposal_id = proposal_id
        self.node_id = node_id
        self.expected_version = expected_version
        self.current_version = current_version
        super().__init__(
            f"提议 {proposal_id} 的 REVISE_NODE 基线版本冲突：期望 {expected_version}，当前 {current_version}（节点 {node_id}）"
        )


class StructureManager:
    """统一入口：模型/用户只提交 proposal；apply 前必须过 validate，失败不会晋级。"""

    KINDS = {"CREATE_NODE", "REVISE_NODE", "CREATE_RELATION"}

    def __init__(self, repo: Repository, node_manager, relation_manager, config: Config):
        self.repo = repo
        self.nodes = node_manager
        self.relations = relation_manager
        self.config = config

    # ---------- 给模型/调用方看的分析 ----------
    def analyze(self, node_id: str) -> dict[str, Any]:
        node = self.repo.get_node(node_id)
        if node is None:
            raise KeyError(f"节点不存在: {node_id}")
        rep = validate_structure(node, self.repo, self.config)
        rels = self.repo.list_relations(source_id=node_id) + self.repo.list_relations(target_id=node_id)
        return {
            "node": node.to_dict(),
            "validation": rep.to_dict(),
            "relation_count": len(rels),
            "revision_count": len(self.repo.list_revisions(node_id)),
        }

    def find_related(self, node_id: str, depth: int = 1) -> list[str]:
        seen, frontier = {node_id}, [node_id]
        for _ in range(max(0, depth)):
            nxt: list[str] = []
            for nid in frontier:
                for r in self.repo.list_relations(source_id=nid) + self.repo.list_relations(target_id=nid):
                    if r.status != "ACTIVE":
                        continue
                    other = r.target_id if r.source_id == nid else r.source_id
                    if other not in seen:
                        seen.add(other); nxt.append(other)
            frontier = nxt
        return sorted(seen - {node_id})

    # ---------- 提议 ----------
    def propose_structure(self, kind: str, payload: dict[str, Any], proposed_by: str) -> str:
        if kind not in self.KINDS:
            raise ProposalError(f"未知的提议类型: {kind}")
        if not proposed_by or not proposed_by.strip():
            raise ProposalError("proposed_by 必填（标明 user / model:xxx / system）")
        pid = f"prop_{uuid.uuid4().hex[:12]}"
        stored_payload = dict(payload or {})
        with self.repo.db.write_unit() as unit:
            conn = unit.conn
            # 新建 REVISE_NODE 提议时在同一快照内记录节点基线版本，供原子审批做并发冲突检查。
            if (kind == "REVISE_NODE" and stored_payload.get("node_id")
                    and "base_version" not in stored_payload
                    and "expected_version" not in stored_payload):
                node = self.repo.get_node(stored_payload.get("node_id", ""), conn=conn)
                if node is not None:
                    stored_payload["base_version"] = node.version
            created_at = utc_now()
            self.repo.insert_proposal(pid, kind, stored_payload, proposed_by, "PENDING", conn=conn)
            event_payload = {
                "proposal_id": pid, "kind": kind, "proposed_by": proposed_by,
                "payload_hash": proposal_payload_hash(stored_payload), "created_at": created_at,
            }
            self.repo.add_event(KnowledgeEvent(
                id=_new_event_id(), event_type="PROPOSAL_CREATED", actor=proposed_by,
                target_type="proposal", target_id=pid, payload=event_payload, created_at=created_at,
            ), conn=conn)
        return pid

    def validate_proposal(self, proposal_id: str) -> ValidationReport:
        with self.repo.db.cursor() as conn:
            return self._validate_proposal_with_conn(conn, proposal_id)

    def _validate_proposal_with_conn(self, conn: sqlite3.Connection,
                                     proposal_id: str) -> ValidationReport:
        p = self.repo.get_proposal(proposal_id, conn=conn)
        if p is None:
            raise KeyError(f"提议不存在: {proposal_id}")
        kind, payload = p["kind"], p["payload"]
        if kind == "CREATE_NODE":
            rep = validate_structure(payload, self.repo, self.config, conn=conn)
        elif kind == "REVISE_NODE":
            node = self.repo.get_node(payload.get("node_id", ""), conn=conn)
            if node is None:
                rep = ValidationReport(target_type="proposal", target_id=proposal_id)
                rep.issues.append(ValidationIssue("unknown_node", f"节点不存在: {payload.get('node_id')}"))
                return rep
            merged = node.to_dict()
            merged.update(payload.get("changes", {}))
            rep = validate_structure(merged, self.repo, self.config, conn=conn)
            rep.target_id = node.id
        else:  # CREATE_RELATION
            rep = self.relations.validate_relation_payload(payload, conn=conn)
        return rep

    # ---------- 内部事件/版本/结果辅助 ----------
    def _proposal_event(self, conn: sqlite3.Connection, event_type: str, actor: str,
                        proposal_id: str, payload: dict[str, Any], created_at: str) -> None:
        self.repo.add_event(KnowledgeEvent(
            id=_new_event_id(), event_type=event_type, actor=actor,
            target_type="proposal", target_id=proposal_id, payload=payload, created_at=created_at,
        ), conn=conn)

    def _check_revise_version(self, conn: sqlite3.Connection, proposal_id: str,
                              payload: dict[str, Any], expected_version: int | None) -> None:
        node_id = payload.get("node_id", "")
        if not node_id:
            return
        node = self.repo.get_node(node_id, conn=conn)
        if node is None:
            return
        base = expected_version
        if base is None:
            base = payload.get("base_version", payload.get("expected_version"))
        if base is None:
            # 历史旧提议没有基线版本：不补造，按既有语义继续校验/执行。
            return
        try:
            base_int = int(base)
        except (TypeError, ValueError):
            raise ProposalVersionConflict(proposal_id, node_id, base, node.version)
        if int(node.version) != base_int:
            raise ProposalVersionConflict(proposal_id, node_id, base_int, node.version)

    def _execute_decision_in_tx(
        self, conn: sqlite3.Connection, p: dict[str, Any], *,
        action: str, approver: str, idempotency_key: str, request_fingerprint: str,
        reason: str, expected_version: int | None, legacy: bool,
        attempt_id: str, execution_id: str, decided_at: str,
        stage: list[str] | None = None,
    ) -> dict[str, Any]:
        proposal_id, kind, payload, by = p["id"], p["kind"], p["payload"], p["proposed_by"]

        def mark(stage_name: str) -> None:
            if stage is not None:
                stage[0] = stage_name

        mark("validation")
        rep = self._validate_proposal_with_conn(conn, proposal_id)
        if kind == "REVISE_NODE":
            mark("version_check")
            self._check_revise_version(conn, proposal_id, payload, expected_version)

        outcome_status = "APPLIED"
        decision_value = "APPROVED"
        event_type = "PROPOSAL_APPLIED"
        entity_effect = "COMMITTED"

        mark("decision")
        if action == "REJECT":
            outcome_status, decision_value = "REJECTED", "REJECTED"
            event_type, entity_effect = "PROPOSAL_REJECTED", "NONE"
            result: dict[str, Any] = {
                "proposal_id": proposal_id, "status": outcome_status, "decision": decision_value,
                "kind": kind, "reason": reason or "manual_reject", "validation": rep.to_dict(),
                "validation_passed": rep.passed,
            }
            if payload.get("node_id"):
                result["node_id"] = payload["node_id"]
        elif kind == "CREATE_NODE":
            mark("entity_write")
            node = self.nodes.create_node_in_tx(
                conn, node_type=payload.get("node_type", ""), title=payload.get("title", ""),
                content=payload.get("content", ""), confidence=payload.get("confidence", 0.0),
                evidence_ids=list(payload.get("evidence_ids", [])), tags=list(payload.get("tags", [])),
                actor=by, meta={**payload.get("meta", {}), "proposal_id": proposal_id},
                validation_report=rep,
            )
            result = {
                "proposal_id": proposal_id, "status": outcome_status, "decision": decision_value,
                "kind": kind, "node_id": node.id, "node_status": node.status,
                "version": node.version, "validation_passed": rep.passed,
                "validation": rep.to_dict(),
            }
        elif kind == "REVISE_NODE":
            if not rep.passed:
                mark("validation_record")
                self.repo.save_validation("proposal", proposal_id, False, rep.to_dict(), conn=conn)
                outcome_status, decision_value = "REJECTED", "REJECTED"
                event_type, entity_effect = "PROPOSAL_REJECTED", "NONE"
                result = {
                    "proposal_id": proposal_id, "status": outcome_status, "decision": decision_value,
                    "kind": kind, "node_id": payload.get("node_id", ""),
                    "reason": "validation_failed", "validation_passed": False,
                    "validation": rep.to_dict(),
                }
            else:
                mark("entity_write")
                node = self.nodes.revise_in_tx(
                    conn, payload["node_id"], payload.get("changes", {}),
                    reason=payload.get("reason", ""),
                    evidence_ids=list(payload.get("evidence_ids", [])),
                    actor=by, validation_report=rep,
                )
                result = {
                    "proposal_id": proposal_id, "status": outcome_status, "decision": decision_value,
                    "kind": kind, "node_id": node.id, "node_status": node.status,
                    "version": node.version, "validation_passed": rep.passed,
                    "validation": rep.to_dict(),
                }
        else:  # CREATE_RELATION
            mark("entity_write")
            rel = self.relations.create_relation_from_payload_in_tx(
                conn, payload, proposed_by=by, validation_report=rep,
            )
            result = {
                "proposal_id": proposal_id, "status": outcome_status, "decision": decision_value,
                "kind": kind, "relation_id": rel.id, "relation_status": rel.status,
                "validation_passed": rep.passed, "validation": rep.to_dict(),
            }

        result.update({
            "execution_id": execution_id, "attempt_id": attempt_id,
            "idempotency_key": idempotency_key, "decided_by": approver,
            "decided_at": decided_at, "request_fingerprint": request_fingerprint,
            "legacy": bool(legacy),
        })

        mark("proposal_event")
        compact_result = {
            k: result[k] for k in
            ("node_id", "node_status", "relation_id", "relation_status", "version", "status", "decision")
            if k in result
        }
        event_type_decision = "APPROVED" if event_type == "PROPOSAL_APPLIED" else "REJECT"
        event_payload: dict[str, Any] = {
            "attempt_id": attempt_id, "execution_id": execution_id,
            "idempotency_key": idempotency_key, "decision": event_type_decision,
            "action": action, "approver": approver, "decided_at": decided_at,
            "kind": kind, "validation_passed": rep.passed, "result": compact_result,
            "entity_effect": entity_effect,
        }
        if event_type == "PROPOSAL_REJECTED":
            event_payload["reason"] = result.get("reason", "")
        if legacy:
            event_payload["legacy"] = True
        self._proposal_event(conn, event_type, approver, proposal_id, event_payload, decided_at)

        mark("proposal_terminal_update")
        stored_result = {k: v for k, v in result.items() if k != "replayed"}
        self.repo.mark_proposal_terminal(
            conn, proposal_id, expected_status="PENDING", status=outcome_status,
            decision=decision_value, decided_by=approver, decided_at=decided_at,
            execution_id=execution_id, idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
            result_json=_canonical_json(stored_result),
        )
        result["replayed"] = False
        return result

    def _replay_or_reject(self, p: dict[str, Any], idempotency_key: str,
                          request_fingerprint: str) -> dict[str, Any]:
        stored_key = p.get("idempotency_key", "") or ""
        if stored_key == idempotency_key:
            if p.get("request_fingerprint", "") != request_fingerprint:
                raise IdempotencyRequestMismatch(p["id"], idempotency_key)
            try:
                result = json.loads(p.get("result_json") or "{}")
            except (TypeError, ValueError) as exc:
                raise ProposalError(f"提议 {p['id']} 的 result_json 损坏，无法重放") from exc
            if not isinstance(result, dict) or not result:
                raise ProposalError(f"提议 {p['id']} 缺少可重放的结果记录")
            replayed = dict(result)
            replayed["replayed"] = True
            return replayed
        raise ProposalAlreadyDecided(
            proposal_id=p["id"], status=p.get("status", ""),
            decision=p.get("decision", ""), decided_by=p.get("decided_by", ""),
            decided_at=p.get("decided_at", ""),
        )

    def _record_apply_failed(self, proposal_id: str, approver: str, idempotency_key: str,
                             attempt_id: str, failure_stage: str,
                             error_code: str, error_summary: str) -> str:
        try:
            created_at = utc_now()
            now = created_at
            payload = {
                "attempt_id": attempt_id, "proposal_id": proposal_id,
                "idempotency_key": idempotency_key, "approver": approver,
                "failure_stage": failure_stage, "error_code": error_code,
                "error_summary": error_summary, "state_unchanged": True,
                "created_at": created_at,
            }
            with self.repo.db.write_unit() as unit:
                self._proposal_event(unit.conn, "PROPOSAL_APPLY_FAILED", approver,
                                     proposal_id, payload, now)
            return "RECORDED"
        except Exception:
            return "NOT_RECORDED"

    def _failure_result(self, proposal_id: str, approver: str, idempotency_key: str,
                        attempt_id: str, execution_id: str, stage: str,
                        exc: BaseException) -> dict[str, Any]:
        error_code = _error_code(exc)
        error_summary = str(exc)[:500]
        failure_audit = self._record_apply_failed(
            proposal_id, approver, idempotency_key, attempt_id, stage, error_code, error_summary)
        return {
            "proposal_id": proposal_id, "status": "FAILED",
            "outcome": "APPLY_FAILED_NO_CHANGE", "state_unchanged": True,
            "failure_stage": stage, "error_code": error_code,
            "error_summary": error_summary, "failure_audit": failure_audit,
            "attempt_id": attempt_id, "execution_id": execution_id,
            "approver": approver, "idempotency_key": idempotency_key,
            "replayed": False,
            "retryable": error_code == "DATABASE_BUSY",
        }

    # ---------- 新原子审批 API ----------
    def apply_proposal_once(self, proposal_id: str, approver: str, idempotency_key: str,
                            decision: str = "APPROVE", reason: str = "",
                            expected_version: int | None = None) -> dict[str, Any]:
        """原子审批/拒绝提议；同一 key 同一请求可重放，失败完整回滚并返回结构化失败。"""
        action = _normalize_action(decision)
        approver = _validate_approver(approver)
        idempotency_key = _validate_idempotency_key(idempotency_key)

        # 纯只读快路径：已终态的重放/拒绝不开启写事务、不写任何表。
        with self.repo.db.cursor() as conn:
            p = self.repo.get_proposal(proposal_id, conn=conn)
            if p is None:
                raise KeyError(f"提议不存在: {proposal_id}")
            by_key = self.repo.get_proposal_by_idempotency_key(idempotency_key, conn=conn)
            if by_key is not None and by_key["id"] != proposal_id:
                raise IdempotencyKeyConflict(proposal_id, idempotency_key)
            fp = proposal_request_fingerprint(
                proposal_id, action, approver, p["kind"], p["payload"],
                reason=reason, expected_version=expected_version,
            )
            if p["status"] != "PENDING":
                return self._replay_or_reject(p, idempotency_key, fp)

        stage = ["begin_transaction"]
        attempt_id = f"att_{uuid.uuid4().hex[:12]}"
        execution_id = f"exec_{uuid.uuid4().hex[:12]}"
        try:
            with self.repo.db.write_unit() as unit:
                conn = unit.conn
                stage[0] = "proposal_read"
                p = self.repo.get_proposal(proposal_id, conn=conn)
                if p is None:
                    raise KeyError(f"提议不存在: {proposal_id}")
                stage[0] = "idempotency_check"
                by_key = self.repo.get_proposal_by_idempotency_key(idempotency_key, conn=conn)
                if by_key is not None and by_key["id"] != proposal_id:
                    raise IdempotencyKeyConflict(proposal_id, idempotency_key)
                fp = proposal_request_fingerprint(
                    proposal_id, action, approver, p["kind"], p["payload"],
                    reason=reason, expected_version=expected_version,
                )
                if p["status"] != "PENDING":
                    return self._replay_or_reject(p, idempotency_key, fp)

                decided_at = utc_now()
                result = self._execute_decision_in_tx(
                    conn, p, action=action, approver=approver,
                    idempotency_key=idempotency_key, request_fingerprint=fp,
                    reason=reason, expected_version=expected_version, legacy=False,
                    attempt_id=attempt_id, execution_id=execution_id,
                    decided_at=decided_at, stage=stage,
                )
                stage[0] = "commit"
                return result
        except (ProposalAlreadyDecided, IdempotencyKeyConflict, IdempotencyRequestMismatch,
                ApproverNotAuthorized, ProposalVersionConflict, KeyError):
            raise
        except sqlite3.IntegrityError as exc:
            if _is_idempotency_unique_error(exc):
                raise IdempotencyKeyConflict(proposal_id, idempotency_key) from exc
            return self._failure_result(proposal_id, approver, idempotency_key,
                                        attempt_id, execution_id, stage[0], exc)
        except Exception as exc:
            return self._failure_result(proposal_id, approver, idempotency_key,
                                        attempt_id, execution_id, stage[0], exc)

    # ---------- 旧兼容入口 ----------
    def _legacy_shape(self, result: dict[str, Any], kind: str) -> dict[str, Any]:
        base = {"proposal_id": result["proposal_id"], "status": result["status"]}
        if kind == "CREATE_NODE":
            return {**base, "node_id": result["node_id"], "node_status": result["node_status"],
                    "validation": result["validation"]}
        if kind == "REVISE_NODE":
            if result["status"] == "REJECTED":
                return {**base, "node_id": result.get("node_id", ""), "validation": result["validation"]}
            return {**base, "node_id": result["node_id"], "node_status": result["node_status"],
                    "validation": result["validation"]}
        return {**base, "relation_id": result["relation_id"], "relation_status": result["relation_status"],
                "validation": result["validation"]}

    def apply_structure(self, proposal_id: str, actor: str = "system") -> dict[str, Any]:
        """旧兼容入口：委托同一原子审批引擎，保留旧返回/异常语义。"""
        with self.repo.db.write_unit() as unit:
            conn = unit.conn
            p = self.repo.get_proposal(proposal_id, conn=conn)
            if p is None:
                raise KeyError(f"提议不存在: {proposal_id}")
            if p["status"] != "PENDING":
                raise ProposalError(f"提议 {proposal_id} 已处理过（{p['status']}），不可重复应用")
            legacy_actor = actor or "system"
            key = f"legacy:{proposal_id}"
            fp = proposal_request_fingerprint(
                proposal_id, "LEGACY_APPLY", legacy_actor, p["kind"], p["payload"],
                reason="legacy", expected_version=None,
            )
            decided_at = utc_now()
            result = self._execute_decision_in_tx(
                conn, p, action="APPROVE", approver=legacy_actor,
                idempotency_key=key, request_fingerprint=fp, reason="legacy",
                expected_version=None, legacy=True, attempt_id=f"att_legacy:{proposal_id}",
                execution_id=f"legacy:{proposal_id}", decided_at=decided_at, stage=None,
            )
            return self._legacy_shape(result, p["kind"])

    # ---------- 结果查询（只读） ----------
    def get_proposal_outcome(self, proposal_id: str) -> dict[str, Any]:
        with self.repo.db.cursor() as conn:
            p = self.repo.get_proposal(proposal_id, conn=conn)
            if p is None:
                raise KeyError(f"提议不存在: {proposal_id}")
            events = [e for e in self.repo.list_events(target_id=proposal_id, conn=conn)
                      if e.event_type.startswith("PROPOSAL_")]
        try:
            result = json.loads(p.get("result_json", "") or "{}")
        except (TypeError, ValueError):
            result = {"corrupt_result_json": p.get("result_json", "")}
        return {
            "proposal_id": p["id"], "status": p["status"],
            "decision": p.get("decision", ""), "decided_by": p.get("decided_by", ""),
            "decided_at": p.get("decided_at", ""), "execution_id": p.get("execution_id", ""),
            "idempotency_key": p.get("idempotency_key", ""),
            "request_fingerprint": p.get("request_fingerprint", ""),
            "result": result,
            "events": [{"id": e.id, "event_type": e.event_type, "actor": e.actor,
                        "payload": e.payload, "created_at": e.created_at} for e in events],
        }
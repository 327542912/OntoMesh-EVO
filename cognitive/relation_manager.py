"""关系管理（M1）：知识关系增删查、基础冲突检测（V0.1：只记录、不自动裁决）。

关系本身也走校验：两端的节点必须存在且未废弃、证据必须存在、置信度过线、同一三元组不得重复。
校验失败的关系以 CANDIDATE 落库，不晋级 ACTIVE。

D3-A1：公开写入口各自开启一个 ``Database.write_unit()``；``*_in_tx(conn, ...)`` 为同事务核心，
校验读取、关系写入、校验记录与事件均复用传入的同一连接。
"""
from __future__ import annotations

import sqlite3
import uuid
from typing import Any

from cognitive.structure_manager import validate_structure  # noqa: F401  (既有模块导出兼容)
from core.config import Config
from core.types import (
    IssueSeverity, KnowledgeEvent, KnowledgeRelation, RelationStatus, RelationType,
    ValidationIssue, ValidationReport,
)
from memory.repository import Repository, utc_now


class RelationManager:
    def __init__(self, repo: Repository, config: Config):
        self.repo = repo
        self.config = config

    def _event(self, conn: sqlite3.Connection, event_type: str, actor: str, rel_id: str,
               payload: dict[str, Any] | None = None) -> None:
        self.repo.add_event(KnowledgeEvent(
            id=f"evt_{uuid.uuid4().hex[:12]}", event_type=event_type, actor=actor,
            target_type="relation", target_id=rel_id, payload=payload or {}, created_at=utc_now(),
        ), conn=conn)

    # ---------------- validation ----------------
    def validate_relation_payload(self, payload: dict[str, Any], exclude_id: str | None = None,
                                  conn: sqlite3.Connection | None = None) -> ValidationReport:
        rep = ValidationReport(target_type="relation")
        add = lambda code, msg, field="": rep.issues.append(
            ValidationIssue(code=code, message=msg, severity=IssueSeverity.ERROR.value, field=field))

        rep.checks_run.append("required_fields")
        if payload.get("relation_type") not in {t.value for t in RelationType}:
            add("invalid_relation_type", f"relation_type 不在白名单: {payload.get('relation_type')}", "relation_type")
        src, tgt = payload.get("source_id"), payload.get("target_id")
        s_node = self.repo.get_node(src, conn=conn) if src else None
        t_node = self.repo.get_node(tgt, conn=conn) if tgt else None
        if s_node is None:
            add("unknown_source", f"source 节点不存在: {src}", "source_id")
        if t_node is None:
            add("unknown_target", f"target 节点不存在: {tgt}", "target_id")
        if src and src == tgt:
            add("self_loop", "关系两端不能是同一个节点", "target_id")
        admitted = {"VALIDATED", "CONSOLIDATION_READY", "CONSOLIDATED"}
        for name, n in (("source", s_node), ("target", t_node)):
            if n is None:
                continue
            if n.status == "DEPRECATED":
                add("deprecated_endpoint", f"{name} 节点已废弃: {n.id}", f"{name}_id")
            elif n.status not in admitted:
                add("endpoint_not_admitted", f"{name} 节点尚未获准入（{n.status}）: {n.id}", f"{name}_id")

        rep.checks_run.append("source")
        ev_ids = payload.get("evidence_ids") or []
        if not ev_ids:
            add("missing_source", "关系没有任何证据来源", "evidence_ids")
        else:
            missing = self.repo.missing_evidence_ids(ev_ids, conn=conn)
            if missing:
                add("unknown_evidence", f"引用了不存在的证据: {missing}", "evidence_ids")

        rep.checks_run.append("confidence")
        conf = payload.get("confidence", 1.0)
        if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0.0 <= float(conf) <= 1.0):
            add("invalid_confidence", "confidence 必须在 [0,1]", "confidence")
        elif float(conf) < self.config.confidence_threshold:
            add("confidence_below_threshold",
                f"置信度 {conf:.2f} 低于准入阈值 {self.config.confidence_threshold:.2f}", "confidence")

        rep.checks_run.append("duplicate")
        if src and tgt and payload.get("relation_type"):
            for r in self.repo.list_relations(source_id=src, target_id=tgt,
                                              relation_type=payload["relation_type"], conn=conn):
                if r.id != exclude_id and r.status in (RelationStatus.ACTIVE.value, RelationStatus.CANDIDATE.value,
                                                             RelationStatus.SUSPENDED.value):
                    add("duplicate_relation", f"重复的关系三元组，已存在: {r.id}", "relation_type")
                    break
        return rep

    # ---------------- create / retire ----------------
    def create_relation_from_payload(self, payload: dict[str, Any], proposed_by: str = "user",
                                     validation_report: ValidationReport | None = None) -> KnowledgeRelation:
        with self.repo.db.write_unit() as unit:
            return self._create_relation_from_payload_in_tx(
                unit.conn, payload, proposed_by=proposed_by, validation_report=validation_report,
            )

    def create_relation_from_payload_in_tx(self, conn: sqlite3.Connection, payload: dict[str, Any],
                                           proposed_by: str = "user",
                                           validation_report: ValidationReport | None = None) -> KnowledgeRelation:
        return self._create_relation_from_payload_in_tx(
            conn, payload, proposed_by=proposed_by, validation_report=validation_report,
        )

    def _create_relation_from_payload_in_tx(self, conn: sqlite3.Connection, payload: dict[str, Any],
                                            proposed_by: str,
                                            validation_report: ValidationReport | None) -> KnowledgeRelation:
        now = utc_now()
        rep = validation_report or self.validate_relation_payload(payload, conn=conn)
        rel = KnowledgeRelation(
            id=f"kr_{uuid.uuid4().hex[:12]}", source_id=payload.get("source_id", ""),
            target_id=payload.get("target_id", ""), relation_type=str(payload.get("relation_type", "")),
            confidence=float(payload.get("confidence", 1.0)), status=RelationStatus.CANDIDATE.value,
            evidence_ids=list(payload.get("evidence_ids", [])), created_at=now, updated_at=now,
        )
        rep.target_id = rel.id
        if rep.passed:
            rel.status = RelationStatus.ACTIVE.value
        self.repo.insert_relation(rel, conn=conn)
        self.repo.save_validation("relation", rel.id, rep.passed, rep.to_dict(), conn=conn)
        self._event(conn, "RELATION_CREATED", proposed_by, rel.id,
                    {"status": rel.status, "validation_passed": rep.passed,
                     "errors": [i.code for i in rep.issues]})
        return rel

    def add_relation(self, source_id: str, target_id: str, relation_type: str,
                     evidence_ids: list[str], confidence: float = 1.0, actor: str = "user") -> KnowledgeRelation:
        if not evidence_ids:
            raise ValueError("关系必须有证据来源（evidence_ids 不能为空）")
        payload = {"source_id": source_id, "target_id": target_id, "relation_type": relation_type,
                   "evidence_ids": evidence_ids, "confidence": confidence}
        return self.create_relation_from_payload(payload, proposed_by=actor)

    def retract_relation(self, relation_id: str, reason: str, actor: str = "user") -> KnowledgeRelation:
        with self.repo.db.write_unit() as unit:
            return self._retract_relation_in_tx(unit.conn, relation_id, reason, actor=actor)

    def retract_relation_in_tx(self, conn: sqlite3.Connection, relation_id: str, reason: str,
                               actor: str = "user") -> KnowledgeRelation:
        return self._retract_relation_in_tx(conn, relation_id, reason, actor=actor)

    def _retract_relation_in_tx(self, conn: sqlite3.Connection, relation_id: str, reason: str,
                                actor: str) -> KnowledgeRelation:
        rel = self.repo.get_relation(relation_id, conn=conn)
        if rel is None:
            raise KeyError(f"关系不存在: {relation_id}")
        if rel.status == RelationStatus.RETIRED.value:
            return rel
        self.repo.update_relation(relation_id, {"status": RelationStatus.RETIRED.value, "updated_at": utc_now()},
                                  conn=conn)
        self._event(conn, "RELATION_RETRACTED", actor, relation_id, {"reason": reason, "from": rel.status})
        return self.repo.get_relation(relation_id, conn=conn)

    # ---------------- read / conflict ----------------
    def neighbors(self, node_id: str, active_only: bool = True) -> list[KnowledgeRelation]:
        status = RelationStatus.ACTIVE.value if active_only else None
        return (self.repo.list_relations(source_id=node_id, status=status)
                + self.repo.list_relations(target_id=node_id, status=status))

    def find_conflicts(self, node_id: str) -> list[KnowledgeRelation]:
        """V0.1 冲突检测：只把显式 CONTRADICTS 关系列出来，不做语义裁决（V0.2）。"""
        return [r for r in self.neighbors(node_id, active_only=False)
                if r.relation_type == RelationType.CONTRADICTS.value and r.status == RelationStatus.ACTIVE.value]
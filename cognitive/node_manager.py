"""节点管理（M1）：创建、校验晋级、修订、状态迁移、废弃、历史追溯。

关键规则：
- create_node：先跑 validate_structure；通过 → VALIDATED，不通过 → 保留 CANDIDATE 并记录报告；
- revise：保存变更前快照到修订表，版本号 +1，状态置 REVISED（需重新校验才能回到 VALIDATED）；
- 所有状态迁移必须符合 core.types.ALLOWED_TRANSITIONS，非法迁移抛 InvalidTransition。

D3-A1：公开写入口各自开启一个 ``Database.write_unit()``；``*_in_tx(conn, ...)`` 为同事务核心，
供外层 WriteUnit 调用，所有读写只使用传入的同一 ``conn``，不得再自开连接/事务。
"""
from __future__ import annotations

import sqlite3
import uuid
from typing import Any

from cognitive.structure_manager import content_fingerprint, validate_structure
from core.config import Config
from core.types import (
    ADMITTED_STATUSES, ALLOWED_TRANSITIONS, KnowledgeEvent, KnowledgeNode, NodeStatus, ValidationReport,
)
from memory.repository import Repository, utc_now

# 允许通过 revise 修改的字段；状态/版本/id 一律不能由修订直接改
REVISABLE_FIELDS = {"node_type", "title", "content", "confidence", "evidence_ids", "tags", "meta"}


class InvalidTransition(Exception):
    pass


class NodeManager:
    def __init__(self, repo: Repository, config: Config):
        self.repo = repo
        self.config = config

    def _event(self, conn: sqlite3.Connection, event_type: str, actor: str, node_id: str,
               payload: dict[str, Any] | None = None) -> None:
        self.repo.add_event(KnowledgeEvent(
            id=f"evt_{uuid.uuid4().hex[:12]}", event_type=event_type, actor=actor,
            target_type="node", target_id=node_id, payload=payload or {}, created_at=utc_now(),
        ), conn=conn)

    def add_evidence(self, source_type: str, source_ref: str, excerpt: str = "",
                     license: str = "", meta: dict[str, Any] | None = None,
                     conn: sqlite3.Connection | None = None):
        from core.types import Evidence
        ev = Evidence(id=f"ev_{uuid.uuid4().hex[:12]}", source_type=str(source_type),
                      source_ref=source_ref, excerpt=excerpt, license=license,
                      created_at=utc_now(), meta=meta or {})
        return self.repo.add_evidence(ev, conn=conn)

    # ---------------- create ----------------
    def create_node(self, node_type: str, title: str, content: str, confidence: float,
                    evidence_ids: list[str], tags: list[str] | None = None, actor: str = "user",
                    meta: dict[str, Any] | None = None,
                    validation_report: ValidationReport | None = None) -> KnowledgeNode:
        with self.repo.db.write_unit() as unit:
            return self._create_node_in_tx(
                unit.conn, node_type=node_type, title=title, content=content,
                confidence=confidence, evidence_ids=evidence_ids, tags=tags, actor=actor,
                meta=meta, validation_report=validation_report,
            )

    def create_node_in_tx(self, conn: sqlite3.Connection, node_type: str, title: str,
                          content: str, confidence: float, evidence_ids: list[str],
                          tags: list[str] | None = None, actor: str = "user",
                          meta: dict[str, Any] | None = None,
                          validation_report: ValidationReport | None = None) -> KnowledgeNode:
        return self._create_node_in_tx(
            conn, node_type=node_type, title=title, content=content, confidence=confidence,
            evidence_ids=evidence_ids, tags=tags, actor=actor, meta=meta,
            validation_report=validation_report,
        )

    def _create_node_in_tx(self, conn: sqlite3.Connection, node_type: str, title: str,
                           content: str, confidence: float, evidence_ids: list[str],
                           tags: list[str] | None, actor: str, meta: dict[str, Any] | None,
                           validation_report: ValidationReport | None) -> KnowledgeNode:
        now = utc_now()
        node = KnowledgeNode(
            id=f"kn_{uuid.uuid4().hex[:12]}", node_type=str(node_type), title=title, content=content,
            confidence=float(confidence) if isinstance(confidence, (int, float)) else 0.0,
            status=NodeStatus.CANDIDATE.value, version=1,
            evidence_ids=list(evidence_ids or []), tags=list(tags or []),
            content_hash=content_fingerprint(title, content), created_at=now, updated_at=now,
            meta=meta or {},
        )
        node.lineage_id = node.id
        report = validation_report or validate_structure(node, self.repo, self.config, conn=conn)
        report.target_id = node.id
        if report.passed:
            node.status = NodeStatus.VALIDATED.value
        self.repo.insert_node(node, conn=conn)
        self.repo.save_validation("node", node.id, report.passed, report.to_dict(), conn=conn)
        self._event(conn, "NODE_CREATED", actor, node.id,
                    {"status": node.status, "validation_passed": report.passed,
                     "errors": [i.code for i in report.issues]})
        return node

    # ---------------- validate / transitions ----------------
    def validate(self, node_id: str, actor: str = "system") -> ValidationReport:
        with self.repo.db.write_unit() as unit:
            return self._validate_in_tx(unit.conn, node_id, actor=actor)

    def validate_in_tx(self, conn: sqlite3.Connection, node_id: str,
                       actor: str = "system") -> ValidationReport:
        return self._validate_in_tx(conn, node_id, actor=actor)

    def _validate_in_tx(self, conn: sqlite3.Connection, node_id: str,
                        actor: str = "system") -> ValidationReport:
        node = self._require(node_id, conn=conn)
        report = validate_structure(node, self.repo, self.config, conn=conn)
        report.target_id = node_id
        self.repo.save_validation("node", node_id, report.passed, report.to_dict(), conn=conn)
        # 校验通过且处于 CANDIDATE / REVISED → 晋级 VALIDATED（关系随之还原）
        if report.passed and node.status in (NodeStatus.CANDIDATE.value, NodeStatus.REVISED.value):
            self._transition_in_tx(conn, node_id, NodeStatus.VALIDATED, actor=actor,
                                   reason="validation_passed", record_revision=False)
        # 校验失败且当前处于已准入状态 → 降级回 CANDIDATE（关系自动挂起）
        elif not report.passed and node.status in ADMITTED_STATUSES:
            self._transition_in_tx(conn, node_id, NodeStatus.CANDIDATE, actor=actor,
                                   reason="validation_failed:" + ",".join(i.code for i in report.issues))
        self._event(conn, "NODE_VALIDATED" if report.passed else "NODE_VALIDATION_FAILED", actor, node_id,
                    {"errors": [i.code for i in report.issues]})
        return report

    def transition(self, node_id: str, new_status: NodeStatus | str, actor: str = "system",
                   reason: str = "", record_revision: bool = True) -> KnowledgeNode:
        with self.repo.db.write_unit() as unit:
            return self._transition_in_tx(unit.conn, node_id, new_status, actor=actor,
                                          reason=reason, record_revision=record_revision)

    def transition_in_tx(self, conn: sqlite3.Connection, node_id: str,
                         new_status: NodeStatus | str, actor: str = "system",
                         reason: str = "", record_revision: bool = True) -> KnowledgeNode:
        return self._transition_in_tx(conn, node_id, new_status, actor=actor,
                                      reason=reason, record_revision=record_revision)

    def _transition_in_tx(self, conn: sqlite3.Connection, node_id: str,
                          new_status: NodeStatus | str, actor: str = "system",
                          reason: str = "", record_revision: bool = True) -> KnowledgeNode:
        node = self._require(node_id, conn=conn)
        new_status = NodeStatus(new_status)
        cur = NodeStatus(node.status)
        if cur == new_status:
            return node
        if new_status not in ALLOWED_TRANSITIONS[cur]:
            raise InvalidTransition(f"非法状态迁移: {cur.value} → {new_status.value}（节点 {node_id}）")
        if new_status == NodeStatus.CONSOLIDATION_READY and cur != NodeStatus.VALIDATED:
            raise InvalidTransition("只有 VALIDATED 节点可进入巩固队列")
        revision = None
        if record_revision:
            revision = {"version": node.version, "change_type": "TRANSITION", "snapshot": node.to_dict(),
                        "reason": reason, "evidence_ids": [], "actor": actor}
        # 原子：修订 + 状态 + 关系挂起/还原 同一事务
        self.repo.apply_node_change(node_id, {"status": new_status.value, "updated_at": utc_now()},
                                    revision=revision, relation_reason=f"node_status={new_status.value}",
                                    conn=conn)
        self._event(conn, "NODE_TRANSITION", actor, node_id,
                    {"from": cur.value, "to": new_status.value, "reason": reason})
        return self._require(node_id, conn=conn)

    # ---------------- revise ----------------
    def revise(self, node_id: str, changes: dict[str, Any], reason: str,
               evidence_ids: list[str] | None = None, actor: str = "user",
               validation_report: ValidationReport | None = None) -> KnowledgeNode:
        with self.repo.db.write_unit() as unit:
            return self._revise_in_tx(
                unit.conn, node_id, changes, reason, evidence_ids=evidence_ids, actor=actor,
                validation_report=validation_report,
            )

    def revise_in_tx(self, conn: sqlite3.Connection, node_id: str, changes: dict[str, Any],
                     reason: str, evidence_ids: list[str] | None = None, actor: str = "user",
                     validation_report: ValidationReport | None = None) -> KnowledgeNode:
        return self._revise_in_tx(conn, node_id, changes, reason, evidence_ids=evidence_ids,
                                  actor=actor, validation_report=validation_report)

    def _revise_in_tx(self, conn: sqlite3.Connection, node_id: str, changes: dict[str, Any],
                      reason: str, evidence_ids: list[str] | None, actor: str,
                      validation_report: ValidationReport | None) -> KnowledgeNode:
        node = self._require(node_id, conn=conn)
        if NodeStatus(node.status) == NodeStatus.DEPRECATED:
            raise InvalidTransition("DEPRECATED 节点不可修订")
        bad = set(changes) - REVISABLE_FIELDS
        if bad:
            raise ValueError(f"不允许修订的字段: {sorted(bad)}")
        if not changes and not evidence_ids:
            raise ValueError("changes 与 evidence_ids 至少提供一个")
        new = node.to_dict()
        new.update(changes)
        if evidence_ids:
            merged = list(dict.fromkeys(list(new.get("evidence_ids", [])) + list(evidence_ids)))
            new["evidence_ids"] = merged
        if "title" in changes or "content" in changes:
            new["content_hash"] = content_fingerprint(new["title"], new["content"])
        # 修订后的候选先跑校验（用于记录；是否晋级由 validate() 决定）
        candidate = KnowledgeNode(**{k: new[k] for k in KnowledgeNode.__dataclass_fields__})
        report = validation_report or validate_structure(candidate, self.repo, self.config, conn=conn)
        report.target_id = node_id

        self.repo.apply_node_change(node_id, {
            "node_type": new["node_type"], "title": new["title"], "content": new["content"],
            "confidence": float(new["confidence"]), "evidence_ids": new["evidence_ids"],
            "tags": new["tags"], "meta": new["meta"], "content_hash": new["content_hash"],
            "version": node.version + 1, "status": NodeStatus.REVISED.value, "updated_at": utc_now(),
        }, revision={"version": node.version, "change_type": "REVISE", "snapshot": node.to_dict(),
                     "reason": reason, "evidence_ids": list(evidence_ids or []), "actor": actor},
           relation_reason="node_status=REVISED", conn=conn)
        self.repo.save_validation("node", node_id, report.passed, report.to_dict(), conn=conn)
        self._event(conn, "NODE_REVISED", actor, node_id,
                    {"from_version": node.version, "to_version": node.version + 1,
                     "reason": reason, "validation_passed": report.passed})
        return self._require(node_id, conn=conn)

    def deprecate(self, node_id: str, reason: str, actor: str = "user") -> KnowledgeNode:
        with self.repo.db.write_unit() as unit:
            return self._deprecate_in_tx(unit.conn, node_id, reason, actor=actor)

    def deprecate_in_tx(self, conn: sqlite3.Connection, node_id: str, reason: str,
                        actor: str = "user") -> KnowledgeNode:
        return self._deprecate_in_tx(conn, node_id, reason, actor=actor)

    def _deprecate_in_tx(self, conn: sqlite3.Connection, node_id: str, reason: str,
                         actor: str) -> KnowledgeNode:
        node = self._require(node_id, conn=conn)
        self.repo.apply_node_change(node_id, {"status": NodeStatus.DEPRECATED.value, "updated_at": utc_now()},
                                    revision={"version": node.version, "change_type": "TRANSITION",
                                              "snapshot": node.to_dict(), "reason": reason,
                                              "evidence_ids": [], "actor": actor},
                                    relation_reason="node_status=DEPRECATED", conn=conn)
        self._event(conn, "NODE_DEPRECATED", actor, node_id, {"reason": reason})
        return self._require(node_id, conn=conn)

    def deprecate_for_execution_in_tx(
        self, conn: sqlite3.Connection, node_id: str, reason: str, *,
        actor: str, execution_id: str, approved_by: str,
    ) -> dict[str, Any]:
        """D3-E2 HIGH_LOCAL 工具事务内废弃：领域幂等 + execution_id 绑定事件。

        必须在调用方 WriteUnit 的同一 conn 内执行；不自行开事务。
        节点已 DEPRECATED 时不改节点、不新增修订、不再写 NODE_DEPRECATED，但写一条
        持久化 TOOL_EXECUTION_NOOP 执行证据（绑定 execution_id/executor/approved_by/
        domain_result），用于精确重放校验并避免“CONSUMED 无领域证据”被当作成功。
        """
        node = self._require(node_id, conn=conn)
        events = self.repo.list_events(target_id=node_id, conn=conn)
        if NodeStatus(node.status) == NodeStatus.DEPRECATED:
            domain_result = {
                "node_id": node.id, "node_status": node.status,
                "node_version": node.version, "previous_status": node.status,
            }
            event_id = f"evt_{uuid.uuid4().hex[:12]}"
            self.repo.add_event(
                KnowledgeEvent(
                    id=event_id, event_type="TOOL_EXECUTION_NOOP", actor=actor,
                    target_type="node", target_id=node_id,
                    payload={
                        "reason": reason,
                        "execution_id": execution_id,
                        "tool": "deprecate_node",
                        "risk": "HIGH_LOCAL",
                        "side_effect_scope": "INTERNAL_DB",
                        "executor": actor,
                        "approved_by": approved_by,
                        "domain_result": domain_result,
                    },
                    created_at=utc_now(),
                ),
                conn=conn,
            )
            return {
                "domain_changed": False,
                "already_applied": True,
                "event_id": event_id,
                "event_type": "TOOL_EXECUTION_NOOP",
                "domain_result": domain_result,
            }
        previous_status = node.status
        self.repo.apply_node_change(
            node_id, {"status": NodeStatus.DEPRECATED.value, "updated_at": utc_now()},
            revision={"version": node.version, "change_type": "TRANSITION",
                      "snapshot": node.to_dict(), "reason": reason,
                      "evidence_ids": [], "actor": actor},
            relation_reason="node_status=DEPRECATED", conn=conn,
        )
        updated = self._require(node_id, conn=conn)
        domain_result = {
            "node_id": updated.id, "node_status": updated.status,
            "node_version": updated.version, "previous_status": previous_status,
        }
        event_id = f"evt_{uuid.uuid4().hex[:12]}"
        self.repo.add_event(
            KnowledgeEvent(
                id=event_id, event_type="NODE_DEPRECATED", actor=actor,
                target_type="node", target_id=node_id,
                payload={
                    "reason": reason,
                    "execution_id": execution_id,
                    "tool": "deprecate_node",
                    "risk": "HIGH_LOCAL",
                    "side_effect_scope": "INTERNAL_DB",
                    "executor": actor,
                    "approved_by": approved_by,
                    "domain_result": domain_result,
                },
                created_at=utc_now(),
            ),
            conn=conn,
        )
        return {
            "domain_changed": True,
            "already_applied": False,
            "event_id": event_id,
            "event_type": "NODE_DEPRECATED",
            "domain_result": domain_result,
        }

    # ---------------- read ----------------
    def history(self, node_id: str) -> list[dict[str, Any]]:
        self._require(node_id)
        return self.repo.list_revisions(node_id)

    def list_by_status(self, status: NodeStatus | str) -> list[KnowledgeNode]:
        return self.repo.find_nodes(status=NodeStatus(status).value)

    def _require(self, node_id: str, conn: sqlite3.Connection | None = None) -> KnowledgeNode:
        node = self.repo.get_node(node_id, conn=conn)
        if node is None:
            raise KeyError(f"节点不存在: {node_id}")
        return node
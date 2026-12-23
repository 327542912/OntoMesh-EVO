"""SQLite 实现的知识仓储（M1）：节点/关系/证据/事件/修订/校验/样本的读写。

上层（node_manager / relation_manager / structure_manager）不直接写 SQL。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable

from core.types import (
    Evidence, KnowledgeEvent, KnowledgeNode, KnowledgeRelation, TrainingSample,
)
from memory.database import Database


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


class ProposalStateConflict(RuntimeError):
    """条件更新提议状态时 rowcount != 1（已被其他事务处理或不存在）。"""


class Repository:
    def __init__(self, db: Database):
        self.db = db

    @contextmanager
    def _writing(self, conn: sqlite3.Connection | None = None):
        """无外层连接时自开单个 WriteUnit；传入 conn 时只复用、不提交/回滚。"""
        if conn is not None:
            if not hasattr(conn, "execute"):
                raise TypeError("conn 必须是可执行 SQL 的数据库连接")
            yield conn
        else:
            with self.db.write_unit() as unit:
                yield unit.conn

    @contextmanager
    def _reading(self, conn: sqlite3.Connection | None = None):
        if conn is not None:
            if not hasattr(conn, "execute"):
                raise TypeError("conn 必须是可执行 SQL 的数据库连接")
            yield conn
        else:
            with self.db.cursor() as c:
                yield c

    # ---------------- evidence ----------------
    def add_evidence(self, ev: Evidence, conn: sqlite3.Connection | None = None) -> Evidence:
        with self._writing(conn) as c:
            c.execute(
                """INSERT INTO evidence (id, source_type, source_ref, excerpt, license,
                   content_hash, meta, created_at) VALUES (?,?,?,?,?,?,?,?)""",
                (ev.id, ev.source_type, ev.source_ref, ev.excerpt, ev.license,
                 ev.content_hash, _dumps(ev.meta), ev.created_at or utc_now()),
            )
        return ev

    def get_evidence(self, evidence_id: str, conn: sqlite3.Connection | None = None) -> Evidence | None:
        with self._reading(conn) as c:
            row = c.execute("SELECT * FROM evidence WHERE id=?", (evidence_id,)).fetchone()
        if row is None:
            return None
        return Evidence(
            id=row["id"], source_type=row["source_type"], source_ref=row["source_ref"],
            excerpt=row["excerpt"], license=row["license"], content_hash=row["content_hash"],
            meta=json.loads(row["meta"]), created_at=row["created_at"],
        )

    def find_evidence(self, source_type: str, source_ref: str, excerpt: str = "",
                      conn: sqlite3.Connection | None = None) -> Evidence | None:
        with self._reading(conn) as c:
            row = c.execute(
                "SELECT * FROM evidence WHERE source_type=? AND source_ref=? AND excerpt=? ORDER BY created_at, id LIMIT 1",
                (source_type, source_ref, excerpt)).fetchone()
        if row is None:
            return None
        return Evidence(id=row["id"], source_type=row["source_type"], source_ref=row["source_ref"],
                        excerpt=row["excerpt"], license=row["license"], content_hash=row["content_hash"],
                        meta=json.loads(row["meta"]), created_at=row["created_at"])

    def missing_evidence_ids(self, evidence_ids: Iterable[str],
                             conn: sqlite3.Connection | None = None) -> list[str]:
        with self._reading(conn) as c:
            return [eid for eid in evidence_ids
                    if c.execute("SELECT 1 FROM evidence WHERE id=?", (eid,)).fetchone() is None]

    # ---------------- nodes ----------------
    def insert_node(self, node: KnowledgeNode, conn: sqlite3.Connection | None = None) -> KnowledgeNode:
        with self._writing(conn) as c:
            c.execute(
                """INSERT INTO knowledge_nodes (id, node_type, title, content, confidence, status,
                   version, lineage_id, evidence_ids, tags, content_hash, meta, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (node.id, node.node_type, node.title, node.content, float(node.confidence),
                 node.status, node.version, node.lineage_id or node.id,
                 _dumps(node.evidence_ids), _dumps(node.tags), node.content_hash,
                 _dumps(node.meta), node.created_at, node.updated_at),
            )
        return node

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> KnowledgeNode:
        return KnowledgeNode(
            id=row["id"], node_type=row["node_type"], title=row["title"], content=row["content"],
            confidence=row["confidence"], status=row["status"], version=row["version"],
            lineage_id=row["lineage_id"], evidence_ids=json.loads(row["evidence_ids"]),
            tags=json.loads(row["tags"]), content_hash=row["content_hash"],
            created_at=row["created_at"], updated_at=row["updated_at"], meta=json.loads(row["meta"]),
        )

    def get_node(self, node_id: str, conn: sqlite3.Connection | None = None) -> KnowledgeNode | None:
        with self._reading(conn) as c:
            row = c.execute("SELECT * FROM knowledge_nodes WHERE id=?", (node_id,)).fetchone()
        return self._row_to_node(row) if row else None

    def find_nodes(self, node_type: str | None = None, status: str | None = None,
                   title: str | None = None, content_hash: str | None = None,
                   conn: sqlite3.Connection | None = None) -> list[KnowledgeNode]:
        sql, params = "SELECT * FROM knowledge_nodes WHERE 1=1", []
        if node_type:
            sql += " AND node_type=?"; params.append(node_type)
        if status:
            sql += " AND status=?"; params.append(status)
        if title is not None:
            sql += " AND title=?"; params.append(title)
        if content_hash:
            sql += " AND content_hash=?"; params.append(content_hash)
        sql += " ORDER BY created_at, id"
        with self._reading(conn) as c:
            rows = c.execute(sql, params).fetchall()
        return [self._row_to_node(r) for r in rows]

    def update_node(self, node_id: str, fields: dict[str, Any],
                    conn: sqlite3.Connection | None = None) -> None:
        allowed = {"node_type", "title", "content", "confidence", "status", "version",
                   "evidence_ids", "tags", "content_hash", "meta", "updated_at"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"不允许更新的字段: {sorted(bad)}")
        if not fields:
            return
        cols, params = [], []
        for k, v in fields.items():
            if k in {"evidence_ids", "tags", "meta"}:
                v = _dumps(v)
            cols.append(f"{k}=?"); params.append(v)
        params.append(node_id)
        with self._writing(conn) as c:
            c.execute(f"UPDATE knowledge_nodes SET {', '.join(cols)} WHERE id=?", params)

    # ---------------- 原子：节点变更 + 修订 + 关系生命周期联动 ----------------
    def apply_node_change(self, node_id: str, fields: dict[str, Any],
                          revision: dict[str, Any] | None = None,
                          relation_reason: str = "",
                          conn: sqlite3.Connection | None = None) -> None:
        """单个事务内完成：写修订快照 → 更新节点 → 按新状态挂起/还原相关关系。

        - 节点新状态不在 ADMITTED_STATUSES：所有 ACTIVE/CANDIDATE 关系 → SUSPENDED
          （meta 记 suspended_reason / prev_status / suspended_at）；
        - 节点新状态回到 ADMITTED：仅还原因 endpoint_not_admitted 挂起、且对方端点也已准入、
          原状态为 ACTIVE 的关系；原为 CANDIDATE 的还原为 CANDIDATE。
        任一步失败整体回滚（修订不会残留）。传入 conn 时完全在该连接事务内执行。
        """
        admitted = {"VALIDATED", "CONSOLIDATION_READY", "CONSOLIDATED"}
        now = utc_now()
        allowed = {"node_type", "title", "content", "confidence", "status", "version",
                   "evidence_ids", "tags", "content_hash", "meta", "updated_at"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"不允许更新的字段: {sorted(bad)}")
        with self._writing(conn) as c:
            if revision is not None:
                c.execute(
                    """INSERT INTO knowledge_node_revisions (node_id, version, change_type, snapshot,
                       reason, evidence_ids, actor, created_at) VALUES (?,?,?,?,?,?,?,?) """,
                    (node_id, revision["version"], revision["change_type"], _dumps(revision["snapshot"]),
                     revision.get("reason", ""), _dumps(revision.get("evidence_ids", [])),
                     revision.get("actor", ""), now),
                )
            if fields:
                cols, params = [], []
                for k, v in fields.items():
                    if k in {"evidence_ids", "tags", "meta"}:
                        v = _dumps(v)
                    cols.append(f"{k}=?"); params.append(v)
                params.append(node_id)
                c.execute(f"UPDATE knowledge_nodes SET {', '.join(cols)} WHERE id=?", params)
            new_status = fields.get("status")
            if new_status is not None and new_status not in admitted:
                rows = c.execute(
                    "SELECT * FROM knowledge_relations WHERE (source_id=? OR target_id=?) AND status IN ('ACTIVE','CANDIDATE')",
                    (node_id, node_id)).fetchall()
                for r in rows:
                    meta = json.loads(r["meta"] or "{}")
                    meta.update({"prev_status": r["status"], "suspended_reason": "endpoint_not_admitted",
                                 "suspended_at": now, "suspended_by_node": node_id,
                                 "suspended_trigger": relation_reason or f"node_status={new_status}"})
                    c.execute("UPDATE knowledge_relations SET status='SUSPENDED', meta=?, updated_at=? WHERE id=?",
                              (_dumps(meta), now, r["id"]))
            elif new_status is not None and new_status in admitted:
                rows = c.execute(
                    "SELECT * FROM knowledge_relations WHERE (source_id=? OR target_id=?) AND status='SUSPENDED'",
                    (node_id, node_id)).fetchall()
                for r in rows:
                    meta = json.loads(r["meta"] or "{}")
                    if meta.get("suspended_reason") != "endpoint_not_admitted":
                        continue
                    other_id = r["target_id"] if r["source_id"] == node_id else r["source_id"]
                    other = c.execute("SELECT status FROM knowledge_nodes WHERE id=?", (other_id,)).fetchone()
                    if other is None or other["status"] not in admitted:
                        continue
                    prev = meta.get("prev_status", "CANDIDATE")
                    restore_to = "ACTIVE" if prev == "ACTIVE" else "CANDIDATE"
                    meta.update({"restored_at": now, "restored_from_prev_status": prev})
                    meta.pop("suspended_reason", None)
                    c.execute("UPDATE knowledge_relations SET status=?, meta=?, updated_at=? WHERE id=?",
                              (restore_to, _dumps(meta), now, r["id"]))

    # ---------------- revisions ----------------
    def add_revision(self, node_id: str, version: int, change_type: str,
                     snapshot: dict[str, Any], reason: str, evidence_ids: list[str], actor: str,
                     conn: sqlite3.Connection | None = None) -> None:
        with self._writing(conn) as c:
            c.execute(
                """INSERT INTO knowledge_node_revisions (node_id, version, change_type, snapshot,
                   reason, evidence_ids, actor, created_at) VALUES (?,?,?,?,?,?,?,?)""",
                (node_id, version, change_type, _dumps(snapshot), reason,
                 _dumps(evidence_ids), actor, utc_now()),
            )

    def list_revisions(self, node_id: str,
                       conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
        with self._reading(conn) as c:
            rows = c.execute(
                "SELECT * FROM knowledge_node_revisions WHERE node_id=? ORDER BY id", (node_id,)
            ).fetchall()
        return [{
            "id": r["id"], "node_id": r["node_id"], "version": r["version"],
            "change_type": r["change_type"], "snapshot": json.loads(r["snapshot"]),
            "reason": r["reason"], "evidence_ids": json.loads(r["evidence_ids"]),
            "actor": r["actor"], "created_at": r["created_at"],
        } for r in rows]

    # ---------------- relations ----------------
    def insert_relation(self, rel: KnowledgeRelation,
                        conn: sqlite3.Connection | None = None) -> KnowledgeRelation:
        with self._writing(conn) as c:
            c.execute(
                """INSERT INTO knowledge_relations (id, source_id, target_id, relation_type,
                   confidence, status, evidence_ids, meta, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (rel.id, rel.source_id, rel.target_id, rel.relation_type, float(rel.confidence),
                 rel.status, _dumps(rel.evidence_ids), _dumps(rel.meta), rel.created_at, rel.updated_at),
            )
        return rel

    @staticmethod
    def _row_to_relation(row: sqlite3.Row) -> KnowledgeRelation:
        return KnowledgeRelation(
            id=row["id"], source_id=row["source_id"], target_id=row["target_id"],
            relation_type=row["relation_type"], confidence=row["confidence"], status=row["status"],
            evidence_ids=json.loads(row["evidence_ids"]), meta=json.loads(row["meta"] or "{}"),
            created_at=row["created_at"], updated_at=row["updated_at"],
        )

    def get_relation(self, relation_id: str,
                     conn: sqlite3.Connection | None = None) -> KnowledgeRelation | None:
        with self._reading(conn) as c:
            row = c.execute("SELECT * FROM knowledge_relations WHERE id=?", (relation_id,)).fetchone()
        return self._row_to_relation(row) if row else None

    def list_relations(self, source_id: str | None = None, target_id: str | None = None,
                       relation_type: str | None = None, status: str | None = None,
                       conn: sqlite3.Connection | None = None) -> list[KnowledgeRelation]:
        sql, params = "SELECT * FROM knowledge_relations WHERE 1=1", []
        for col, val in (("source_id", source_id), ("target_id", target_id),
                         ("relation_type", relation_type), ("status", status)):
            if val:
                sql += f" AND {col}=?"; params.append(val)
        sql += " ORDER BY created_at, id"
        with self._reading(conn) as c:
            rows = c.execute(sql, params).fetchall()
        return [self._row_to_relation(r) for r in rows]

    def update_relation(self, relation_id: str, fields: dict[str, Any],
                        conn: sqlite3.Connection | None = None) -> None:
        allowed = {"confidence", "status", "evidence_ids", "updated_at"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"不允许更新的字段: {sorted(bad)}")
        cols, params = [], []
        for k, v in fields.items():
            if k == "evidence_ids":
                v = _dumps(v)
            cols.append(f"{k}=?"); params.append(v)
        params.append(relation_id)
        with self._writing(conn) as c:
            c.execute(f"UPDATE knowledge_relations SET {', '.join(cols)} WHERE id=?", params)

    # ---------------- events ----------------
    def add_event(self, ev: KnowledgeEvent, conn: sqlite3.Connection | None = None) -> None:
        with self._writing(conn) as c:
            c.execute(
                """INSERT INTO knowledge_events (id, event_type, actor, target_type, target_id,
                   payload, created_at) VALUES (?,?,?,?,?,?,?)""",
                (ev.id, ev.event_type, ev.actor, ev.target_type, ev.target_id,
                 _dumps(ev.payload), ev.created_at or utc_now()),
            )

    def list_events(self, target_id: str | None = None,
                    conn: sqlite3.Connection | None = None) -> list[KnowledgeEvent]:
        sql, params = "SELECT * FROM knowledge_events", []
        if target_id:
            sql += " WHERE target_id=?"; params.append(target_id)
        sql += " ORDER BY rowid"
        with self._reading(conn) as c:
            rows = c.execute(sql, params).fetchall()
        return [KnowledgeEvent(id=r["id"], event_type=r["event_type"], actor=r["actor"],
                               target_type=r["target_type"], target_id=r["target_id"],
                               payload=json.loads(r["payload"]), created_at=r["created_at"]) for r in rows]

    # ---------------- proposals & validation ----------------
    def insert_proposal(self, proposal_id: str, kind: str, payload: dict[str, Any],
                        proposed_by: str, status: str,
                        conn: sqlite3.Connection | None = None) -> None:
        with self._writing(conn) as c:
            c.execute(
                "INSERT INTO knowledge_proposals (id, kind, payload, proposed_by, status, created_at) VALUES (?,?,?,?,?,?)",
                (proposal_id, kind, _dumps(payload), proposed_by, status, utc_now()),
            )

    def get_proposal(self, proposal_id: str,
                     conn: sqlite3.Connection | None = None) -> dict[str, Any] | None:
        with self._reading(conn) as c:
            row = c.execute("SELECT * FROM knowledge_proposals WHERE id=?", (proposal_id,)).fetchone()
        if not row:
            return None
        keys = set(row.keys())
        result: dict[str, Any] = {
            "id": row["id"], "kind": row["kind"], "payload": json.loads(row["payload"]),
            "proposed_by": row["proposed_by"], "status": row["status"], "created_at": row["created_at"],
        }
        for col in ("decision", "decided_by", "decided_at", "execution_id",
                    "idempotency_key", "request_fingerprint", "result_json"):
            if col in keys:
                result[col] = row[col]
        return result

    def get_proposal_by_idempotency_key(
        self, idempotency_key: str, conn: sqlite3.Connection | None = None
    ) -> dict[str, Any] | None:
        if not idempotency_key:
            return None
        with self._reading(conn) as c:
            row = c.execute("SELECT id FROM knowledge_proposals WHERE idempotency_key=?",
                            (idempotency_key,)).fetchone()
        if not row:
            return None
        return self.get_proposal(row["id"], conn=conn)

    def mark_proposal_terminal(
        self, conn: sqlite3.Connection, proposal_id: str, *,
        expected_status: str = "PENDING",
        status: str,
        decision: str,
        decided_by: str,
        decided_at: str,
        execution_id: str,
        idempotency_key: str,
        request_fingerprint: str,
        result_json: str,
    ) -> None:
        """条件更新提议终态：必须 WHERE status=expected_status 且 rowcount=1。"""
        with self._writing(conn) as c:
            cur = c.execute(
                """UPDATE knowledge_proposals
                   SET status=?, decision=?, decided_by=?, decided_at=?, execution_id=?,
                       idempotency_key=?, request_fingerprint=?, result_json=?
                   WHERE id=? AND status=?""",
                (status, decision, decided_by, decided_at, execution_id,
                 idempotency_key, request_fingerprint, result_json, proposal_id, expected_status),
            )
            if cur.rowcount != 1:
                raise ProposalStateConflict(
                    f"提议 {proposal_id} 条件更新失败：期望 status={expected_status!r}，rowcount={cur.rowcount}"
                )

    def set_proposal_status(self, proposal_id: str, status: str,
                            conn: sqlite3.Connection | None = None) -> None:
        """兼容旧入口：只允许从 PENDING 条件迁移，禁止无条件 UPDATE 覆盖终态。"""
        with self._writing(conn) as c:
            cur = c.execute("UPDATE knowledge_proposals SET status=? WHERE id=? AND status='PENDING'",
                            (status, proposal_id))
            if cur.rowcount != 1:
                raise ProposalStateConflict(
                    f"提议 {proposal_id} 条件状态更新失败：仅 PENDING 可迁移，rowcount={cur.rowcount}"
                )

    def save_validation(self, target_type: str, target_id: str, passed: bool, report: dict[str, Any],
                        conn: sqlite3.Connection | None = None) -> None:
        with self._writing(conn) as c:
            c.execute(
                "INSERT INTO validation_records (target_type, target_id, passed, report, created_at) VALUES (?,?,?,?,?)",
                (target_type, target_id, int(passed), _dumps(report), utc_now()),
            )

    def list_validations(self, target_id: str | None = None,
                         conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM validation_records", []
        if target_id:
            sql += " WHERE target_id=?"; params.append(target_id)
        sql += " ORDER BY id"
        with self._reading(conn) as c:
            rows = c.execute(sql, params).fetchall()
        return [{"id": r["id"], "target_type": r["target_type"], "target_id": r["target_id"],
                 "passed": bool(r["passed"]), "report": json.loads(r["report"]),
                 "created_at": r["created_at"]} for r in rows]

    # ---------------- training samples ----------------
    _SAMPLE_COLS = ("id, sample_type, messages, source_ids, expected_answer, status, license, created_by, "
                    "created_at, source_type, source_version, source_hash, transformation_version, verification_status")

    @staticmethod
    def _row_to_sample(r: sqlite3.Row) -> TrainingSample:
        return TrainingSample(
            id=r["id"], sample_type=r["sample_type"], messages=json.loads(r["messages"]),
            source_ids=json.loads(r["source_ids"]), expected_answer=r["expected_answer"], status=r["status"],
            license=r["license"], created_by=r["created_by"], created_at=r["created_at"],
            source_type=r["source_type"], source_version=r["source_version"], source_hash=r["source_hash"],
            transformation_version=r["transformation_version"], verification_status=r["verification_status"])

    def insert_training_sample(self, s: TrainingSample,
                               conn: sqlite3.Connection | None = None) -> TrainingSample:
        if not s.source_ids:
            raise ValueError("TrainingSample.source_ids 必填")
        with self._writing(conn) as c:
            c.execute(
                """INSERT INTO training_samples (id, sample_type, messages, source_ids, expected_answer,
                   status, license, created_by, created_at, source_type, source_version, source_hash,
                   transformation_version, verification_status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (s.id, s.sample_type, _dumps(s.messages), _dumps(s.source_ids), s.expected_answer, s.status,
                 s.license, s.created_by, s.created_at or utc_now(), s.source_type, s.source_version,
                 s.source_hash, s.transformation_version, s.verification_status),
            )
        return s

    def get_training_sample(self, sample_id: str) -> TrainingSample | None:
        with self.db.cursor() as conn:
            r = conn.execute("SELECT * FROM training_samples WHERE id=?", (sample_id,)).fetchone()
        return self._row_to_sample(r) if r else None

    def list_training_samples(self, status: str | None = None,
                              sample_type: str | None = None) -> list[TrainingSample]:
        sql, params = "SELECT * FROM training_samples WHERE 1=1", []
        if status:
            sql += " AND status=?"; params.append(status)
        if sample_type:
            sql += " AND sample_type=?"; params.append(sample_type)
        sql += " ORDER BY created_at, id"
        with self.db.cursor() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_sample(r) for r in rows]

    def update_sample_review(self, sample_id: str, status: str, verification_status: str,
                             conn: sqlite3.Connection | None = None) -> None:
        with self._writing(conn) as c:
            c.execute("UPDATE training_samples SET status=?, verification_status=? WHERE id=?",
                      (status, verification_status, sample_id))

    # ---------------- dataset registry ----------------
    def insert_dataset(self, dataset_id: str, name: str, version: str, manifest_hash: str,
                       stats: dict[str, Any], note: str, items: list[tuple[str, str, str]],
                       conn: sqlite3.Connection | None = None) -> None:
        """items: [(sample_id, split, group_id)]"""
        with self._writing(conn) as c:
            c.execute(
                "INSERT INTO datasets (id, name, version, manifest_hash, stats, note, created_at) VALUES (?,?,?,?,?,?,?)",
                (dataset_id, name, version, manifest_hash, _dumps(stats), note, utc_now()))
            c.executemany("INSERT INTO dataset_items (dataset_id, sample_id, split, group_id) VALUES (?,?,?,?)",
                          [(dataset_id, sid, split, gid) for sid, split, gid in items])

    def find_dataset_by_name_version(self, name: str, version: str) -> dict[str, Any] | None:
        with self.db.cursor() as conn:
            r = conn.execute("SELECT id FROM datasets WHERE name=? AND version=?", (name, version)).fetchone()
        return self.get_dataset(r["id"]) if r else None

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self.db.cursor() as conn:
            r = conn.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
            if not r:
                return None
            items = conn.execute("SELECT sample_id, split, group_id FROM dataset_items WHERE dataset_id=? ORDER BY sample_id",
                                 (dataset_id,)).fetchall()
        return {"id": r["id"], "name": r["name"], "version": r["version"], "manifest_hash": r["manifest_hash"],
                "stats": json.loads(r["stats"]), "note": r["note"], "created_at": r["created_at"],
                "items": [{"sample_id": i["sample_id"], "split": i["split"], "group_id": i["group_id"]} for i in items]}

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.db.cursor() as conn:
            rows = conn.execute("SELECT id, name, version, manifest_hash, stats, created_at FROM datasets ORDER BY created_at, id").fetchall()
        return [{"id": r["id"], "name": r["name"], "version": r["version"], "manifest_hash": r["manifest_hash"],
                 "stats": json.loads(r["stats"]), "created_at": r["created_at"]} for r in rows]

    def list_dataset_items(self, dataset_id: str) -> list[tuple[str, str, str]]:
        with self.db.cursor() as conn:
            rows = conn.execute("SELECT sample_id, split, group_id FROM dataset_items WHERE dataset_id=? ORDER BY sample_id",
                                (dataset_id,)).fetchall()
        return [(r["sample_id"], r["split"], r["group_id"]) for r in rows]

    # ---------------- sample verifications ----------------
    def add_verification(self, sample_id: str, verification_type: str, verifier: str,
                         passed: bool, claim: str, basis: str, detail: str = "",
                         conn: sqlite3.Connection | None = None) -> None:
        with self._writing(conn) as c:
            c.execute(
                """INSERT INTO sample_verifications (sample_id, verification_type, verifier, passed, claim, basis, detail, created_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (sample_id, verification_type, verifier, int(passed), claim, basis, detail, utc_now()))

    def list_verifications(self, sample_id: str) -> list[dict[str, Any]]:
        with self.db.cursor() as conn:
            rows = conn.execute("SELECT * FROM sample_verifications WHERE sample_id=? ORDER BY id", (sample_id,)).fetchall()
        return [{"id": r["id"], "sample_id": r["sample_id"], "verification_type": r["verification_type"],
                 "verifier": r["verifier"], "passed": bool(r["passed"]), "claim": r["claim"], "basis": r["basis"],
                 "detail": r["detail"], "created_at": r["created_at"]} for r in rows]

    # ---------------- stats ----------------
    def counts(self) -> dict[str, int]:
        tables = ["evidence", "knowledge_nodes", "knowledge_relations", "knowledge_events",
                  "knowledge_node_revisions", "knowledge_proposals", "training_samples"]
        with self.db.cursor() as conn:
            return {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}
"""M6-A2：MemoryReadPort 的唯一只读实现（基于 SQLite mode=ro 快照视图）。

- 每次读取通过独立的 `Database(path, readonly=True)` 连接访问，不复用可写句柄；
- 所有读取方法只调用 `Repository` 的只读方法（快照内封装的 DB 甚至不提供 transaction）；
- `lookup` 在单个只读事务内加载节点、关系、证据，保证同一查询使用同一数据库视图；
- 检索排序、评分公式、准入状态集合沿用既有 M1/M2 语义，不引入向量库或新算法。
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from cognitive.memory_port import (
    AnswerDecision,
    ConflictRef,
    EvidenceRef,
    LineageEntry,
    MemoryHit,
    MemoryQueryRequest,
    MemoryQueryResult,
    MemoryReadPort,
    NodeHistory,
    RevisionRecord,
)
from core.text import tokenize
from core.types import ADMITTED_STATUSES, KnowledgeNode, KnowledgeRelation, RelationStatus
from memory.database import Database
from memory.repository import Repository


class _BoundReadOnlyDB:
    """把 Repository 的 cursor() 绑定到调用方已开启的单个只读连接上。

    有意只实现 cursor()：若 Repository 的写方法被误调用，会因缺少 transaction()
    直接失败，而不会落到另一个可写连接。
    """

    readonly = True

    def __init__(self, conn):
        self._conn = conn

    @contextmanager
    def cursor(self) -> Iterator[Any]:
        yield self._conn


class MemoryReaderAdapter(MemoryReadPort):
    """实现 `MemoryReadPort` 的只读仓储适配器。"""

    readonly = True

    def __init__(self, source: Any):
        repo = getattr(source, "repo", source)
        db = getattr(repo, "db", None)
        if db is None or not hasattr(db, "path"):
            raise TypeError("MemoryReaderAdapter 需要带 repo.db.path 的记忆对象或 Repository")
        self.db_path = Path(db.path).resolve()
        # 无论调用方传入的是可写 OntoMeshMemory 还是只读 shim，都重新以 mode=ro 打开。
        self._db = Database(self.db_path, readonly=True)
        self._repo = Repository(self._db)

    @contextmanager
    def _snapshot(self) -> Iterator[Repository]:
        """单个只读连接 + 单个只读事务，提供一致的 SELECT 视图。"""
        with self._db.cursor() as conn:
            conn.execute("BEGIN")
            try:
                yield Repository(_BoundReadOnlyDB(conn))
            finally:
                conn.rollback()

    # ---------------- evidence / conflict helpers ----------------
    @staticmethod
    def _evidence_refs(repo: Repository, ids: Sequence[str]) -> tuple[EvidenceRef, ...]:
        refs: list[EvidenceRef] = []
        for eid in ids:
            ev = repo.get_evidence(eid)
            if ev is None:
                refs.append(EvidenceRef.missing_ref(eid))
            else:
                refs.append(EvidenceRef(
                    evidence_id=ev.id, source_type=ev.source_type, source_ref=ev.source_ref,
                    excerpt=ev.excerpt, license=ev.license, content_hash=ev.content_hash,
                    missing=False,
                ))
        return tuple(refs)

    @staticmethod
    def _is_admitted(node: KnowledgeNode | None) -> bool:
        return node is not None and node.status in ADMITTED_STATUSES

    def _conflict_refs(self, repo: Repository, node: KnowledgeNode,
                       active_relations: Sequence[KnowledgeRelation] | None = None,
                       nodes_by_id: dict[str, KnowledgeNode] | None = None) -> tuple[ConflictRef, ...]:
        if not self._is_admitted(node):
            return ()
        rels = active_relations if active_relations is not None else repo.list_relations(
            relation_type="CONTRADICTS", status=RelationStatus.ACTIVE.value)
        out: list[ConflictRef] = []
        for rel in rels:
            if rel.relation_type != "CONTRADICTS" or rel.status != RelationStatus.ACTIVE.value:
                continue
            if node.id not in (rel.source_id, rel.target_id):
                continue
            other_id = rel.target_id if rel.source_id == node.id else rel.source_id
            other = nodes_by_id.get(other_id) if nodes_by_id is not None else repo.get_node(other_id)
            # 有效当前冲突要求两端都是已准入节点；未准入的另一端不能充当当前事实，
            # 也不能让已准入节点被它诋毁成 CONFLICT。
            if not self._is_admitted(other):
                continue
            out.append(ConflictRef(
                relation_id=rel.id, node_id=node.id, other_node_id=other.id,
                other_title=other.title, other_status=other.status, other_version=other.version,
                other_content=other.content,
                relation_evidence=self._evidence_refs(repo, rel.evidence_ids),
                other_evidence=self._evidence_refs(repo, other.evidence_ids),
            ))
        return tuple(out)

    def _hit_from_node(self, repo: Repository, node: KnowledgeNode, score: float = 0.0,
                       active_relations: Sequence[KnowledgeRelation] | None = None,
                       nodes_by_id: dict[str, KnowledgeNode] | None = None) -> MemoryHit:
        return MemoryHit(
            node_id=node.id, node_type=node.node_type, title=node.title, content=node.content,
            status=node.status, version=node.version, confidence=node.confidence,
            lineage_id=node.lineage_id, score=round(float(score), 4),
            evidence=self._evidence_refs(repo, node.evidence_ids),
            conflicts=self._conflict_refs(repo, node, active_relations, nodes_by_id),
            updated_at=node.updated_at,
        )

    @staticmethod
    def _dedupe_evidence(refs: Sequence[EvidenceRef]) -> tuple[EvidenceRef, ...]:
        seen: set[str] = set()
        out: list[EvidenceRef] = []
        for ref in refs:
            if ref.evidence_id in seen:
                continue
            seen.add(ref.evidence_id)
            out.append(ref)
        return tuple(out)

    @staticmethod
    def _evidence_complete(refs: Sequence[EvidenceRef]) -> bool:
        return bool(refs) and not any(r.missing for r in refs)

    # ---------------- MemoryReadPort ----------------
    def lookup(self, request: MemoryQueryRequest) -> MemoryQueryResult:
        if not isinstance(request, MemoryQueryRequest):
            raise TypeError("request 必须是 MemoryQueryRequest")
        with self._snapshot() as repo:
            q_all = tokenize(request.query)
            q = {t for t in q_all if len(t) >= 2} or q_all
            if not q:
                return MemoryQueryResult(query=request.query, decision=AnswerDecision.NOT_FOUND,
                                         reason="no_hit", hits=(), inactive_hits=(), citations=(),
                                         conflicts=(), evidence_complete=False)
            all_nodes = repo.find_nodes()
            nodes_by_id = {n.id: n for n in all_nodes}
            active_relations = repo.list_relations(relation_type="CONTRADICTS",
                                                   status=RelationStatus.ACTIVE.value)
            admitted_scored: list[tuple[float, KnowledgeNode]] = []
            inactive_scored: list[tuple[float, KnowledgeNode]] = []
            for node in all_nodes:
                admitted = node.status in ADMITTED_STATUSES
                if not admitted and not request.include_history:
                    continue
                title_hit = len(q & tokenize(node.title))
                content_hit = len(q & tokenize(node.content))
                if not (title_hit or content_hit):
                    continue
                score = round((2.0 * title_hit + content_hit) / (len(q) ** 0.5), 4)
                if admitted:
                    admitted_scored.append((score, node))
                else:
                    inactive_scored.append((score, node))
            admitted_scored.sort(key=lambda x: (-x[0], x[1].id))
            inactive_scored.sort(key=lambda x: (-x[0], x[1].id))
            hits = tuple(
                self._hit_from_node(repo, node, score, active_relations, nodes_by_id)
                for score, node in admitted_scored[:request.top_k]
            )
            inactive_hits = tuple(
                self._hit_from_node(repo, node, score, active_relations, nodes_by_id)
                for score, node in inactive_scored[:request.top_k]
            ) if request.include_history else ()

            if hits:
                conflicts: list[ConflictRef] = []
                seen_relations: set[str] = set()
                for hit in hits:
                    for conflict in hit.conflicts:
                        if conflict.relation_id in seen_relations:
                            continue
                        seen_relations.add(conflict.relation_id)
                        conflicts.append(conflict)
                conflict_tuple = tuple(conflicts)
                hits_complete = all(self._evidence_complete(h.evidence) for h in hits)
                if conflict_tuple:
                    citations_parts: list[EvidenceRef] = []
                    for hit in hits:
                        citations_parts.extend(hit.evidence)
                    for conflict in conflict_tuple:
                        citations_parts.extend(conflict.relation_evidence)
                        citations_parts.extend(conflict.other_evidence)
                    conflict_evidence_complete = all(
                        self._evidence_complete(c.relation_evidence) and
                        self._evidence_complete(c.other_evidence)
                        for c in conflict_tuple
                    )
                    return MemoryQueryResult(
                        query=request.query, decision=AnswerDecision.CONFLICT,
                        reason="active_conflict", hits=hits, inactive_hits=inactive_hits,
                        citations=self._dedupe_evidence(citations_parts),
                        conflicts=conflict_tuple,
                        evidence_complete=hits_complete and conflict_evidence_complete,
                    )
                if not hits_complete:
                    return MemoryQueryResult(
                        query=request.query, decision=AnswerDecision.INSUFFICIENT_EVIDENCE,
                        reason="missing_evidence", hits=hits, inactive_hits=inactive_hits,
                        citations=self._dedupe_evidence([e for h in hits for e in h.evidence]),
                        conflicts=(), evidence_complete=False,
                    )
                return MemoryQueryResult(
                    query=request.query, decision=AnswerDecision.ANSWERABLE,
                    reason="admitted_match", hits=hits, inactive_hits=inactive_hits,
                    citations=self._dedupe_evidence([e for h in hits for e in h.evidence]),
                    conflicts=(), evidence_complete=True,
                )

            if request.include_history and inactive_hits:
                return MemoryQueryResult(
                    query=request.query, decision=AnswerDecision.NOT_ADMITTED,
                    reason="inactive_only", hits=(), inactive_hits=inactive_hits,
                    citations=(), conflicts=(), evidence_complete=False,
                )
            return MemoryQueryResult(
                query=request.query, decision=AnswerDecision.NOT_FOUND,
                reason="no_hit", hits=(), inactive_hits=inactive_hits,
                citations=(), conflicts=(), evidence_complete=False,
            )

    def get_node(self, node_id: str) -> MemoryHit:
        with self._snapshot() as repo:
            node = repo.get_node(node_id)
            if node is None:
                raise KeyError(f"节点不存在: {node_id}")
            return self._hit_from_node(repo, node)

    def revision_history(self, node_id: str) -> NodeHistory:
        with self._snapshot() as repo:
            node = repo.get_node(node_id)
            if node is None:
                raise KeyError(f"节点不存在: {node_id}")
            hit = self._hit_from_node(repo, node)
            revisions = tuple(
                RevisionRecord(
                    revision_id=int(r["id"]), node_id=r["node_id"], version=int(r["version"]),
                    change_type=r["change_type"], snapshot=r["snapshot"], reason=r["reason"],
                    evidence_ids=tuple(r["evidence_ids"]), actor=r["actor"],
                    created_at=r["created_at"],
                )
                for r in repo.list_revisions(node.id)
            )
            root = node.lineage_id or node.id
            lineage = tuple(
                LineageEntry(node_id=n.id, status=n.status, version=n.version,
                             title=n.title, updated_at=n.updated_at)
                for n in repo.find_nodes()
                if n.lineage_id == root or n.id == root
            )
            return NodeHistory(node=hit, revisions=revisions, lineage=lineage)

    def find_conflicts(self, node_id: str) -> tuple[ConflictRef, ...]:
        with self._snapshot() as repo:
            node = repo.get_node(node_id)
            if node is None:
                return ()
            return self._conflict_refs(repo, node)

    def get_evidence(self, evidence_ids: Sequence[str]) -> tuple[EvidenceRef, ...]:
        with self._snapshot() as repo:
            return self._evidence_refs(repo, list(evidence_ids))
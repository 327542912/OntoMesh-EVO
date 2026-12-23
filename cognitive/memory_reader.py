"""CPU 认知记忆兼容门面（M6-A2）。

旧公开方法保留，但所有检索、准入过滤、冲突识别和证据组装统一转发到
`MemoryReadPort` 的唯一实现 `MemoryReaderAdapter`；本模块只做旧返回结构适配。
`record_revision` 保留旧方法名，但改为只返回未持久化的修订提议（PROPOSED），
不再直接修改节点、版本、关系或产生已应用修订事件。
"""
from __future__ import annotations

import copy
import warnings
from typing import Any

from cognitive.memory_port import (
    AnswerDecision,
    ConflictRef,
    EvidenceRef,
    MemoryHit,
    MemoryQueryRequest,
    RevisionRecord,
    LineageEntry,
)
from cognitive.memory_reader_adapter import MemoryReaderAdapter

_DECISION_TO_LEGACY = {
    AnswerDecision.ANSWERABLE: "answered",
    AnswerDecision.CONFLICT: "conflict",
    AnswerDecision.INSUFFICIENT_EVIDENCE: "insufficient_evidence",
    AnswerDecision.NOT_FOUND: "unknown",
    AnswerDecision.NOT_ADMITTED: "inactive_only",
}


def _legacy_evidence(ref: EvidenceRef) -> dict[str, Any]:
    if ref.missing:
        return {"id": ref.evidence_id, "missing": True}
    return {
        "id": ref.evidence_id,
        "source_type": ref.source_type,
        "source_ref": ref.source_ref,
        "excerpt": ref.excerpt,
        "license": ref.license,
    }


def _legacy_conflict(ref: ConflictRef) -> dict[str, Any]:
    return {
        "node_id": ref.node_id,
        "relation_id": ref.relation_id,
        "other_id": ref.other_node_id,
        "other_title": ref.other_title,
        "other_status": ref.other_status,
        "other_content": ref.other_content,
        "relation_evidence": [_legacy_evidence(e) for e in ref.relation_evidence],
    }


def _legacy_hit(hit: MemoryHit, include_score: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": hit.node_id,
        "node_type": hit.node_type,
        "title": hit.title,
        "content": hit.content,
        "status": hit.status,
        "version": hit.version,
        "confidence": hit.confidence,
        "lineage_id": hit.lineage_id,
        "admitted": hit.admitted,
        "evidence": [_legacy_evidence(e) for e in hit.evidence],
        "conflicts": [_legacy_conflict(c) for c in hit.conflicts],
    }
    if include_score:
        out["score"] = round(float(hit.score), 4)
    return out


def _legacy_revision(rev: RevisionRecord) -> dict[str, Any]:
    return {
        "id": rev.revision_id,
        "node_id": rev.node_id,
        "version": rev.version,
        "change_type": rev.change_type,
        "snapshot": rev.snapshot,
        "reason": rev.reason,
        "evidence_ids": list(rev.evidence_ids),
        "actor": rev.actor,
        "created_at": rev.created_at,
    }


def _legacy_lineage(entry: LineageEntry) -> dict[str, Any]:
    return {
        "id": entry.node_id,
        "status": entry.status,
        "version": entry.version,
        "title": entry.title,
        "updated_at": entry.updated_at,
    }


class MemoryReader:
    """旧认知记忆接口的兼容门面；所有读取判定委托 `MemoryReadPort`。"""

    def __init__(self, memory):
        self.mem = memory
        self._read_port = MemoryReaderAdapter(memory)

    # ---------------- 读取：统一转发到 MemoryReadPort ----------------
    def node_view(self, node_id: str, include_history: bool = False) -> dict:
        if include_history:
            hist = self._read_port.revision_history(node_id)
            view = _legacy_hit(hist.node)
            view["revisions"] = [_legacy_revision(r) for r in hist.revisions]
            view["lineage"] = [_legacy_lineage(e) for e in hist.lineage]
            return view
        return _legacy_hit(self._read_port.get_node(node_id))

    def lookup(self, query: str, top_k: int = 3, include_history: bool = False) -> list[dict]:
        result = self._read_port.lookup(MemoryQueryRequest(
            query=query, top_k=top_k, include_history=include_history))
        rows = list(result.hits)
        if include_history:
            rows.extend(result.inactive_hits)
        rows.sort(key=lambda h: (-h.score, h.node_id))
        return [_legacy_hit(h, include_score=True) for h in rows[:top_k]]

    def answer(self, query: str, top_k: int = 3) -> dict:
        result = self._read_port.lookup(MemoryQueryRequest(
            query=query, top_k=top_k, include_history=True))
        status = _DECISION_TO_LEGACY[result.decision]
        if result.decision == AnswerDecision.ANSWERABLE:
            primary = result.hits[0]
            text = (
                f"[{primary.node_id} v{primary.version} {primary.status}] "
                f"{primary.title}：{primary.content}（证据：" +
                "；".join(f"{e.evidence_id} {e.source_type} {e.source_ref}" for e in primary.evidence) +
                "）"
            )
            return {
                "status": "answered",
                "answer": text,
                "citations": [_legacy_evidence(e) for e in primary.evidence],
                "hits": [_legacy_hit(h, include_score=True) for h in result.hits],
                "conflict": False,
            }
        if result.decision == AnswerDecision.CONFLICT:
            primary = result.hits[0]
            side_ids = [primary.node_id]
            for conflict in result.conflicts:
                for nid in (conflict.node_id, conflict.other_node_id):
                    if nid not in side_ids:
                        side_ids.append(nid)
            sides: list[dict[str, Any]] = []
            for nid in side_ids:
                try:
                    sides.append(_legacy_hit(self._read_port.get_node(nid), include_score=True))
                except KeyError:
                    continue
            text = "发现知识冲突，不能单一断言：" + "；".join(
                f"[{s['id']} v{s['version']} {s['status']}] {s['title']}：{s['content']}"
                for s in sides
            ) + "。请人工依据证据裁决。"
            details = [_legacy_conflict(c) for c in result.conflicts]
            citations = [[_legacy_evidence(e) for e in c.relation_evidence] for c in result.conflicts]
            return {
                "status": "conflict",
                "answer": text,
                "conflict": True,
                "citations": citations,
                "hits": sides,
                "conflict_details": details,
            }
        if result.decision == AnswerDecision.INSUFFICIENT_EVIDENCE:
            return {
                "status": "insufficient_evidence",
                "answer": "检索到节点但证据缺失/不完整，拒绝给出确定回答。",
                "citations": [],
                "hits": [_legacy_hit(h, include_score=True) for h in result.hits],
                "conflict": False,
            }
        if result.decision == AnswerDecision.NOT_ADMITTED:
            return {
                "status": "inactive_only",
                "answer": "该知识仅有已废弃/修订中历史版本，当前没有可引用的已准入结论。",
                "citations": [],
                "hits": [_legacy_hit(h, include_score=True) for h in result.inactive_hits],
                "conflict": False,
            }
        return {
            "status": "unknown",
            "answer": "不知道：知识库未检索到已准入且带证据的相关记录。",
            "citations": [],
            "hits": [],
            "conflict": False,
        }

    def revision_history(self, node_id: str) -> dict:
        return self.node_view(node_id, include_history=True)

    # ---------------- 兼容写入口：只生成提议，不落库 ----------------
    def record_revision(self, node_id: str, changes: dict, reason: str,
                        evidence_ids: list[str], actor: str = "user") -> dict[str, Any]:
        """已废弃的兼容入口：只返回未持久化的 REVISE_NODE 提议对象。

        不修改节点版本/状态、不修改关系、不写修订快照、不写事件、不写 proposals 表。
        """
        if actor != "user":
            raise PermissionError("仅允许 actor=user 发起知识修订提议")
        if not isinstance(changes, dict):
            raise TypeError("changes 必须是 dict")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("修订必须提供 reason 与 evidence_ids")
        if not evidence_ids:
            raise ValueError("修订必须提供 reason 与 evidence_ids")
        warnings.warn(
            "MemoryReader.record_revision 已废弃：现在只返回未持久化的 PROPOSED 修订提议，"
            "不会直接应用修订；请迁移到受治理的写端口与人工批准流程。",
            DeprecationWarning, stacklevel=2,
        )
        # 读取目标节点与证据引用（只读路径）；不验证/不应用。
        self._read_port.get_node(node_id)
        refs = self._read_port.get_evidence(list(evidence_ids))
        return {
            "status": "PROPOSED",
            "persisted": False,
            "kind": "REVISE_NODE",
            "node_id": node_id,
            "changes": copy.deepcopy(changes),
            "reason": reason,
            "evidence_ids": list(evidence_ids),
            "evidence": [ref.to_dict() for ref in refs],
            "proposed_by": actor,
            "note": "兼容入口只返回未持久化的待处理修订提议；未修改节点/版本/关系/事件。",
        }
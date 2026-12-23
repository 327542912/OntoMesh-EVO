"""M6-D3 第三批 D2-D：个人偏好审批、查询与冲突（仅复用 PREFERENCE 节点，不新增 schema）。

边界：
- 结构化语义只来自 ``meta["preference"]``：key / value / scope / priority / schema_version；
- 提议创建只写 PENDING ``knowledge_proposals``，不直接创建或晋级节点；
- 人工批准/拒绝委托 D2-A ``StructureManager.apply_proposal_once`` 单 WriteUnit 原子提交；
- ``priority`` 只用于展示/列表排序，绝不用于冲突裁决；同 key 异值一律 CONFLICT；
- PENDING / CANDIDATE / REVISED 不可作为当前偏好事实；DEPRECATED 不返回当前值；
- 查询不调用模型、不写数据库；只读模式拒绝一切写入。
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from cognitive.memory_port import EvidenceRef
from cognitive.structure_manager import StructureManager, _validate_approver
from core.config import Config
from core.types import ADMITTED_STATUSES, ValidationReport
from memory.repository import Repository

PREFERENCE_SCHEMA_VERSION = 1
DEFAULT_PRIORITY = 50
DEFAULT_CONFIDENCE = 0.8
MAX_KEY_LENGTH = 64
MAX_VALUE_DEPTH = 32
MAX_CANONICAL_VALUE_LENGTH = 4096

_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]*(\.[a-z][a-z0-9_-]*)*$")
_RESERVED_KEY_PREFIXES = ("system.", "internal.", "reserved.")
_RESERVED_KEYS = frozenset({"system", "internal", "reserved"})
_PROPOSAL_STATUSES = frozenset({"PENDING", "APPLIED", "REJECTED"})


class PreferenceError(Exception):
    """偏好域错误基类：稳定 code + reason，便于调用方区分治理失败类型。"""

    code = "PREFERENCE_ERROR"

    def __init__(self, code: str, message: str, reason: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.reason = reason or code


class PreferenceValidationError(PreferenceError):
    code = "PREFERENCE_VALIDATION_ERROR"

    def __init__(self, reason: str, message: str = ""):
        super().__init__("PREFERENCE_VALIDATION_ERROR", message or reason, reason=reason)


class PreferenceReadOnlyError(PreferenceError, PermissionError):
    code = "PREFERENCE_READONLY"

    def __init__(self, message: str = "只读模式禁止写入个人偏好"):
        PreferenceError.__init__(self, "PREFERENCE_READONLY", message, reason="readonly")


# ---------------- 输入校验 ----------------
def validate_preference_key(key: Any) -> str:
    if not isinstance(key, str) or not key:
        raise PreferenceValidationError("invalid_key", "偏好 key 必须是非空字符串")
    if key != key.strip() or any(ch.isspace() for ch in key):
        raise PreferenceValidationError("invalid_key", "偏好 key 不得包含空白")
    if len(key) > MAX_KEY_LENGTH:
        raise PreferenceValidationError("invalid_key", f"偏好 key 超过长度上限 {MAX_KEY_LENGTH}")
    if not _KEY_RE.fullmatch(key):
        raise PreferenceValidationError(
            "invalid_key", "偏好 key 必须为小写 namespace.name 形式，仅允许 [a-z0-9_-] 与点分隔"
        )
    if key in _RESERVED_KEYS or key.startswith(_RESERVED_KEY_PREFIXES):
        raise PreferenceValidationError("invalid_key", f"偏好 key 使用了保留前缀: {key}")
    return key


def validate_preference_scope(scope: Any) -> str:
    if scope != "global":
        raise PreferenceValidationError("invalid_scope", "scope v0.1 仅支持 'global'")
    return "global"


def validate_preference_priority(priority: Any) -> int:
    if not isinstance(priority, int) or isinstance(priority, bool) or not (0 <= priority <= 100):
        raise PreferenceValidationError("invalid_priority", "priority 必须是 0–100 的整数")
    return priority


def validate_preference_value(value: Any) -> str:
    """校验 JSON 规范值（禁止 null/NaN/Infinity/非字符串键/深层嵌套），返回规范 JSON 文本。"""
    def _walk(v: Any, depth: int) -> None:
        if depth > MAX_VALUE_DEPTH:
            raise PreferenceValidationError("invalid_value", "value 嵌套过深")
        if isinstance(v, bool):
            return
        if isinstance(v, int):
            return
        if isinstance(v, float):
            if not math.isfinite(v):
                raise PreferenceValidationError("invalid_value", "value 禁止 NaN/Infinity")
            return
        if isinstance(v, str):
            return
        if isinstance(v, list):
            for item in v:
                _walk(item, depth + 1)
            return
        if isinstance(v, dict):
            for k, item in v.items():
                if not isinstance(k, str) or k == "":
                    raise PreferenceValidationError("invalid_value", "value 对象键必须是非空字符串")
                _walk(item, depth + 1)
            return
        raise PreferenceValidationError(
            "invalid_value", "value 仅允许字符串/数字/布尔/有限数组/有限对象"
        )

    _walk(value, 0)
    try:
        canon = json.dumps(value, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PreferenceValidationError("invalid_value", f"value 无法规范序列化: {exc}") from exc
    if len(canon) > MAX_CANONICAL_VALUE_LENGTH:
        raise PreferenceValidationError("invalid_value", "value 规范 JSON 过长")
    return canon


def _validate_confidence(confidence: Any) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) \
            or not math.isfinite(float(confidence)) or not (0.0 <= float(confidence) <= 1.0):
        raise PreferenceValidationError("invalid_confidence", "confidence 必须是 [0,1] 有限数字")
    return float(confidence)


def _validate_actor(actor: Any, field_name: str) -> str:
    if not isinstance(actor, str) or not actor.strip() or actor != actor.strip() \
            or any(ch.isspace() for ch in actor):
        raise PreferenceValidationError("invalid_actor", f"{field_name} 必须是非空无空白字符串")
    return actor


def _validate_evidence_ids(evidence_ids: Any) -> list[str]:
    if not isinstance(evidence_ids, (list, tuple)):
        raise PreferenceValidationError("invalid_evidence_ids", "evidence_ids 必须是字符串列表")
    ids = list(evidence_ids)
    if not ids:
        raise PreferenceValidationError("empty_evidence", "evidence_ids 不能为空")
    for eid in ids:
        if not isinstance(eid, str) or not eid.strip():
            raise PreferenceValidationError("invalid_evidence_ids", "evidence_ids 含非法 id")
    return list(dict.fromkeys(ids))


# ---------------- DTO ----------------
def _evidence_tuple(items: list[EvidenceRef]) -> tuple[EvidenceRef, ...]:
    return tuple(items)


@dataclass(frozen=True)
class PreferenceCandidate:
    node_id: str
    key: str
    value: Any
    canonical_value: str
    scope: str
    priority: int
    status: str
    version: int
    evidence: tuple[EvidenceRef, ...] = ()
    updated_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", _evidence_tuple(list(self.evidence)))

    @property
    def admitted(self) -> bool:
        return self.status in ADMITTED_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id, "key": self.key, "value": self.value,
            "canonical_value": self.canonical_value, "scope": self.scope,
            "priority": self.priority, "status": self.status, "version": self.version,
            "admitted": self.admitted,
            "evidence": [e.to_dict() for e in self.evidence], "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class PreferenceResolution:
    state: str
    key: str
    scope: str = "global"
    value: Any = None
    canonical_value: str = ""
    node_id: str = ""
    version: int = 0
    priority: int | None = None
    evidence: tuple[EvidenceRef, ...] = ()
    candidates: tuple[PreferenceCandidate, ...] = ()
    duplicate_node_ids: tuple[str, ...] = ()
    pending_proposal_ids: tuple[str, ...] = ()
    conflicts: tuple[dict[str, Any], ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", _evidence_tuple(list(self.evidence)))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "duplicate_node_ids", tuple(self.duplicate_node_ids))
        object.__setattr__(self, "pending_proposal_ids", tuple(self.pending_proposal_ids))
        object.__setattr__(self, "conflicts", tuple(self.conflicts))

    @property
    def resolved(self) -> bool:
        return self.state == "RESOLVED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state, "resolved": self.resolved, "key": self.key, "scope": self.scope,
            "value": self.value, "canonical_value": self.canonical_value,
            "node_id": self.node_id, "version": self.version, "priority": self.priority,
            "evidence": [e.to_dict() for e in self.evidence],
            "candidates": [c.to_dict() for c in self.candidates],
            "duplicate_node_ids": list(self.duplicate_node_ids),
            "pending_proposal_ids": list(self.pending_proposal_ids),
            "conflicts": [dict(c) for c in self.conflicts],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PreferenceView:
    key: str
    value: Any
    canonical_value: str
    scope: str
    priority: int
    node_id: str
    version: int
    status: str
    evidence: tuple[EvidenceRef, ...] = ()
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", _evidence_tuple(list(self.evidence)))

    @property
    def admitted(self) -> bool:
        return self.status in ADMITTED_STATUSES

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["evidence"] = [e.to_dict() for e in self.evidence]
        out["admitted"] = self.admitted
        return out


@dataclass(frozen=True)
class PreferenceProposal:
    proposal_id: str
    kind: str
    status: str
    proposed_by: str
    key: str
    value: Any = None
    canonical_value: str = ""
    scope: str = "global"
    priority: int | None = None
    node_id: str = ""
    created_at: str = ""
    decision: str = ""
    decided_by: str = ""
    decided_at: str = ""
    idempotency_key: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------- 内部辅助 ----------------
def _pref_from_meta(meta: Any) -> dict[str, Any] | None:
    if not isinstance(meta, dict):
        return None
    pref = meta.get("preference")
    if not isinstance(pref, dict):
        return None
    if not isinstance(pref.get("key"), str):
        return None
    if "value" not in pref:
        return None
    scope = pref.get("scope", "global")
    priority = pref.get("priority", DEFAULT_PRIORITY)
    if not isinstance(scope, str) or not isinstance(priority, int) or isinstance(priority, bool):
        return None
    return {
        "key": pref["key"], "value": pref["value"], "scope": scope,
        "priority": priority, "schema_version": pref.get("schema_version", PREFERENCE_SCHEMA_VERSION),
    }


def _preference_proposal_info(kind: str, payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    pref = None
    node_id = ""
    if kind == "CREATE_NODE":
        if payload.get("node_type") != "PREFERENCE":
            return None
        pref = _pref_from_meta(payload.get("meta"))
    elif kind == "REVISE_NODE":
        changes = payload.get("changes")
        if isinstance(changes, dict):
            pref = _pref_from_meta(changes.get("meta"))
        node_id = str(payload.get("node_id") or "")
    if pref is None:
        return None
    return {"preference": pref, "node_id": node_id}


def _canonical_or_empty(value: Any) -> str:
    try:
        return validate_preference_value(value)
    except PreferenceValidationError:
        return ""


class PreferenceService:
    """D2-D 个人偏好服务：提议、人工审批、修订、查询、冲突与列表。"""

    def __init__(self, memory: Any | None = None, *, db: Any | None = None,
                 config: Config | None = None, readonly: bool = False):
        if memory is not None:
            self.mem = memory
            self.db = memory.db
            self.repo = memory.repo
            self.config = config or memory.config
            self.structure: StructureManager | None = getattr(memory, "structure", None)
            self.nodes = getattr(memory, "nodes", None)
            self.readonly = bool(readonly or getattr(self.db, "readonly", False))
        else:
            if db is None:
                raise TypeError("PreferenceService 需要 memory 或 db")
            self.mem = None
            self.db = db
            self.repo = Repository(db)
            self.config = config or Config()
            self.structure = None
            self.nodes = None
            self.readonly = bool(readonly or getattr(db, "readonly", False))

    # ---------- 写入边界 ----------
    def _ensure_writable(self) -> None:
        if self.readonly or getattr(self.db, "readonly", False):
            raise PreferenceReadOnlyError()
        if self.structure is None or self.nodes is None:
            raise PreferenceReadOnlyError("当前 PreferenceService 未绑定可写记忆对象")

    def _check_evidence(self, conn: sqlite3.Connection, evidence_ids: list[str]) -> None:
        missing = self.repo.missing_evidence_ids(evidence_ids, conn=conn)
        if missing:
            raise PreferenceValidationError("unknown_evidence", f"引用了不存在的证据: {missing}")

    def _node_pref(self, node: Any) -> dict[str, Any] | None:
        return _pref_from_meta(node.meta)

    def _matching_nodes(self, conn: sqlite3.Connection, key: str,
                        scope: str = "global") -> list[Any]:
        out = []
        for node in self.repo.find_nodes(node_type="PREFERENCE", conn=conn):
            pref = self._node_pref(node)
            if pref is None:
                continue
            if pref["key"] == key and pref["scope"] == scope:
                out.append(node)
        return out

    def _evidence_refs(self, conn: sqlite3.Connection,
                       evidence_ids: list[str]) -> tuple[EvidenceRef, ...]:
        refs: list[EvidenceRef] = []
        for eid in evidence_ids:
            ev = self.repo.get_evidence(eid, conn=conn)
            if ev is None:
                refs.append(EvidenceRef.missing_ref(eid))
            else:
                refs.append(EvidenceRef(
                    evidence_id=ev.id, source_type=ev.source_type, source_ref=ev.source_ref,
                    excerpt=ev.excerpt, license=ev.license, content_hash=ev.content_hash,
                ))
        return tuple(refs)

    def _candidate(self, conn: sqlite3.Connection, node: Any,
                   pref: dict[str, Any]) -> PreferenceCandidate:
        return PreferenceCandidate(
            node_id=node.id, key=pref["key"], value=pref["value"],
            canonical_value=_canonical_or_empty(pref["value"]), scope=pref["scope"],
            priority=pref["priority"], status=node.status, version=node.version,
            evidence=self._evidence_refs(conn, list(node.evidence_ids)),
            updated_at=node.updated_at,
        )

    def _view(self, conn: sqlite3.Connection, node: Any, pref: dict[str, Any]) -> PreferenceView:
        return PreferenceView(
            key=pref["key"], value=pref["value"],
            canonical_value=_canonical_or_empty(pref["value"]), scope=pref["scope"],
            priority=pref["priority"], node_id=node.id, version=node.version,
            status=node.status, evidence=self._evidence_refs(conn, list(node.evidence_ids)),
            created_at=node.created_at, updated_at=node.updated_at,
        )

    def _pending_preference_proposals(self, conn: sqlite3.Connection, key: str,
                                      scope: str = "global") -> list[str]:
        rows = conn.execute(
            "SELECT id, kind, payload FROM knowledge_proposals "
            "WHERE status='PENDING' ORDER BY created_at, id"
        ).fetchall()
        ids = []
        for row in rows:
            try:
                payload = json.loads(row["payload"])
            except (TypeError, ValueError):
                continue
            info = _preference_proposal_info(row["kind"], payload)
            if info is None:
                continue
            pref = info["preference"]
            if pref["key"] == key and pref["scope"] == scope:
                ids.append(row["id"])
        return ids

    def _active_contradictions(self, conn: sqlite3.Connection,
                               nodes: list[Any]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for node in nodes:
            rels = (self.repo.list_relations(source_id=node.id, relation_type="CONTRADICTS", conn=conn)
                    + self.repo.list_relations(target_id=node.id, relation_type="CONTRADICTS", conn=conn))
            for rel in rels:
                if rel.id in seen or rel.status != "ACTIVE":
                    continue
                other_id = rel.target_id if rel.source_id == node.id else rel.source_id
                other = self.repo.get_node(other_id, conn=conn)
                if other is None or other.status not in ADMITTED_STATUSES:
                    continue
                seen.add(rel.id)
                out.append({
                    "relation_id": rel.id, "node_id": node.id, "other_node_id": other.id,
                    "other_title": other.title, "other_status": other.status,
                    "other_version": other.version, "relation_status": rel.status,
                })
        out.sort(key=lambda c: (c["relation_id"], c["node_id"], c["other_node_id"]))
        return out

    def _proposal_info_or_error(self, proposal_id: str, conn: sqlite3.Connection) -> tuple[dict[str, Any], dict[str, Any]]:
        p = self.repo.get_proposal(proposal_id, conn=conn)
        if p is None:
            raise KeyError(f"提议不存在: {proposal_id}")
        info = _preference_proposal_info(p["kind"], p["payload"])
        if info is None:
            raise PreferenceValidationError(
                "not_preference_proposal", f"提议 {proposal_id} 不是个人偏好提议"
            )
        pref = info["preference"]
        validate_preference_key(pref["key"])
        validate_preference_value(pref["value"])
        validate_preference_scope(pref["scope"])
        validate_preference_priority(pref["priority"])
        return p, info

    # ---------- 提议 ----------
    def propose_preference(self, key: str, value: Any, evidence_ids: list[str],
                           proposed_by: str, priority: int = DEFAULT_PRIORITY,
                           scope: str = "global", confidence: float = DEFAULT_CONFIDENCE) -> str:
        """只创建 PENDING CREATE_NODE 偏好提议；不创建/晋级节点。"""
        self._ensure_writable()
        key = validate_preference_key(key)
        canonical = validate_preference_value(value)
        scope = validate_preference_scope(scope)
        priority = validate_preference_priority(priority)
        confidence = _validate_confidence(confidence)
        proposed_by = _validate_actor(proposed_by, "proposed_by")
        evidence = _validate_evidence_ids(evidence_ids)

        with self.db.cursor() as conn:
            self._check_evidence(conn, evidence)
            for node in self._matching_nodes(conn, key, scope):
                pref = self._node_pref(node)
                if (node.status in ADMITTED_STATUSES and pref is not None
                        and _canonical_or_empty(pref["value"]) == canonical):
                    raise PreferenceValidationError(
                        "duplicate_preference",
                        f"已存在同 key 同值的准入偏好节点: {node.id}",
                    )

        preference_meta = {
            "key": key, "value": value, "scope": scope, "priority": priority,
            "schema_version": PREFERENCE_SCHEMA_VERSION,
        }
        payload = {
            "node_type": "PREFERENCE",
            "title": f"偏好：{key}",
            "content": f"{key} = {canonical}",
            "confidence": confidence,
            "evidence_ids": evidence,
            "tags": ["preference"],
            "meta": {"preference": preference_meta},
        }
        assert self.structure is not None
        return self.structure.propose_structure("CREATE_NODE", payload, proposed_by=proposed_by)

    def propose_preference_revision(self, node_id_or_key: str, new_value: Any,
                                    evidence_ids: list[str], proposed_by: str,
                                    reason: str) -> str:
        """针对当前唯一准入偏好节点创建 REVISE_NODE 提议（旧版本保留在 revision history）。"""
        self._ensure_writable()
        if not isinstance(node_id_or_key, str) or not node_id_or_key.strip():
            raise PreferenceValidationError("invalid_target", "node_id_or_key 必须是非空字符串")
        canonical_new = validate_preference_value(new_value)
        evidence_new = _validate_evidence_ids(evidence_ids)
        proposed_by = _validate_actor(proposed_by, "proposed_by")
        if not isinstance(reason, str) or not reason.strip():
            raise PreferenceValidationError("invalid_reason", "修订必须提供非空 reason")
        reason = reason.strip()

        with self.db.cursor() as conn:
            self._check_evidence(conn, evidence_new)
            node = self.repo.get_node(node_id_or_key, conn=conn)
            if node is None:
                if node_id_or_key.startswith("kn_"):
                    raise PreferenceError("PREFERENCE_NOT_FOUND", f"偏好节点不存在: {node_id_or_key}",
                                          reason="node_not_found")
                key = validate_preference_key(node_id_or_key)
                matching = self._matching_nodes(conn, key, "global")
                admitted = [n for n in matching if n.status in ADMITTED_STATUSES]
                if not admitted:
                    if matching:
                        raise PreferenceError("PREFERENCE_NOT_ADMITTED",
                                              f"偏好 {key} 没有已准入节点，不能修订",
                                              reason="not_admitted")
                    raise PreferenceError("PREFERENCE_NOT_FOUND", f"偏好不存在: {key}",
                                          reason="not_found")
                if len(admitted) > 1:
                    raise PreferenceError(
                        "PREFERENCE_CONFLICT_REQUIRES_NODE_ID",
                        f"偏好 {key} 存在多个准入节点，必须显式指定 node_id 修订",
                        reason="conflict_multiple_nodes",
                    )
                node = admitted[0]
            if node.node_type != "PREFERENCE":
                raise PreferenceValidationError("not_preference_node", f"节点不是偏好: {node.id}")
            old_pref = self._node_pref(node)
            if old_pref is None:
                raise PreferenceValidationError("invalid_preference_meta",
                                                f"节点缺少合法 meta.preference: {node.id}")
            validate_preference_key(old_pref["key"])
            validate_preference_scope(old_pref["scope"])
            validate_preference_priority(old_pref["priority"])
            if node.status not in ADMITTED_STATUSES:
                raise PreferenceError("PREFERENCE_NOT_ADMITTED",
                                      f"只在准入状态可修订当前偏好（当前 {node.status}）",
                                      reason="not_admitted")
            if _canonical_or_empty(old_pref["value"]) == canonical_new:
                raise PreferenceValidationError("preference_no_change",
                                                "新值与当前规范值相同，无需修订")
            for other in self._matching_nodes(conn, old_pref["key"], old_pref["scope"]):
                if other.id == node.id or other.status not in ADMITTED_STATUSES:
                    continue
                other_pref = self._node_pref(other)
                if other_pref is not None and _canonical_or_empty(other_pref["value"]) == canonical_new:
                    raise PreferenceValidationError(
                        "duplicate_preference",
                        f"另一准入节点 {other.id} 已具有相同规范值",
                    )

        merged_evidence = list(dict.fromkeys(list(node.evidence_ids) + evidence_new))
        merged_meta = dict(node.meta)
        merged_meta["preference"] = {
            "key": old_pref["key"], "value": new_value, "scope": old_pref["scope"],
            "priority": old_pref["priority"], "schema_version": old_pref["schema_version"],
        }
        payload = {
            "node_id": node.id,
            "changes": {
                "content": f"{old_pref['key']} = {canonical_new}",
                "meta": merged_meta,
                "evidence_ids": merged_evidence,
            },
            "evidence_ids": evidence_new,
            "reason": reason,
        }
        assert self.structure is not None
        return self.structure.propose_structure("REVISE_NODE", payload, proposed_by=proposed_by)

    # ---------- 审批 / 拒绝 ----------
    def approve_preference_proposal(self, proposal_id: str, approver: str,
                                    idempotency_key: str,
                                    expected_version: int | None = None) -> dict[str, Any]:
        """人工批准偏好提议；委托 A2 原子引擎，失败完整回滚并如实返回节点状态。"""
        self._ensure_writable()
        _validate_approver(approver)
        with self.db.cursor() as conn:
            p, info = self._proposal_info_or_error(proposal_id, conn)
        assert self.structure is not None
        result = self.structure.apply_proposal_once(
            proposal_id, approver, idempotency_key, decision="APPROVE",
            expected_version=expected_version,
        )
        enriched = dict(result)
        enriched["preference_key"] = info["preference"]["key"]
        enriched["preference_value"] = info["preference"]["value"]
        enriched["preference_scope"] = info["preference"]["scope"]
        if isinstance(enriched.get("node_status"), str):
            enriched["admitted"] = enriched["node_status"] in ADMITTED_STATUSES
        return enriched

    def reject_preference_proposal(self, proposal_id: str, approver: str, reason: str,
                                   idempotency_key: str) -> dict[str, Any]:
        """人工拒绝偏好提议；同 A2 原子拒绝，零节点变更。"""
        self._ensure_writable()
        _validate_approver(approver)
        if not isinstance(reason, str) or not reason.strip():
            raise PreferenceValidationError("invalid_reason", "拒绝必须提供非空 reason")
        with self.db.cursor() as conn:
            _p, info = self._proposal_info_or_error(proposal_id, conn)
        assert self.structure is not None
        result = self.structure.apply_proposal_once(
            proposal_id, approver, idempotency_key, decision="REJECT", reason=reason.strip(),
        )
        enriched = dict(result)
        enriched["preference_key"] = info["preference"]["key"]
        enriched["preference_value"] = info["preference"]["value"]
        return enriched

    # ---------- 节点治理（修订后重新校验 / 撤回） ----------
    def validate_preference(self, node_id: str, actor: str = "user") -> ValidationReport:
        """对偏好节点执行既有校验晋级链（REVISED/CANDIDATE → VALIDATED 仅在通过时）。"""
        self._ensure_writable()
        actor = _validate_actor(actor, "actor")
        assert self.nodes is not None
        with self.db.cursor() as conn:
            node = self.repo.get_node(node_id, conn=conn)
            if node is None:
                raise PreferenceError("PREFERENCE_NOT_FOUND", f"偏好节点不存在: {node_id}",
                                      reason="node_not_found")
            if node.node_type != "PREFERENCE" or self._node_pref(node) is None:
                raise PreferenceValidationError("not_preference_node", f"节点不是有效偏好: {node_id}")
        return self.nodes.validate(node_id, actor=actor)

    def deprecate_preference(self, node_id: str, actor: str, reason: str) -> dict[str, Any]:
        """软删除当前偏好（保留历史），必须人类 actor + reason。"""
        self._ensure_writable()
        _validate_approver(actor)
        if not isinstance(reason, str) or not reason.strip():
            raise PreferenceValidationError("invalid_reason", "撤回必须提供非空 reason")
        assert self.nodes is not None
        with self.db.cursor() as conn:
            node = self.repo.get_node(node_id, conn=conn)
            if node is None:
                raise PreferenceError("PREFERENCE_NOT_FOUND", f"偏好节点不存在: {node_id}",
                                      reason="node_not_found")
            if node.node_type != "PREFERENCE" or self._node_pref(node) is None:
                raise PreferenceValidationError("not_preference_node", f"节点不是有效偏好: {node_id}")
        updated = self.nodes.deprecate(node_id, reason=reason.strip(), actor=actor)
        return updated.to_dict()

    # ---------- 只读查询 ----------
    def get_current_preference(self, key: str, scope: str = "global") -> PreferenceResolution:
        key = validate_preference_key(key)
        scope = validate_preference_scope(scope)
        with self.db.cursor() as conn:
            nodes = self._matching_nodes(conn, key, scope)
            admitted = [n for n in nodes if n.status in ADMITTED_STATUSES]
            by_value: dict[str, list[Any]] = {}
            for node in admitted:
                pref = self._node_pref(node)
                assert pref is not None
                canon = _canonical_or_empty(pref["value"])
                if canon == "":
                    continue
                by_value.setdefault(canon, []).append(node)

            if len(by_value) > 1:
                candidates = tuple(sorted(
                    (self._candidate(conn, n, self._node_pref(n)) for n in admitted),
                    key=lambda c: (c.node_id,),
                ))
                return PreferenceResolution(
                    state="CONFLICT", key=key, scope=scope, candidates=candidates,
                    reason="different_values",
                )

            if len(by_value) == 1:
                group = sorted(next(iter(by_value.values())), key=lambda n: n.id)
                contradictions = self._active_contradictions(conn, group)
                if contradictions:
                    candidates = tuple(self._candidate(conn, n, self._node_pref(n)) for n in group)
                    return PreferenceResolution(
                        state="CONFLICT", key=key, scope=scope, candidates=candidates,
                        conflicts=tuple(contradictions), reason="explicit_contradiction",
                    )
                primary = group[0]
                pref = self._node_pref(primary)
                assert pref is not None
                return PreferenceResolution(
                    state="RESOLVED", key=key, scope=scope, value=pref["value"],
                    canonical_value=_canonical_or_empty(pref["value"]),
                    node_id=primary.id, version=primary.version, priority=pref["priority"],
                    evidence=self._evidence_refs(conn, list(primary.evidence_ids)),
                    duplicate_node_ids=tuple(n.id for n in group[1:]),
                )

            inactive = [n for n in nodes if n.status != "DEPRECATED"]
            pending_ids = self._pending_preference_proposals(conn, key, scope)
            if pending_ids or inactive:
                candidates = tuple(sorted(
                    (self._candidate(conn, n, self._node_pref(n)) for n in inactive),
                    key=lambda c: (c.node_id,),
                ))
                reason = "pending_proposal" if pending_ids else "not_admitted"
                return PreferenceResolution(
                    state="NOT_ADMITTED", key=key, scope=scope, candidates=candidates,
                    pending_proposal_ids=tuple(pending_ids), reason=reason,
                )
            return PreferenceResolution(state="NOT_FOUND", key=key, scope=scope, reason="not_found")

    def list_preferences(self, include_history: bool = False) -> list[PreferenceView]:
        with self.db.cursor() as conn:
            views: list[PreferenceView] = []
            for node in self.repo.find_nodes(node_type="PREFERENCE", conn=conn):
                pref = self._node_pref(node)
                if pref is None:
                    continue
                if not include_history and node.status not in ADMITTED_STATUSES:
                    continue
                views.append(self._view(conn, node, pref))
        # priority 仅用于展示排序，不用于冲突裁决。
        views.sort(key=lambda v: (-v.priority, v.key, v.node_id))
        return views

    def list_preference_proposals(self, status: str | None = "PENDING") -> list[PreferenceProposal]:
        if status is not None and status not in _PROPOSAL_STATUSES:
            raise PreferenceValidationError("invalid_status", "status 必须是 PENDING/APPLIED/REJECTED")
        sql = "SELECT * FROM knowledge_proposals"
        params: tuple[Any, ...] = ()
        if status is not None:
            sql += " WHERE status=?"
            params = (status,)
        sql += " ORDER BY created_at, id"
        out: list[PreferenceProposal] = []
        with self.db.cursor() as conn:
            rows = conn.execute(sql, params).fetchall()
        for row in rows:
            try:
                payload = json.loads(row["payload"])
            except (TypeError, ValueError):
                continue
            info = _preference_proposal_info(row["kind"], payload)
            if info is None:
                continue
            pref = info["preference"]
            out.append(PreferenceProposal(
                proposal_id=row["id"], kind=row["kind"], status=row["status"],
                proposed_by=row["proposed_by"], key=pref["key"], value=pref["value"],
                canonical_value=_canonical_or_empty(pref["value"]), scope=pref["scope"],
                priority=pref["priority"], node_id=info.get("node_id", ""),
                created_at=row["created_at"], decision=row["decision"],
                decided_by=row["decided_by"], decided_at=row["decided_at"],
                idempotency_key=row["idempotency_key"],
            ))
        return out
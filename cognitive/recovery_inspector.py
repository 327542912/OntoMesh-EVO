"""M6-D3-F1：只读 RecoveryInspector 第一阶段实现。

设计边界（见 M6-D3-F1_RecoveryInspector设计_v0.2.md）：
- 只以 ``Database(path, readonly=True)`` 打开独立 ``mode=ro`` 连接，单次检查在
  BEGIN → 只读 SELECT/PRAGMA → ROLLBACK 的单一快照内完成；
- 不迁移、不建表、不写审计、不修复、不重放、不消费授权、不调用任何工具 handler
  或写管理器；
- 状态分类与证据关联只基于持久化数据库行；无法观测的历史保持 UNVERIFIABLE，
  不降级为 CLEAN_VERIFIED；
- 所有建议都是人工提示，固定 ``automatic=false``、``executed_by_inspector=false``。
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audit.audit_port import AuditTimestampError, parse_utc_timestamp
from core.types import NodeStatus
from memory.database import Database

REPORT_VERSION = "1"
VALID_NODE_STATUSES = frozenset(s.value for s in NodeStatus)
A2_PROPOSAL_COLUMNS = (
    "decision", "decided_by", "decided_at", "execution_id",
    "idempotency_key", "request_fingerprint", "result_json",
)
IMPLEMENTED_DOMAINS = ("proposal", "tool", "knowledge")
UNIMPLEMENTED_DOMAINS = ("session", "task", "preference")
TOOL_EVENT_TYPES = ("NODE_DEPRECATED", "TOOL_EXECUTION_NOOP")
REPLAY_READY_ASSESSMENT = {
    "inspector_replayed": False,
    "expected_exact_retry_outcome": "REPLAYED",
    "requires_original_binding": True,
    "replay_blocked": False,
}
REPLAY_BLOCKED_ASSESSMENT = {
    "inspector_replayed": False,
    "expected_exact_retry_outcome": None,
    "requires_original_binding": True,
    "replay_blocked": True,
}


class RecoveryError(RuntimeError):
    """RecoveryInspector 错误基类。"""

    code = "RECOVERY_ERROR"

    def __init__(self, message: str, *, code: str | None = None):
        super().__init__(message)
        if code:
            self.code = code


class RecoveryValidationError(RecoveryError, ValueError):
    code = "RECOVERY_INVALID_ARGUMENT"


class UnsupportedRecoveryScopeError(RecoveryError):
    code = "SCOPE_NOT_IMPLEMENTED"


class RecoveryTargetNotFoundError(RecoveryError):
    code = "RECOVERY_TARGET_NOT_FOUND"


class RecoveryReadError(RecoveryError):
    code = "RECOVERY_READ_FAILED"


@dataclass(frozen=True)
class RecommendedAction:
    action: str = "NONE"
    automatic: bool = False
    executed_by_inspector: bool = False

    def to_dict(self) -> dict[str, Any]:
        # 三个字段固定；自动/代执行永远不允许被构造为 True。
        return {
            "action": self.action,
            "automatic": False,
            "executed_by_inspector": False,
        }


@dataclass(frozen=True)
class RecoveryLimitation:
    code: str
    domain: str
    scope: str
    explanation: str
    evidence_refs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "domain": self.domain,
            "scope": self.scope,
            "explanation": self.explanation,
            "evidence_refs": copy.deepcopy(self.evidence_refs),
        }


@dataclass(frozen=True)
class RecoveryFinding:
    finding_id: str
    domain: str
    target_type: str
    target_id: str
    classification: str
    severity: str
    execution_semantics: str
    coverage: str
    requires_user_action: bool
    recommended_action: RecommendedAction
    evidence_refs: dict[str, Any] = field(default_factory=dict)
    raw_evidence_refs: tuple[dict[str, Any], ...] = ()
    failure_evidence: dict[str, Any] | None = None
    replay_assessment: dict[str, Any] | None = None
    explanation: str = ""
    limit_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "domain": self.domain,
            "target_type": self.target_type,
            "target_id": self.target_id,
            "classification": self.classification,
            "severity": self.severity,
            "execution_semantics": self.execution_semantics,
            "coverage": self.coverage,
            "requires_user_action": self.requires_user_action,
            "recommended_action": self.recommended_action.to_dict(),
            "evidence_refs": copy.deepcopy(self.evidence_refs),
            "raw_evidence_refs": [copy.deepcopy(r) for r in self.raw_evidence_refs],
            "failure_evidence": copy.deepcopy(self.failure_evidence),
            "replay_assessment": copy.deepcopy(self.replay_assessment),
            "explanation": self.explanation,
            "limit_reason": self.limit_reason,
        }


@dataclass(frozen=True)
class RecoveryReport:
    report_version: str
    generated_at: str
    scope: str
    read_only: bool
    database_schema_version: int
    status: str
    coverage: str
    findings: tuple[RecoveryFinding, ...]
    summary: dict[str, int]
    limitations: tuple[RecoveryLimitation, ...]
    recommended_action: RecommendedAction
    source_observation: dict[str, Any]
    snapshot_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_version": self.report_version,
            "generated_at": self.generated_at,
            "scope": self.scope,
            "read_only": bool(self.read_only),
            "database_schema_version": self.database_schema_version,
            "status": self.status,
            "coverage": self.coverage,
            "findings": [f.to_dict() for f in self.findings],
            "summary": dict(self.summary),
            "limitations": [l.to_dict() for l in self.limitations],
            "recommended_action": self.recommended_action.to_dict(),
            "source_observation": copy.deepcopy(self.source_observation),
            "snapshot_digest": self.snapshot_digest,
        }


# ---------------- 内部工具 ----------------
def _sha256_text(value: Any) -> str:
    if isinstance(value, bytes):
        data = value
    elif isinstance(value, str):
        data = value.encode("utf-8")
    else:
        data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _authorization_ref(nonce: str) -> str:
    return "authref:" + _sha256_text(nonce)[:12]


def _parse_json_object(value: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(value, str):
        return None, "NOT_TEXT"
    try:
        parsed = json.loads(value)
    except Exception as exc:  # noqa: BLE001 - 坏 JSON 必须转换为可报告证据
        return None, f"JSON_PARSE_ERROR:{type(exc).__name__}"
    if not isinstance(parsed, dict):
        return None, "NOT_JSON_OBJECT"
    return parsed, None


def _parse_ts(value: Any) -> datetime | None:
    try:
        return parse_utc_timestamp(value)
    except (AuditTimestampError, TypeError, ValueError):
        return None


def _is_human_actor(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if any(ch.isspace() for ch in text):
        return False
    return text == "user" or (text.startswith("user:") and bool(text[5:]))


def _is_valid_issuer(value: Any, risk: Any) -> bool:
    if _is_human_actor(value):
        return True
    if risk == "MEDIUM" and isinstance(value, str):
        text = value.strip()
        return (not any(ch.isspace() for ch in text)
                and text.startswith("confirmation:") and bool(text[len("confirmation:"):]))
    return False


def _is_executor(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if any(ch.isspace() for ch in text):
        return False
    return text == "assistant" or _is_human_actor(text)


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _int_not_bool(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _raw_ref(table: str, row: dict[str, Any], field: str, *, parse_error: str | None = None,
             **identity: Any) -> dict[str, Any]:
    ref: dict[str, Any] = {
        "table": table,
        "rowid": row.get("__rowid"),
        "field": field,
        "value_sha256": _sha256_text(row.get(field)),
    }
    for key, value in identity.items():
        if value is not None:
            ref[key] = value
    if parse_error:
        ref["parse_error"] = parse_error
    return ref


def _dedupe_refs(refs: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for ref in refs:
        key = json.dumps(ref, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(ref)
    return tuple(out)


def _table_rows(conn: Any, table: str) -> list[dict[str, Any]]:
    rows = conn.execute(f"SELECT rowid AS __rowid, * FROM {table} ORDER BY rowid").fetchall()
    return [{k: row[k] for k in row.keys()} for row in rows]


def _table_columns(conn: Any, table: str) -> list[str]:
    return [r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


class _Snapshot:
    def __init__(self) -> None:
        self.schema_version = 0
        self.tables: set[str] = set()
        self.columns: dict[str, list[str]] = {}
        self.proposals: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self.revisions: list[dict[str, Any]] = []
        self.relations: list[dict[str, Any]] = []
        self.tool_authorizations: list[dict[str, Any]] = []
        self.digest = ""


class _Inspection:
    """单次检查的内存收集器；不持有数据库连接。"""

    def __init__(self, scope: str, now_dt: datetime, snapshot: _Snapshot):
        self.scope = scope
        self.now_dt = now_dt
        self.snapshot = snapshot
        self.findings: list[RecoveryFinding] = []
        self.limitations: list[RecoveryLimitation] = []
        self._limitation_keys: set[tuple[str, str, str, str]] = set()
        self._coverage_rank = {"FULL": 0, "PARTIAL": 1, "UNVERIFIABLE": 2}
        self.coverage = "FULL"
        self.summary: dict[str, int] = {
            "proposals_checked": 0,
            "pending": 0,
            "applied_verified": 0,
            "rejected_verified": 0,
            "apply_failed_recorded": 0,
            "pending_unverifiable_history": 0,
            "proposal_inconsistent": 0,
            "legacy_proposals_unverifiable": 0,
            "legacy_inconsistent": 0,
            "tools_checked": 0,
            "authorizations_issued": 0,
            "authorizations_expired": 0,
            "authorizations_cancelled": 0,
            "consumed_state_changed": 0,
            "consumed_noop": 0,
            "consumed_mismatch": 0,
            "orphan_execution_evidence": 0,
            "replay_ready_consumed": 0,
            "legacy_tool_events_unlinked": 0,
        }

    def merge_coverage(self, value: str) -> None:
        if value not in self._coverage_rank:
            raise RecoveryValidationError(f"未知 coverage: {value!r}")
        if self._coverage_rank[value] > self._coverage_rank[self.coverage]:
            self.coverage = value

    def add_limitation(self, code: str, *, domain: str, explanation: str,
                       evidence_refs: dict[str, Any] | None = None,
                       coverage: str | None = None, scope: str | None = None) -> None:
        lim_scope = scope or self.scope
        key = (code, domain, lim_scope, explanation)
        if key in self._limitation_keys:
            return
        self._limitation_keys.add(key)
        self.limitations.append(RecoveryLimitation(
            code=code, domain=domain, scope=lim_scope, explanation=explanation,
            evidence_refs=copy.deepcopy(evidence_refs or {}),
        ))
        if coverage:
            self.merge_coverage(coverage)

    def add_finding(self, *, domain: str, target_type: str, target_id: str,
                    classification: str, severity: str, execution_semantics: str,
                    coverage: str, action: str, evidence_refs: dict[str, Any],
                    raw_evidence_refs: list[dict[str, Any]] | None = None,
                    failure_evidence: dict[str, Any] | None = None,
                    replay_assessment: dict[str, Any] | None = None,
                    explanation: str = "", limit_reason: str = "") -> RecoveryFinding:
        raw_refs = _dedupe_refs(list(raw_evidence_refs or []))
        requires = action != "NONE"
        recommendation = RecommendedAction(action=action, automatic=False, executed_by_inspector=False)
        clean_evidence = copy.deepcopy(evidence_refs)
        identity_payload = {
            "domain": domain,
            "target_type": target_type,
            "target_id": target_id,
            "classification": classification,
            "limit_reason": limit_reason,
            "evidence_refs": clean_evidence,
            "raw_evidence_refs": list(raw_refs),
        }
        finding_id = "rfi_" + _sha256_text(identity_payload)[:12]
        finding = RecoveryFinding(
            finding_id=finding_id,
            domain=domain,
            target_type=target_type,
            target_id=target_id,
            classification=classification,
            severity=severity,
            execution_semantics=execution_semantics,
            coverage=coverage,
            requires_user_action=requires,
            recommended_action=recommendation,
            evidence_refs=clean_evidence,
            raw_evidence_refs=raw_refs,
            failure_evidence=copy.deepcopy(failure_evidence),
            replay_assessment=copy.deepcopy(replay_assessment),
            explanation=explanation,
            limit_reason=limit_reason,
        )
        self.findings.append(finding)
        self.merge_coverage(coverage)
        return finding


# ---------------- RecoveryInspector ----------------
class RecoveryInspector:
    """只读恢复检查器：只检查 proposal/tool/knowledge 三个 F1 已实现域。"""

    def __init__(self, db_or_path: Database | str | Path):
        if isinstance(db_or_path, Database):
            self.path = Path(db_or_path.path)
        elif isinstance(db_or_path, (str, Path)):
            self.path = Path(db_or_path)
        else:
            raise RecoveryValidationError("RecoveryInspector 只接受 Database 或数据库路径")
        # 永远重新打开独立 mode=ro 连接；不复用传入的 Database 写连接。
        self._read_db = Database(self.path, readonly=True)

    # ---- 参数校验 ----
    @staticmethod
    def _normalize_scope(scope: Any) -> tuple[str, str | None, str | None]:
        if scope is None:
            scope = "all"
        if not isinstance(scope, str) or not scope.strip():
            raise RecoveryValidationError("scope 必须是非空字符串")
        text = scope.strip()
        if text in ("all", "knowledge"):
            return text, None, None
        if text.startswith("proposal:"):
            target = text[len("proposal:"):]
            if not target.strip():
                raise RecoveryValidationError("proposal scope 必须包含 proposal id")
            return text, "proposal", target
        if text.startswith("tool:"):
            target = text[len("tool:"):]
            if not target.strip():
                raise RecoveryValidationError("tool scope 必须包含 nonce 或 execution_id")
            return text, "tool", target
        # 已明确未实现的域以及未知域都显式报不支持，绝不静默按 all/knowledge 处理。
        raise UnsupportedRecoveryScopeError(f"scope 未实现: {scope}", code="SCOPE_NOT_IMPLEMENTED")

    @staticmethod
    def _normalize_now(now: datetime | str | None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        if isinstance(now, datetime):
            if now.tzinfo is None or now.utcoffset() is None:
                raise RecoveryValidationError("now 必须是带时区的 datetime")
            return now.astimezone(timezone.utc)
        if isinstance(now, str):
            try:
                return parse_utc_timestamp(now)
            except (AuditTimestampError, TypeError, ValueError) as exc:
                raise RecoveryValidationError(f"now 非法或缺少时区: {now!r}") from exc
        raise RecoveryValidationError("now 必须是带时区 datetime、UTC ISO 字符串或 None")

    # ---- 只读访问与快照 ----
    def _file_observation(self) -> dict[str, Any]:
        def one(path: Path) -> dict[str, Any]:
            try:
                exists = path.exists()
                if not exists:
                    return {"exists": False, "size": None, "sha256": None}
                size = path.stat().st_size
                data = path.read_bytes()
                return {"exists": True, "size": size, "sha256": hashlib.sha256(data).hexdigest()}
            except OSError as exc:
                return {"exists": None, "size": None, "sha256": None,
                        "error": f"{type(exc).__name__}:{exc.strerror or exc}"}

        wal = Path(str(self.path) + "-wal")
        return {
            "db": one(self.path),
            "wal": one(wal),
        }

    def _read_snapshot(self) -> tuple[_Snapshot, dict[str, Any]]:
        before = self._file_observation()
        snap = _Snapshot()
        data_version_before: int | None = None
        data_version_after: int | None = None
        try:
            with self._read_db.cursor() as conn:
                # 连接已由 Database(mode=ro) 建立；不再执行任何写 PRAGMA/DDL/DML。
                row = conn.execute("PRAGMA data_version").fetchone()
                data_version_before = int(row[0]) if row is not None else None
                conn.execute("BEGIN")
                try:
                    snap.schema_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                    table_rows = conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                    ).fetchall()
                    snap.tables = {str(r["name"]) for r in table_rows}
                    for table in (
                        "knowledge_proposals", "knowledge_events", "knowledge_nodes",
                        "knowledge_node_revisions", "knowledge_relations", "tool_authorizations",
                    ):
                        if table in snap.tables:
                            snap.columns[table] = _table_columns(conn, table)
                    if "knowledge_proposals" in snap.tables:
                        snap.proposals = _table_rows(conn, "knowledge_proposals")
                    if "knowledge_events" in snap.tables:
                        snap.events = _table_rows(conn, "knowledge_events")
                    if "knowledge_nodes" in snap.tables:
                        snap.nodes = _table_rows(conn, "knowledge_nodes")
                    if "knowledge_node_revisions" in snap.tables:
                        snap.revisions = _table_rows(conn, "knowledge_node_revisions")
                    if "knowledge_relations" in snap.tables:
                        snap.relations = _table_rows(conn, "knowledge_relations")
                    if "tool_authorizations" in snap.tables:
                        snap.tool_authorizations = _table_rows(conn, "tool_authorizations")
                    snap.digest = self._compute_snapshot_digest(snap)
                finally:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                row = conn.execute("PRAGMA data_version").fetchone()
                data_version_after = int(row[0]) if row is not None else None
        except RecoveryError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RecoveryReadError(f"只读检查失败: {type(exc).__name__}: {exc}",
                                    code="RECOVERY_READ_FAILED") from exc
        after = self._file_observation()
        db_changed = before["db"].get("sha256") != after["db"].get("sha256")
        wal_changed = before["wal"].get("sha256") != after["wal"].get("sha256")
        any_changed = db_changed or wal_changed
        data_version_changed = (
            data_version_before is not None and data_version_after is not None
            and data_version_before != data_version_after
        )
        concurrent_observed = bool(data_version_changed)
        if not any_changed and not data_version_changed:
            attribution = "NO_CHANGE"
        elif data_version_changed:
            attribution = "EXTERNAL_OR_CONCURRENT_WRITE"
        elif any_changed:
            attribution = "UNKNOWN"
        else:
            attribution = "NO_CHANGE"
        observation = {
            "database_path": str(self.path),
            "db_exists_before": before["db"].get("exists"),
            "db_exists_after": after["db"].get("exists"),
            "db_size_before": before["db"].get("size"),
            "db_size_after": after["db"].get("size"),
            "db_sha256_before": before["db"].get("sha256"),
            "db_sha256_after": after["db"].get("sha256"),
            "wal_exists_before": before["wal"].get("exists"),
            "wal_exists_after": after["wal"].get("exists"),
            "wal_size_before": before["wal"].get("size"),
            "wal_size_after": after["wal"].get("size"),
            "wal_sha256_before": before["wal"].get("sha256"),
            "wal_sha256_after": after["wal"].get("sha256"),
            "data_version_before": data_version_before,
            "data_version_after": data_version_after,
            "concurrent_write_observed": concurrent_observed,
            "hash_change_attribution": attribution,
        }
        return snap, observation

    @staticmethod
    def _compute_snapshot_digest(snap: _Snapshot) -> str:
        canonical = {
            "schema_version": snap.schema_version,
            "tables": sorted(snap.tables & {
                "knowledge_proposals", "knowledge_events", "knowledge_nodes",
                "knowledge_node_revisions", "knowledge_relations", "tool_authorizations",
            }),
            "columns": {
                table: sorted(cols) for table, cols in sorted(snap.columns.items())
            },
            "knowledge_proposals": snap.proposals,
            "knowledge_events": snap.events,
            "knowledge_nodes": snap.nodes,
            "knowledge_node_revisions": snap.revisions,
            "knowledge_relations": snap.relations,
            "tool_authorizations": snap.tool_authorizations,
        }
        return hashlib.sha256(
            json.dumps(canonical, ensure_ascii=False, sort_keys=True, default=str,
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    # ---- 主入口 ----
    def inspect(self, scope: str = "all", now: datetime | str | None = None) -> RecoveryReport:
        normalized_scope, target_kind, target_key = self._normalize_scope(scope)
        now_dt = self._normalize_now(now)
        if not self.path.exists():
            raise RecoveryReadError(f"数据库文件不存在: {self.path}", code="RECOVERY_READ_FAILED")

        snapshot, observation = self._read_snapshot()
        # 如果 scope 使用 nonce，报告 scope 也只显示不可逆 authorization_ref。
        report_scope = normalized_scope
        if target_kind == "tool" and target_key is not None:
            for auth_row in snapshot.tool_authorizations:
                if auth_row.get("nonce") == target_key:
                    report_scope = f"tool:{_authorization_ref(target_key)}"
                    break
        insp = _Inspection(report_scope, now_dt, snapshot)

        # 范围级的固定限制：未实现域显式显示为未覆盖；F1 不把 scope=all 冒充全系统。
        if normalized_scope == "all":
            for domain in UNIMPLEMENTED_DOMAINS:
                insp.add_limitation(
                    "DOMAIN_NOT_IMPLEMENTED", domain=domain,
                    explanation=(
                        f"M6-D3-F1 仅实现 proposal/tool/knowledge 域；{domain} 域未检查，"
                        "不能将报告解读为全系统清洁。"
                    ),
                    evidence_refs={"implemented_domains": list(IMPLEMENTED_DOMAINS)},
                )

        wants_proposal = normalized_scope == "all" or target_kind == "proposal"
        wants_tool = normalized_scope == "all" or target_kind == "tool"
        wants_knowledge = normalized_scope in ("all", "knowledge")

        # 预解析事件与基础索引（同一快照）。
        events: list[dict[str, Any]] = []
        for row in snapshot.events:
            payload, parse_err = _parse_json_object(row.get("payload"))
            events.append({
                "row": row, "id": row.get("id"), "event_type": row.get("event_type"),
                "actor": row.get("actor"), "target_type": row.get("target_type"),
                "target_id": row.get("target_id"), "created_at": row.get("created_at"),
                "payload": payload, "parse_error": parse_err,
            })

        nodes_by_id = {row.get("id"): row for row in snapshot.nodes}
        relations_by_id = {row.get("id"): row for row in snapshot.relations}
        revisions_by_node: dict[str, list[dict[str, Any]]] = {}
        for row in snapshot.revisions:
            revisions_by_node.setdefault(row.get("node_id"), []).append(row)
        proposal_id_set = {row.get("id") for row in snapshot.proposals}

        if wants_proposal:
            self._inspect_proposals(insp, snapshot, events, nodes_by_id, revisions_by_node,
                                     relations_by_id, target_id=target_key,
                                     proposal_id_set=proposal_id_set)
        if wants_tool:
            self._inspect_tools(insp, snapshot, events, nodes_by_id, revisions_by_node,
                                target_key=target_key)
        if wants_knowledge:
            self._inspect_knowledge(insp, snapshot, events, nodes_by_id,
                                    revisions_by_node=revisions_by_node,
                                    proposal_id_set=proposal_id_set)

        # 跨域事件负载损坏：至少记录 limitation，且知识域显式不 CLEAN。
        for ev in events:
            if ev["parse_error"]:
                insp.add_limitation(
                    "CORRUPT_EVENT_PAYLOAD", domain="knowledge",
                    explanation=f"事件 {ev['id']} 的 payload 无法解析为 JSON 对象；不能据此证明执行结果。",
                    evidence_refs={"event_id": ev["id"]},
                    coverage="UNVERIFIABLE",
                )

        if observation.get("concurrent_write_observed"):
            insp.add_limitation(
                "CONCURRENT_WRITE_OBSERVED", domain="system",
                explanation=(
                    "检查期间观测到 data_version 变化：外部或并发写入发生在只读快照之外，"
                    "不得归因为检查器写入污染；报告仍只代表单次只读快照。"
                ),
                evidence_refs={
                    "data_version_before": observation.get("data_version_before"),
                    "data_version_after": observation.get("data_version_after"),
                },
            )

        findings = tuple(sorted(
            insp.findings,
            key=lambda f: (f.domain, f.target_type, f.target_id, f.classification,
                           f.limit_reason, f.finding_id),
        ))
        limitations = tuple(sorted(
            insp.limitations,
            key=lambda l: (l.code, l.domain, l.scope, l.explanation),
        ))
        status = self._compute_status(findings, insp.coverage)
        report_action = self._aggregate_action(findings)
        return RecoveryReport(
            report_version=REPORT_VERSION,
            generated_at=now_dt.isoformat(),
            scope=report_scope,
            read_only=True,
            database_schema_version=snapshot.schema_version,
            status=status,
            coverage=insp.coverage,
            findings=findings,
            summary=dict(insp.summary),
            limitations=limitations,
            recommended_action=report_action,
            source_observation=observation,
            snapshot_digest=snapshot.digest,
        )

    @staticmethod
    def _compute_status(findings: tuple[RecoveryFinding, ...], coverage: str) -> str:
        if any(f.severity == "CONTRADICTION" for f in findings):
            return "ISSUES_FOUND"
        if coverage == "UNVERIFIABLE":
            return "UNVERIFIABLE"
        if coverage == "PARTIAL":
            return "PARTIAL"
        return "CLEAN_VERIFIED"

    @staticmethod
    def _aggregate_action(findings: tuple[RecoveryFinding, ...]) -> RecommendedAction:
        actions = {f.recommended_action.action for f in findings if f.recommended_action.action != "NONE"}
        if "MANUAL_REVIEW" in actions:
            action = "MANUAL_REVIEW"
        elif "INSPECT_DOMAIN_STATE" in actions:
            action = "INSPECT_DOMAIN_STATE"
        elif "RETRY_NEW_ATTEMPT" in actions:
            action = "RETRY_NEW_ATTEMPT"
        else:
            action = "NONE"
        return RecommendedAction(action=action, automatic=False, executed_by_inspector=False)

    # ---------------- 提议域 ----------------
    def _inspect_proposals(self, insp: _Inspection, snap: _Snapshot, events: list[dict[str, Any]],
                           nodes_by_id: dict[str, dict[str, Any]],
                           revisions_by_node: dict[str, list[dict[str, Any]]],
                           relations_by_id: dict[str, dict[str, Any]],
                           *, target_id: str | None,
                           proposal_id_set: set[str]) -> None:
        if "knowledge_proposals" not in snap.tables:
            insp.add_limitation(
                "TABLE_MISSING_KNOWLEDGE_PROPOSALS", domain="proposal",
                explanation="数据库缺少 knowledge_proposals 表，无法检查提议状态。",
                coverage="UNVERIFIABLE",
            )
            return
        cols = set(snap.columns.get("knowledge_proposals", []))
        has_a2 = set(A2_PROPOSAL_COLUMNS) <= cols
        if not has_a2:
            insp.add_limitation(
                "SCHEMA_PRE_A2", domain="proposal",
                explanation=(
                    "knowledge_proposals 缺少 A2 裁决元数据列；只能按 legacy 规则检查，"
                    "不能证明审批者、终态事件与实体之间的持久关联。"
                ),
                evidence_refs={"present_columns": sorted(cols)},
                coverage="UNVERIFIABLE",
            )
        if target_id is not None:
            selected = [r for r in snap.proposals if r.get("id") == target_id]
            if not selected:
                raise RecoveryTargetNotFoundError(
                    f"提议不存在: {target_id}", code="RECOVERY_TARGET_NOT_FOUND"
                )
        else:
            selected = list(snap.proposals)

        events_by_proposal: dict[str, list[dict[str, Any]]] = {}
        for ev in events:
            if ev["target_type"] == "proposal" and ev["target_id"] is not None:
                events_by_proposal.setdefault(str(ev["target_id"]), []).append(ev)

        # 反向索引：实体 meta.proposal_id 指向某个提议的证据。
        nodes_by_proposal: dict[str, list[tuple[dict[str, Any], dict[str, Any] | None, str | None]]] = {}
        for node in snap.nodes:
            meta, meta_err = _parse_json_object(node.get("meta"))
            if meta and isinstance(meta.get("proposal_id"), str) and meta.get("proposal_id"):
                nodes_by_proposal.setdefault(meta["proposal_id"], []).append((node, meta, meta_err))
        relations_by_proposal: dict[str, list[dict[str, Any]]] = {}
        for rel in snap.relations:
            meta, _ = _parse_json_object(rel.get("meta"))
            if meta and isinstance(meta.get("proposal_id"), str) and meta.get("proposal_id"):
                relations_by_proposal.setdefault(meta["proposal_id"], []).append(rel)

        for prop in selected:
            insp.summary["proposals_checked"] += 1
            self._inspect_one_proposal(
                insp, prop, has_a2, events_by_proposal.get(str(prop.get("id")), []),
                nodes_by_id, revisions_by_node, relations_by_id,
                nodes_by_proposal.get(str(prop.get("id")), []),
                relations_by_proposal.get(str(prop.get("id")), []),
            )

    def _inspect_one_proposal(self, insp: _Inspection, prop: dict[str, Any], has_a2: bool,
                              proposal_events: list[dict[str, Any]],
                              nodes_by_id: dict[str, dict[str, Any]],
                              revisions_by_node: dict[str, list[dict[str, Any]]],
                              relations_by_id: dict[str, dict[str, Any]],
                              linked_nodes: list[tuple[dict[str, Any], dict[str, Any] | None, str | None]],
                              linked_relations: list[dict[str, Any]]) -> None:
        pid = str(prop.get("id"))
        status = str(prop.get("status") or "")
        kind = str(prop.get("kind") or "")
        proposed_by = str(prop.get("proposed_by") or "")
        row_refs = [
            _raw_ref("knowledge_proposals", prop, "id", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "status", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "payload", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "result_json", proposal_id=pid),
        ]
        evidence_base: dict[str, Any] = {"proposal_id": pid, "kind": kind, "status": status}

        payload_obj, payload_err = _parse_json_object(prop.get("payload"))
        if payload_err:
            insp.add_limitation(
                "CORRUPT_PROPOSAL_PAYLOAD", domain="proposal",
                explanation=f"提议 {pid} 的 payload 无法解析为 JSON 对象。",
                evidence_refs={"proposal_id": pid},
                coverage="UNVERIFIABLE",
            )
            classification = "LEGACY_UNVERIFIABLE" if not has_a2 else "PROPOSAL_STATE_INCONSISTENT"
            if classification == "LEGACY_UNVERIFIABLE":
                insp.summary["legacy_proposals_unverifiable"] += 1
            else:
                insp.summary["proposal_inconsistent"] += 1
            insp.add_finding(
                domain="proposal", target_type="proposal", target_id=pid,
                classification=classification, severity="UNVERIFIABLE" if classification == "LEGACY_UNVERIFIABLE" else "CONTRADICTION",
                execution_semantics="UNVERIFIABLE" if classification == "LEGACY_UNVERIFIABLE" else "AUTHORIZATION_STATE_MISMATCH",
                coverage="UNVERIFIABLE", action="MANUAL_REVIEW",
                evidence_refs={**evidence_base, "parse_error": payload_err},
                raw_evidence_refs=[*row_refs, _raw_ref("knowledge_proposals", prop, "payload", proposal_id=pid, parse_error=payload_err)],
                explanation="提议 payload 损坏，无法确定其目标与实体关联，需人工核对。",
                limit_reason="CORRUPT_PROPOSAL_PAYLOAD",
            )
            return

        result_raw = prop.get("result_json", "{}")
        result_obj, result_err = _parse_json_object(result_raw if result_raw is not None else "{}")
        if result_err:
            insp.add_limitation(
                "CORRUPT_RESULT_JSON", domain="proposal",
                explanation=f"提议 {pid} 的 result_json 无法解析为 JSON 对象。",
                evidence_refs={"proposal_id": pid},
                coverage="UNVERIFIABLE",
            )
            has_meta = any(str(prop.get(c, "") or "").strip() not in ("", "{}") for c in A2_PROPOSAL_COLUMNS)
            classification = "PROPOSAL_STATE_INCONSISTENT" if has_a2 and has_meta else "LEGACY_UNVERIFIABLE"
            if classification == "LEGACY_UNVERIFIABLE":
                insp.summary["legacy_proposals_unverifiable"] += 1
            else:
                insp.summary["proposal_inconsistent"] += 1
            insp.add_finding(
                domain="proposal", target_type="proposal", target_id=pid,
                classification=classification,
                severity="CONTRADICTION" if classification == "PROPOSAL_STATE_INCONSISTENT" else "UNVERIFIABLE",
                execution_semantics="AUTHORIZATION_STATE_MISMATCH" if classification == "PROPOSAL_STATE_INCONSISTENT" else "UNVERIFIABLE",
                coverage="UNVERIFIABLE", action="MANUAL_REVIEW",
                evidence_refs={**evidence_base, "parse_error": result_err},
                raw_evidence_refs=[*row_refs, _raw_ref("knowledge_proposals", prop, "result_json", proposal_id=pid, parse_error=result_err)],
                explanation="提议 result_json 损坏，不能证明实体结果与审批终态一致。",
                limit_reason="CORRUPT_RESULT_JSON",
            )
            return

        meta_values = {c: prop.get(c, "") for c in A2_PROPOSAL_COLUMNS if c in prop}
        result_has_legacy = bool(result_obj and result_obj.get("legacy") is True)
        event_has_legacy = any(
            (ev["payload"] or {}).get("legacy") is True for ev in proposal_events
            if isinstance(ev.get("payload"), dict)
        )
        any_a2_meta = any(
            str(meta_values.get(c, "") or "").strip() not in ("", "{}")
            for c in A2_PROPOSAL_COLUMNS if c in prop
        )
        terminal_events = [
            ev for ev in proposal_events
            if ev["event_type"] in ("PROPOSAL_APPLIED", "PROPOSAL_REJECTED")
        ]
        created_events = [ev for ev in proposal_events if ev["event_type"] == "PROPOSAL_CREATED"]

        legacy = (not has_a2) or result_has_legacy or event_has_legacy
        if (status in ("APPLIED", "REJECTED") and has_a2 and not legacy and not any_a2_meta
                and not terminal_events and not created_events):
            # 旧路径用 set_proposal_status 留下的无 A2 元数据/无创建事件的终态行。
            legacy = True
        if (status == "PENDING" and has_a2 and linked_nodes and not created_events):
            # 实体 meta 已指向 PENDING 且没有 A2/旧创建事件：按 legacy 关联不一致处理。
            legacy = True

        if legacy:
            self._inspect_legacy_proposal(
                insp, prop, kind, status, payload_obj, result_obj, proposal_events,
                linked_nodes, linked_relations, row_refs, evidence_base,
            )
            return

        # ---------- 非 legacy：严格关联 ----------
        if status == "PENDING":
            insp.summary["pending"] += 1
            expected_empty = ("decision", "decided_by", "decided_at", "execution_id",
                              "idempotency_key", "request_fingerprint")
            nonempty = [c for c in expected_empty if str(prop.get(c, "") or "").strip()]
            result_nonempty = bool(result_obj and result_obj not in ({}, {"legacy": False}))
            if nonempty or result_nonempty:
                self._add_proposal_inconsistency(
                    insp, prop, pid, kind, status, "PENDING_METADATA_PRESENT",
                    f"PENDING 提议带有非空 A2 终态元数据字段: {nonempty or ['result_json']}",
                    proposal_events, row_refs,
                )
                return
            if terminal_events:
                self._add_proposal_inconsistency(
                    insp, prop, pid, kind, status, "PENDING_HAS_TERMINAL_EVENT",
                    "PENDING 提议已存在 PROPOSAL_APPLIED/REJECTED 终态事件，状态矛盾。",
                    proposal_events, row_refs,
                )
                return
            if linked_nodes or linked_relations:
                self._add_proposal_inconsistency(
                    insp, prop, pid, kind, status, "PENDING_HAS_ENTITY_EVIDENCE",
                    "PENDING 提议却存在 meta.proposal_id 指向它的实体，状态矛盾。",
                    proposal_events, row_refs,
                    linked_nodes=linked_nodes, linked_relations=linked_relations,
                )
                return

            failure_events = [
                ev for ev in proposal_events if ev["event_type"] == "PROPOSAL_APPLY_FAILED"
            ]
            if failure_events:
                valid_failures: list[tuple[dict[str, Any], dict[str, Any]]] = []
                invalid: list[tuple[dict[str, Any], str]] = []
                for ev in failure_events:
                    ok, reason = self._validate_failure_event(ev, pid, prop)
                    if ok:
                        valid_failures.append((ev, ev["payload"]))
                    else:
                        invalid.append((ev, reason))
                if invalid:
                    raw_refs = [*row_refs]
                    for ev, reason in invalid:
                        raw_refs.append(_raw_ref(
                            "knowledge_events", ev["row"], "payload",
                            event_id=ev["id"], parse_error=ev["parse_error"] or reason,
                        ))
                    if any("CORRUPT" in reason or ev["parse_error"] for ev, reason in invalid):
                        insp.add_limitation(
                            "CORRUPT_FAILURE_EVIDENCE", domain="proposal",
                            explanation=f"提议 {pid} 存在损坏或不匹配的 PROPOSAL_APPLY_FAILED 事件。",
                            evidence_refs={"proposal_id": pid, "event_ids": [ev["id"] for ev, _ in invalid]},
                            coverage="UNVERIFIABLE",
                        )
                    self._add_proposal_inconsistency(
                        insp, prop, pid, kind, status, "FAILURE_EVIDENCE_UNRELIABLE",
                        "存在异常/残留/不匹配的失败审计事件，不能按确定失败或成功处理。",
                        proposal_events, raw_refs,
                        failure_evidence={
                            "level": "UNRELIABLE_OR_ABSENT",
                            "event_ids": [ev["id"] for ev, _ in invalid],
                            "reasons": [reason for _, reason in invalid],
                        },
                    )
                    return
                # 完整失败证据：状态未变，保留 RETRY_NEW_ATTEMPT 人工提示。
                ev_first, p_first = valid_failures[0]
                raw_refs = [*row_refs]
                for ev, _ in valid_failures:
                    raw_refs.append(_raw_ref(
                        "knowledge_events", ev["row"], "payload",
                        event_id=ev["id"], parse_error=ev["parse_error"],
                    ))
                insp.summary["apply_failed_recorded"] += 1
                insp.add_finding(
                    domain="proposal", target_type="proposal", target_id=pid,
                    classification="APPLY_FAILED_NO_CHANGE", severity="INFO",
                    execution_semantics="NOT_APPLICABLE", coverage="FULL",
                    action="RETRY_NEW_ATTEMPT",
                    evidence_refs={
                        **evidence_base,
                        "failure_event_id": ev_first["id"],
                        "failure_event_ids": [ev["id"] for ev, _ in valid_failures],
                        "attempt_id": p_first.get("attempt_id"),
                        "failure_stage": p_first.get("failure_stage"),
                        "error_code": p_first.get("error_code"),
                        "state_unchanged": True,
                    },
                    raw_evidence_refs=raw_refs,
                    failure_evidence={
                        "level": "RECORDED_COMPLETE",
                        "event_id": ev_first["id"],
                        "event_ids": [ev["id"] for ev, _ in valid_failures],
                        "attempt_id": p_first.get("attempt_id"),
                        "failure_stage": p_first.get("failure_stage"),
                        "error_code": p_first.get("error_code"),
                        "state_unchanged": True,
                    },
                    explanation="失败审计完整记录且主事务回滚证据成立；可人工创建新 attempt，检查器不执行重试。",
                )
                return

            # 只有 PENDING，没有可证明尝试过的持久标记/失败事件。
            insp.summary["pending_unverifiable_history"] += 1
            insp.add_limitation(
                "NO_PERSISTENT_ATTEMPT_MARKER", domain="proposal",
                explanation=f"提议 {pid} 保持 PENDING，但没有持久的尝试标记。",
                evidence_refs={"proposal_id": pid}, coverage="UNVERIFIABLE",
            )
            insp.add_limitation(
                "FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE", domain="proposal",
                explanation=(
                    f"提议 {pid} 没有 PROPOSAL_APPLY_FAILED 记录：无法判断从未尝试，"
                    "还是尝试失败后失败审计也未写入；不得称已回滚或自动补事件。"
                ),
                evidence_refs={"proposal_id": pid}, coverage="UNVERIFIABLE",
            )
            insp.add_finding(
                domain="proposal", target_type="proposal", target_id=pid,
                classification="PENDING_UNVERIFIABLE_HISTORY", severity="UNVERIFIABLE",
                execution_semantics="UNVERIFIABLE", coverage="UNVERIFIABLE",
                action="MANUAL_REVIEW", evidence_refs={**evidence_base},
                raw_evidence_refs=row_refs,
                failure_evidence={
                    "level": "NOT_RECORDED_UNOBSERVABLE",
                    "event_id": None,
                    "state_unchanged": None,
                },
                explanation=(
                    "提议仍为 PENDING 且数据库没有持久尝试标记或失败事件；"
                    "无法证明是否发生过失败与回滚，需人工核对。"
                ),
                limit_reason="FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE",
            )
            return

        if status == "APPLIED":
            errors, raw_refs, ev_ok, entity_refs = self._validate_applied(
                prop, payload_obj, result_obj, proposal_events, nodes_by_id,
                revisions_by_node, relations_by_id, linked_nodes, linked_relations,
            )
            if errors:
                self._add_proposal_inconsistency(
                    insp, prop, pid, kind, status, errors[0][0], errors[0][1],
                    proposal_events, raw_refs,
                    extra_evidence=entity_refs,
                )
                return
            insp.summary["applied_verified"] += 1
            insp.add_finding(
                domain="proposal", target_type="proposal", target_id=pid,
                classification="COMMITTED", severity="INFO",
                execution_semantics="STATE_CHANGED", coverage="FULL", action="NONE",
                evidence_refs={**evidence_base, **entity_refs},
                raw_evidence_refs=raw_refs,
                explanation="提议终态字段、唯一 PROPOSAL_APPLIED 事件与实体/修订/关系证据一致。",
            )
            return

        if status == "REJECTED":
            errors, raw_refs, entity_refs = self._validate_rejected(
                prop, payload_obj, result_obj, proposal_events,
                linked_nodes, linked_relations,
            )
            if errors:
                self._add_proposal_inconsistency(
                    insp, prop, pid, kind, status, errors[0][0], errors[0][1],
                    proposal_events, raw_refs, extra_evidence=entity_refs,
                )
                return
            insp.summary["rejected_verified"] += 1
            insp.add_finding(
                domain="proposal", target_type="proposal", target_id=pid,
                classification="REJECTED_VERIFIED", severity="INFO",
                execution_semantics="NOT_APPLICABLE", coverage="FULL", action="NONE",
                evidence_refs={**evidence_base, **entity_refs},
                raw_evidence_refs=raw_refs,
                explanation="提议 REJECTED 终态、唯一 PROPOSAL_REJECTED 事件与无实体变更证据一致。",
            )
            return

        self._add_proposal_inconsistency(
            insp, prop, pid, kind, status, "UNKNOWN_PROPOSAL_STATUS",
            f"未知提议状态: {status!r}", proposal_events, row_refs,
        )

    def _validate_failure_event(self, ev: dict[str, Any], pid: str,
                                prop: dict[str, Any]) -> tuple[bool, str]:
        if ev["parse_error"] or not isinstance(ev["payload"], dict):
            return False, "CORRUPT_EVENT_PAYLOAD"
        p = ev["payload"]
        if ev["target_type"] != "proposal" or ev["target_id"] != pid:
            return False, "TARGET_MISMATCH"
        if p.get("proposal_id") is not None and p.get("proposal_id") != pid:
            return False, "PROPOSAL_ID_MISMATCH"
        if p.get("proposal_id") != pid:
            return False, "PROPOSAL_ID_MISSING"
        if not _nonempty_str(p.get("attempt_id")):
            return False, "ATTEMPT_ID_MISSING"
        if not _nonempty_str(p.get("idempotency_key")):
            return False, "IDEMPOTENCY_KEY_MISSING"
        if not _is_human_actor(p.get("approver")):
            return False, "APPROVER_INVALID"
        if not _nonempty_str(p.get("failure_stage")):
            return False, "FAILURE_STAGE_MISSING"
        if not _nonempty_str(p.get("error_code")):
            return False, "ERROR_CODE_MISSING"
        if p.get("state_unchanged") is not True:
            return False, "STATE_UNCHANGED_NOT_TRUE"
        if not isinstance(p.get("error_summary", ""), str):
            return False, "ERROR_SUMMARY_INVALID"
        if "created_at" in p and p.get("created_at") != ev.get("created_at"):
            return False, "CREATED_AT_MISMATCH"
        if str(prop.get("status") or "") != "PENDING":
            return False, "PROPOSAL_NOT_PENDING"
        return True, ""

    def _validate_applied(self, prop: dict[str, Any], payload_obj: dict[str, Any],
                          result_obj: dict[str, Any], proposal_events: list[dict[str, Any]],
                          nodes_by_id: dict[str, dict[str, Any]],
                          revisions_by_node: dict[str, list[dict[str, Any]]],
                          relations_by_id: dict[str, dict[str, Any]],
                          linked_nodes: list[tuple[dict[str, Any], dict[str, Any] | None, str | None]],
                          linked_relations: list[dict[str, Any]]):
        pid = str(prop.get("id"))
        kind = str(prop.get("kind") or "")
        errors: list[tuple[str, str]] = []
        raw_refs: list[dict[str, Any]] = []
        entity_refs: dict[str, Any] = {}
        raw_refs.extend([
            _raw_ref("knowledge_proposals", prop, "payload", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "status", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "result_json", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "decision", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "decided_by", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "decided_at", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "execution_id", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "idempotency_key", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "request_fingerprint", proposal_id=pid),
        ])
        if str(prop.get("decision") or "") != "APPROVED":
            errors.append(("DECISION_MISMATCH", "APPLIED 提议的 decision 不是 APPROVED"))
        if not _is_human_actor(prop.get("decided_by")):
            errors.append(("APPROVER_INVALID", "decided_by 不是合法人类审批者"))
        decided_at = prop.get("decided_at")
        decided_dt = _parse_ts(decided_at)
        if decided_dt is None:
            errors.append(("DECIDED_AT_INVALID", "decided_at 不是合法带时区 UTC ISO 时间"))
        for col in ("execution_id", "idempotency_key", "request_fingerprint"):
            if not _nonempty_str(prop.get(col)):
                errors.append((f"{col.upper()}_MISSING", f"{col} 缺失"))
        if result_obj.get("status") != "APPLIED":
            errors.append(("RESULT_STATUS_MISMATCH", "result_json.status 不是 APPLIED"))
        if result_obj.get("proposal_id") != pid:
            errors.append(("RESULT_PROPOSAL_ID_MISMATCH", "result_json.proposal_id 不一致"))
        if result_obj.get("decision") != "APPROVED":
            errors.append(("RESULT_DECISION_MISMATCH", "result_json.decision 不是 APPROVED"))
        if result_obj.get("kind") is not None and result_obj.get("kind") != kind:
            errors.append(("RESULT_KIND_MISMATCH", "result_json.kind 不一致"))
        if result_obj.get("execution_id") != prop.get("execution_id"):
            errors.append(("RESULT_EXECUTION_ID_MISMATCH", "result_json.execution_id 不一致"))
        if result_obj.get("idempotency_key") != prop.get("idempotency_key"):
            errors.append(("RESULT_IDEMPOTENCY_KEY_MISMATCH", "result_json.idempotency_key 不一致"))
        if result_obj.get("request_fingerprint") != prop.get("request_fingerprint"):
            errors.append(("RESULT_FINGERPRINT_MISMATCH", "result_json.request_fingerprint 不一致"))
        if result_obj.get("decided_by") != prop.get("decided_by"):
            errors.append(("RESULT_APPROVER_MISMATCH", "result_json.decided_by 不一致"))
        if result_obj.get("decided_at") != decided_at:
            errors.append(("RESULT_DECIDED_AT_MISMATCH", "result_json.decided_at 不一致"))

        terminal = [ev for ev in proposal_events if ev["event_type"] == "PROPOSAL_APPLIED"]
        rejected = [ev for ev in proposal_events if ev["event_type"] == "PROPOSAL_REJECTED"]
        if rejected:
            errors.append(("APPLIED_HAS_REJECTED_EVENT", "APPLIED 提议同时存在 PROPOSAL_REJECTED 事件"))
            for ev in rejected:
                raw_refs.append(_raw_ref("knowledge_events", ev["row"], "payload", event_id=ev["id"]))
        if len(terminal) != 1:
            errors.append(("APPLIED_EVENT_COUNT_NOT_ONE", f"PROPOSAL_APPLIED 事件数量为 {len(terminal)}，必须为 1"))
            for ev in terminal:
                raw_refs.append(_raw_ref("knowledge_events", ev["row"], "payload", event_id=ev["id"]))
        elif terminal:
            ev = terminal[0]
            raw_refs.append(_raw_ref("knowledge_events", ev["row"], "payload", event_id=ev["id"]))
            if ev["parse_error"] or not isinstance(ev["payload"], dict):
                errors.append(("EVENT_PAYLOAD_CORRUPT", "APPLIED 终态事件 payload 无法解析"))
            else:
                p = ev["payload"]
                if ev["target_type"] != "proposal" or ev["target_id"] != pid:
                    errors.append(("EVENT_TARGET_MISMATCH", "APPLIED 终态事件 target 不一致"))
                if ev["actor"] != prop.get("decided_by"):
                    errors.append(("EVENT_ACTOR_MISMATCH", "APPLIED 终态事件 actor 不是 decided_by"))
                if p.get("proposal_id") is not None and p.get("proposal_id") != pid:
                    errors.append(("EVENT_PROPOSAL_ID_MISMATCH", "终态事件 payload.proposal_id 不一致"))
                expected = {
                    "execution_id": prop.get("execution_id"),
                    "idempotency_key": prop.get("idempotency_key"),
                    "decision": "APPROVED",
                    "action": "APPROVE",
                    "approver": prop.get("decided_by"),
                    "decided_at": decided_at,
                    "kind": kind,
                    "entity_effect": "COMMITTED",
                }
                for field_name, expected_value in expected.items():
                    if p.get(field_name) != expected_value:
                        errors.append((f"EVENT_{field_name.upper()}_MISMATCH",
                                       f"终态事件 {field_name} 不一致"))
                if not _nonempty_str(p.get("attempt_id")):
                    errors.append(("EVENT_ATTEMPT_ID_MISSING", "终态事件缺 attempt_id"))
                if p.get("attempt_id") != result_obj.get("attempt_id"):
                    errors.append(("EVENT_ATTEMPT_ID_MISMATCH", "终态事件 attempt_id 与 result_json 不一致"))
                ev_result = p.get("result")
                if not isinstance(ev_result, dict):
                    errors.append(("EVENT_RESULT_MISSING", "终态事件 payload.result 不是对象"))
                else:
                    for key in ("node_id", "node_status", "relation_id", "relation_status",
                                "version", "status", "decision"):
                        if key in ev_result and ev_result.get(key) != result_obj.get(key):
                            errors.append((f"EVENT_RESULT_{key.upper()}_MISMATCH",
                                           f"终态事件 result.{key} 与 result_json 不一致"))
                if "validation_passed" in p and p.get("validation_passed") != result_obj.get("validation_passed"):
                    errors.append(("EVENT_VALIDATION_MISMATCH", "终态事件 validation_passed 不一致"))
                # 终态之后的失败事件是状态矛盾；终态之前的失败事件保留为历史。
                for fail_ev in [x for x in proposal_events if x["event_type"] == "PROPOSAL_APPLY_FAILED"]:
                    fail_dt = _parse_ts(fail_ev.get("created_at"))
                    if fail_dt and decided_dt and fail_dt > decided_dt:
                        errors.append(("FAILURE_EVENT_AFTER_TERMINAL",
                                       "存在晚于 APPLIED 终态的 APPLY_FAILED 事件"))
                        raw_refs.append(_raw_ref("knowledge_events", fail_ev["row"], "payload",
                                                 event_id=fail_ev["id"]))

        # 实体/修订/关系证据
        if kind == "CREATE_NODE":
            node_id = result_obj.get("node_id")
            if not _nonempty_str(node_id):
                errors.append(("ENTITY_ID_MISSING", "CREATE_NODE 结果缺 node_id"))
            else:
                node = nodes_by_id.get(node_id)
                entity_refs["node_id"] = node_id
                if node is None:
                    errors.append(("ENTITY_EVIDENCE_MISSING", "CREATE_NODE 目标节点不存在"))
                else:
                    raw_refs.append(_raw_ref("knowledge_nodes", node, "meta", node_id=node_id))
                    meta, meta_err = _parse_json_object(node.get("meta"))
                    if meta_err or not isinstance(meta, dict):
                        errors.append(("CORRUPT_NODE_META", "节点 meta 损坏，无法验证 proposal_id"))
                    elif meta.get("proposal_id") != pid:
                        errors.append(("ENTITY_PROPOSAL_ID_MISMATCH", "节点 meta.proposal_id 不一致"))
                    expected_version = _int_not_bool(result_obj.get("version"))
                    if expected_version is not None:
                        actual_version = _int_not_bool(node.get("version"))
                        if actual_version is not None and actual_version < expected_version:
                            errors.append(("ENTITY_VERSION_MISMATCH", "节点版本低于 APPLIED 结果版本"))
                    entity_refs["node_version"] = node.get("version")
        elif kind == "REVISE_NODE":
            node_id = result_obj.get("node_id")
            if not _nonempty_str(node_id):
                errors.append(("ENTITY_ID_MISSING", "REVISE_NODE 结果缺 node_id"))
            else:
                node = nodes_by_id.get(node_id)
                entity_refs["node_id"] = node_id
                if node is None:
                    errors.append(("ENTITY_EVIDENCE_MISSING", "REVISE_NODE 目标节点不存在"))
                else:
                    expected_version = _int_not_bool(result_obj.get("version"))
                    actual_version = _int_not_bool(node.get("version"))
                    if expected_version is None:
                        errors.append(("RESULT_VERSION_MISSING", "REVISE_NODE 结果缺合法 version"))
                    elif actual_version is None or actual_version < expected_version:
                        errors.append(("ENTITY_VERSION_MISMATCH", "节点版本低于修订结果版本"))
                    entity_refs["node_version"] = node.get("version")
                    if expected_version is not None:
                        entity_refs["target_version"] = expected_version
                        matching_revisions = []
                        revision_parse_error = False
                        for rev in revisions_by_node.get(node_id, []):
                            if rev.get("change_type") != "REVISE":
                                continue
                            rev_version = _int_not_bool(rev.get("version"))
                            if rev_version != expected_version - 1:
                                continue
                            raw_refs.append(_raw_ref(
                                "knowledge_node_revisions", rev, "snapshot",
                                node_id=node_id, revision_id=rev.get("id"),
                            ))
                            snap_obj, snap_err = _parse_json_object(rev.get("snapshot"))
                            if snap_err:
                                revision_parse_error = True
                                continue
                            if rev.get("actor") != prop.get("proposed_by"):
                                continue
                            if rev.get("reason") != payload_obj.get("reason", ""):
                                continue
                            if snap_obj.get("version") != expected_version - 1:
                                continue
                            matching_revisions.append(rev)
                        if revision_parse_error:
                            errors.append(("CORRUPT_REVISION_SNAPSHOT", "修订快照损坏，无法验证修订边界"))
                        if len(matching_revisions) != 1:
                            errors.append(("REVISION_EVIDENCE_MISMATCH",
                                           f"匹配的 REVISE 修订数量为 {len(matching_revisions)}，必须为 1"))
                        if matching_revisions:
                            entity_refs["revision_id"] = matching_revisions[0].get("id")
                            raw_refs.append(_raw_ref(
                                "knowledge_node_revisions", matching_revisions[0], "snapshot",
                                node_id=node_id, revision_id=matching_revisions[0].get("id"),
                            ))
        elif kind == "CREATE_RELATION":
            relation_id = result_obj.get("relation_id")
            if not _nonempty_str(relation_id):
                errors.append(("ENTITY_ID_MISSING", "CREATE_RELATION 结果缺 relation_id"))
            else:
                rel = relations_by_id.get(relation_id)
                entity_refs["relation_id"] = relation_id
                if rel is None:
                    errors.append(("ENTITY_EVIDENCE_MISSING", "CREATE_RELATION 目标关系不存在"))
                else:
                    raw_refs.append(_raw_ref("knowledge_relations", rel, "id", relation_id=relation_id))
                    if payload_obj.get("source_id") != rel.get("source_id"):
                        errors.append(("RELATION_SOURCE_MISMATCH", "关系 source_id 不一致"))
                    if payload_obj.get("target_id") != rel.get("target_id"):
                        errors.append(("RELATION_TARGET_MISMATCH", "关系 target_id 不一致"))
                    if payload_obj.get("relation_type") != rel.get("relation_type"):
                        errors.append(("RELATION_TYPE_MISMATCH", "关系 relation_type 不一致"))
                    entity_refs["relation_status"] = rel.get("status")
        else:
            errors.append(("UNSUPPORTED_PROPOSAL_KIND", f"未知提议 kind: {kind!r}"))

        return errors, raw_refs, terminal[0] if terminal else None, entity_refs

    def _validate_rejected(self, prop: dict[str, Any], payload_obj: dict[str, Any],
                           result_obj: dict[str, Any], proposal_events: list[dict[str, Any]],
                           linked_nodes: list[tuple[dict[str, Any], dict[str, Any] | None, str | None]],
                           linked_relations: list[dict[str, Any]]):
        pid = str(prop.get("id"))
        kind = str(prop.get("kind") or "")
        errors: list[tuple[str, str]] = []
        raw_refs: list[dict[str, Any]] = []
        entity_refs: dict[str, Any] = {}
        raw_refs.extend([
            _raw_ref("knowledge_proposals", prop, "payload", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "status", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "result_json", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "decision", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "decided_by", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "decided_at", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "execution_id", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "idempotency_key", proposal_id=pid),
            _raw_ref("knowledge_proposals", prop, "request_fingerprint", proposal_id=pid),
        ])
        if str(prop.get("decision") or "") != "REJECTED":
            errors.append(("DECISION_MISMATCH", "REJECTED 提议的 decision 不是 REJECTED"))
        if not _is_human_actor(prop.get("decided_by")):
            errors.append(("APPROVER_INVALID", "decided_by 不是合法人类审批者"))
        decided_at = prop.get("decided_at")
        if _parse_ts(decided_at) is None:
            errors.append(("DECIDED_AT_INVALID", "decided_at 不是合法带时区 UTC ISO 时间"))
        for col in ("execution_id", "idempotency_key", "request_fingerprint"):
            if not _nonempty_str(prop.get(col)):
                errors.append((f"{col.upper()}_MISSING", f"{col} 缺失"))
        if result_obj.get("status") != "REJECTED":
            errors.append(("RESULT_STATUS_MISMATCH", "result_json.status 不是 REJECTED"))
        if result_obj.get("decision") != "REJECTED":
            errors.append(("RESULT_DECISION_MISMATCH", "result_json.decision 不是 REJECTED"))
        if result_obj.get("proposal_id") != pid:
            errors.append(("RESULT_PROPOSAL_ID_MISMATCH", "result_json.proposal_id 不一致"))
        if result_obj.get("kind") is not None and result_obj.get("kind") != kind:
            errors.append(("RESULT_KIND_MISMATCH", "result_json.kind 不一致"))
        if result_obj.get("execution_id") != prop.get("execution_id"):
            errors.append(("RESULT_EXECUTION_ID_MISMATCH", "result_json.execution_id 不一致"))
        if result_obj.get("idempotency_key") != prop.get("idempotency_key"):
            errors.append(("RESULT_IDEMPOTENCY_KEY_MISMATCH", "result_json.idempotency_key 不一致"))
        if result_obj.get("request_fingerprint") != prop.get("request_fingerprint"):
            errors.append(("RESULT_FINGERPRINT_MISMATCH", "result_json.request_fingerprint 不一致"))
        if result_obj.get("decided_by") != prop.get("decided_by"):
            errors.append(("RESULT_APPROVER_MISMATCH", "result_json.decided_by 不一致"))
        if result_obj.get("decided_at") != decided_at:
            errors.append(("RESULT_DECIDED_AT_MISMATCH", "result_json.decided_at 不一致"))

        terminal = [ev for ev in proposal_events if ev["event_type"] == "PROPOSAL_REJECTED"]
        applied = [ev for ev in proposal_events if ev["event_type"] == "PROPOSAL_APPLIED"]
        if applied:
            errors.append(("REJECTED_HAS_APPLIED_EVENT", "REJECTED 提议同时存在 PROPOSAL_APPLIED 事件"))
            for ev in applied:
                raw_refs.append(_raw_ref("knowledge_events", ev["row"], "payload", event_id=ev["id"]))
        if len(terminal) != 1:
            errors.append(("REJECTED_EVENT_COUNT_NOT_ONE", f"PROPOSAL_REJECTED 事件数量为 {len(terminal)}，必须为 1"))
            for ev in terminal:
                raw_refs.append(_raw_ref("knowledge_events", ev["row"], "payload", event_id=ev["id"]))
        elif terminal:
            ev = terminal[0]
            raw_refs.append(_raw_ref("knowledge_events", ev["row"], "payload", event_id=ev["id"]))
            if ev["parse_error"] or not isinstance(ev["payload"], dict):
                errors.append(("EVENT_PAYLOAD_CORRUPT", "REJECTED 终态事件 payload 无法解析"))
            else:
                p = ev["payload"]
                if ev["target_type"] != "proposal" or ev["target_id"] != pid:
                    errors.append(("EVENT_TARGET_MISMATCH", "REJECTED 终态事件 target 不一致"))
                if ev["actor"] != prop.get("decided_by"):
                    errors.append(("EVENT_ACTOR_MISMATCH", "REJECTED 终态事件 actor 不是 decided_by"))
                if p.get("proposal_id") is not None and p.get("proposal_id") != pid:
                    errors.append(("EVENT_PROPOSAL_ID_MISMATCH", "终态事件 payload.proposal_id 不一致"))
                expected = {
                    "execution_id": prop.get("execution_id"),
                    "idempotency_key": prop.get("idempotency_key"),
                    "decision": "REJECT",
                    "action": "REJECT",
                    "approver": prop.get("decided_by"),
                    "decided_at": decided_at,
                    "kind": kind,
                    "entity_effect": "NONE",
                }
                for field_name, expected_value in expected.items():
                    if p.get(field_name) != expected_value:
                        errors.append((f"EVENT_{field_name.upper()}_MISMATCH",
                                       f"终态事件 {field_name} 不一致"))
                if not _nonempty_str(p.get("attempt_id")):
                    errors.append(("EVENT_ATTEMPT_ID_MISSING", "终态事件缺 attempt_id"))
                ev_result = p.get("result")
                if not isinstance(ev_result, dict):
                    errors.append(("EVENT_RESULT_MISSING", "终态事件 payload.result 不是对象"))
                else:
                    for key in ("node_id", "node_status", "relation_id", "relation_status",
                                "version", "status", "decision"):
                        if key in ev_result and ev_result.get(key) != result_obj.get(key):
                            errors.append((f"EVENT_RESULT_{key.upper()}_MISMATCH",
                                           f"终态事件 result.{key} 与 result_json 不一致"))
                if p.get("attempt_id") != result_obj.get("attempt_id"):
                    errors.append(("EVENT_ATTEMPT_ID_MISMATCH", "终态事件 attempt_id 与 result_json 不一致"))

        if linked_nodes:
            entity_refs["linked_entity_ids"] = [n.get("id") for n, _, _ in linked_nodes]
            errors.append(("REJECTED_HAS_ENTITY_LINK", "REJECTED 提议仍被实体 meta.proposal_id 指向"))
            for node, _, _ in linked_nodes:
                raw_refs.append(_raw_ref("knowledge_nodes", node, "meta", node_id=node.get("id")))
        if linked_relations:
            entity_refs["linked_relation_ids"] = [r.get("id") for r in linked_relations]
            errors.append(("REJECTED_HAS_RELATION_LINK", "REJECTED 提议仍被关系 meta.proposal_id 指向"))
            for rel in linked_relations:
                raw_refs.append(_raw_ref("knowledge_relations", rel, "meta", relation_id=rel.get("id")))
        return errors, raw_refs, entity_refs

    def _inspect_legacy_proposal(self, insp: _Inspection, prop: dict[str, Any], kind: str,
                                 status: str, payload_obj: dict[str, Any], result_obj: dict[str, Any],
                                 proposal_events: list[dict[str, Any]],
                                 linked_nodes: list[tuple[dict[str, Any], dict[str, Any] | None, str | None]],
                                 linked_relations: list[dict[str, Any]],
                                 row_refs: list[dict[str, Any]], evidence_base: dict[str, Any]) -> None:
        pid = str(prop.get("id"))
        raw_refs = list(row_refs)
        for ev in proposal_events:
            raw_refs.append(_raw_ref("knowledge_events", ev["row"], "payload",
                                     event_id=ev["id"], parse_error=ev["parse_error"]))
        for node, _, meta_err in linked_nodes:
            raw_refs.append(_raw_ref("knowledge_nodes", node, "meta", node_id=node.get("id"),
                                     parse_error=meta_err))
        for rel in linked_relations:
            raw_refs.append(_raw_ref("knowledge_relations", rel, "meta", relation_id=rel.get("id")))
        insp.add_limitation(
            "LEGACY_MISSING_APPROVAL_METADATA", domain="proposal",
            explanation=(
                f"提议 {pid} 属于旧路径/缺少 A2 裁决元数据；没有可验证的人类审批者、"
                "请求指纹与持久终态关联，不能按 COMMITTED 证明。"
            ),
            evidence_refs={"proposal_id": pid, "kind": kind, "status": status},
            coverage="UNVERIFIABLE",
        )
        insp.add_limitation(
            "NO_PERSISTENT_PROPOSAL_LINK", domain="proposal",
            explanation=(
                f"提议 {pid} 没有完整的 A2 持久终态-实体关联；"
                "关系/修订等实体边界无法唯一证明。"
            ),
            evidence_refs={"proposal_id": pid, "kind": kind, "status": status},
            coverage="UNVERIFIABLE",
        )

        if status == "PENDING":
            if linked_nodes or linked_relations:
                insp.summary["legacy_inconsistent"] += 1
                evidence = {**evidence_base,
                            "linked_entity_ids": [n.get("id") for n, _, _ in linked_nodes],
                            "linked_relation_ids": [r.get("id") for r in linked_relations]}
                insp.add_finding(
                    domain="proposal", target_type="proposal", target_id=pid,
                    classification="LEGACY_INCONSISTENT", severity="CONTRADICTION",
                    execution_semantics="AUTHORIZATION_STATE_MISMATCH", coverage="PARTIAL",
                    action="MANUAL_REVIEW", evidence_refs=evidence,
                    raw_evidence_refs=raw_refs,
                    explanation="旧提议仍为 PENDING，但已有实体 meta.proposal_id 指向它且没有 APPLIED 终态事件；状态矛盾，需人工核对。",
                    limit_reason="ENTITY_LINK_WITHOUT_TERMINAL_EVENT",
                )
            else:
                insp.summary["legacy_proposals_unverifiable"] += 1
                insp.add_finding(
                    domain="proposal", target_type="proposal", target_id=pid,
                    classification="LEGACY_UNVERIFIABLE", severity="UNVERIFIABLE",
                    execution_semantics="UNVERIFIABLE", coverage="UNVERIFIABLE",
                    action="MANUAL_REVIEW", evidence_refs=evidence_base,
                    raw_evidence_refs=raw_refs,
                    explanation="旧 PENDING 提议没有可验证的审批元数据/尝试标记，不能确定是否曾尝试或部分生效。",
                    limit_reason="LEGACY_MISSING_APPROVAL_METADATA",
                )
            return

        if status == "APPLIED":
            # CREATE_NODE 且节点 meta 精确指向本提议：可证明实体存在，但仍无法证明审批边界。
            if kind == "CREATE_NODE" and len(linked_nodes) == 1:
                node, meta, meta_err = linked_nodes[0]
                entity_refs = {**evidence_base, "node_id": node.get("id"),
                               "node_version": node.get("version"), "meta_parse_error": meta_err}
                insp.summary["legacy_proposals_unverifiable"] += 1
                insp.add_finding(
                    domain="proposal", target_type="proposal", target_id=pid,
                    classification="LEGACY_UNVERIFIABLE", severity="UNVERIFIABLE",
                    execution_semantics="UNVERIFIABLE", coverage="PARTIAL",
                    action="MANUAL_REVIEW", evidence_refs=entity_refs,
                    raw_evidence_refs=raw_refs,
                    explanation=(
                        "旧 CREATE_NODE 路径存在实体 meta.proposal_id 关联，但没有 A2 审批者、"
                        "请求指纹和唯一终态事件；不判成功，需人工核对。"
                    ),
                    limit_reason="LEGACY_MISSING_APPROVAL_METADATA",
                )
            else:
                insp.summary["legacy_proposals_unverifiable"] += 1
                insp.add_finding(
                    domain="proposal", target_type="proposal", target_id=pid,
                    classification="LEGACY_UNVERIFIABLE", severity="UNVERIFIABLE",
                    execution_semantics="UNVERIFIABLE", coverage="UNVERIFIABLE",
                    action="MANUAL_REVIEW",
                    evidence_refs={**evidence_base,
                                   "linked_entity_ids": [n.get("id") for n, _, _ in linked_nodes],
                                   "linked_relation_ids": [r.get("id") for r in linked_relations]},
                    raw_evidence_refs=raw_refs,
                    explanation=(
                        "旧 APPLIED 提议缺少 A2 裁决元数据与可唯一匹配的实体/修订/关系边界；"
                        "无法证明提交内容，保持 UNVERIFIABLE。"
                    ),
                    limit_reason="LEGACY_MISSING_APPROVAL_METADATA",
                )
            return

        if status == "REJECTED":
            if linked_nodes or linked_relations:
                insp.summary["legacy_inconsistent"] += 1
                insp.add_finding(
                    domain="proposal", target_type="proposal", target_id=pid,
                    classification="LEGACY_INCONSISTENT", severity="CONTRADICTION",
                    execution_semantics="AUTHORIZATION_STATE_MISMATCH", coverage="PARTIAL",
                    action="MANUAL_REVIEW",
                    evidence_refs={**evidence_base,
                                   "linked_entity_ids": [n.get("id") for n, _, _ in linked_nodes],
                                   "linked_relation_ids": [r.get("id") for r in linked_relations]},
                    raw_evidence_refs=raw_refs,
                    explanation="旧 REJECTED 提议仍被实体 meta.proposal_id 指向，存在状态矛盾。",
                    limit_reason="REJECTED_ENTITY_LINK",
                )
            else:
                insp.summary["legacy_proposals_unverifiable"] += 1
                insp.add_finding(
                    domain="proposal", target_type="proposal", target_id=pid,
                    classification="LEGACY_UNVERIFIABLE", severity="UNVERIFIABLE",
                    execution_semantics="UNVERIFIABLE", coverage="UNVERIFIABLE",
                    action="MANUAL_REVIEW", evidence_refs=evidence_base,
                    raw_evidence_refs=raw_refs,
                    explanation="旧 REJECTED 提议缺少 A2 审批元数据与完整事件，不能按新拒绝路径判成功。",
                    limit_reason="LEGACY_MISSING_APPROVAL_METADATA",
                )
            return

        insp.summary["proposal_inconsistent"] += 1
        insp.add_finding(
            domain="proposal", target_type="proposal", target_id=pid,
            classification="PROPOSAL_STATE_INCONSISTENT", severity="CONTRADICTION",
            execution_semantics="AUTHORIZATION_STATE_MISMATCH", coverage="PARTIAL",
            action="MANUAL_REVIEW", evidence_refs=evidence_base,
            raw_evidence_refs=raw_refs,
            explanation=f"提议状态未知或损坏: {status!r}",
            limit_reason="UNKNOWN_PROPOSAL_STATUS",
        )

    def _add_proposal_inconsistency(self, insp: _Inspection, prop: dict[str, Any], pid: str,
                                    kind: str, status: str, reason: str, explanation: str,
                                    proposal_events: list[dict[str, Any]],
                                    raw_refs: list[dict[str, Any]], *,
                                    extra_evidence: dict[str, Any] | None = None,
                                    linked_nodes: list[tuple[dict[str, Any], dict[str, Any] | None, str | None]] | None = None,
                                    linked_relations: list[dict[str, Any]] | None = None,
                                    failure_evidence: dict[str, Any] | None = None) -> None:
        insp.summary["proposal_inconsistent"] += 1
        refs = list(raw_refs)
        for ev in proposal_events:
            if ev["event_type"] in ("PROPOSAL_APPLIED", "PROPOSAL_REJECTED", "PROPOSAL_APPLY_FAILED"):
                refs.append(_raw_ref("knowledge_events", ev["row"], "payload",
                                     event_id=ev["id"], parse_error=ev["parse_error"]))
        for node, _, _ in (linked_nodes or []):
            refs.append(_raw_ref("knowledge_nodes", node, "meta", node_id=node.get("id")))
        for rel in (linked_relations or []):
            refs.append(_raw_ref("knowledge_relations", rel, "meta", relation_id=rel.get("id")))
        evidence = {"proposal_id": pid, "kind": kind, "status": status}
        if extra_evidence:
            evidence.update(extra_evidence)
        insp.add_finding(
            domain="proposal", target_type="proposal", target_id=pid,
            classification="PROPOSAL_STATE_INCONSISTENT", severity="CONTRADICTION",
            execution_semantics="AUTHORIZATION_STATE_MISMATCH", coverage="PARTIAL",
            action="MANUAL_REVIEW", evidence_refs=evidence,
            raw_evidence_refs=refs, failure_evidence=failure_evidence,
            explanation=explanation, limit_reason=reason,
        )

    # ---------------- 工具域 ----------------
    def _inspect_tools(self, insp: _Inspection, snap: _Snapshot, events: list[dict[str, Any]],
                       nodes_by_id: dict[str, dict[str, Any]],
                       revisions_by_node: dict[str, list[dict[str, Any]]],
                       *, target_key: str | None) -> None:
        insp.add_limitation(
            "VOLATILE_TOOL_AUDIT_UNAVAILABLE", domain="tool",
            explanation=(
                "ToolRegistry 的内存 audit_log 不是持久证据，F1 只检查数据库持久授权与"
                "持久领域事件，无法恢复未落库的易失审计。"
            ),
        )
        if "tool_authorizations" not in snap.tables:
            insp.add_limitation(
                "TABLE_MISSING_PRE_E1", domain="tool",
                explanation=(
                    "数据库缺少 tool_authorizations 表（E1 之前 schema）；工具授权域无法验证，"
                    "检查器不会建表或迁移。"
                ),
                coverage="UNVERIFIABLE",
            )
            insp.merge_coverage("UNVERIFIABLE")
            return

        tool_events: list[dict[str, Any]] = []
        legacy_unlinked: list[dict[str, Any]] = []
        malformed_noop: list[dict[str, Any]] = []
        for ev in events:
            if ev["event_type"] in TOOL_EVENT_TYPES:
                payload = ev["payload"]
                exec_id = payload.get("execution_id") if isinstance(payload, dict) else None
                if isinstance(exec_id, str) and exec_id.strip():
                    tool_events.append(ev)
                elif ev["event_type"] == "NODE_DEPRECATED":
                    legacy_unlinked.append(ev)
                elif ev["event_type"] == "TOOL_EXECUTION_NOOP":
                    malformed_noop.append(ev)

        auth_rows = list(snap.tool_authorizations)
        if target_key is not None:
            selected_auth = [
                r for r in auth_rows
                if r.get("nonce") == target_key or r.get("consumed_execution_id") == target_key
            ]
            if not selected_auth:
                matching_events = [
                    ev for ev in tool_events
                    if isinstance(ev["payload"], dict) and ev["payload"].get("execution_id") == target_key
                ]
                if not matching_events:
                    raise RecoveryTargetNotFoundError(
                        f"工具授权/执行目标不存在: {target_key}", code="RECOVERY_TARGET_NOT_FOUND"
                    )
            else:
                matching_events = []
        else:
            selected_auth = auth_rows
            matching_events = tool_events

        # 旧 NODE_DEPRECATED 无 execution_id：只列为 legacy limitation，不当作授权执行。
        if target_key is None:
            for ev in legacy_unlinked:
                insp.summary["legacy_tool_events_unlinked"] += 1
                insp.add_limitation(
                    "LEGACY_EVENT_NO_EXECUTION_LINK", domain="tool",
                    explanation=(
                        f"旧 NODE_DEPRECATED 事件 {ev['id']} 没有 execution_id，"
                        "无法与授权凭证绑定；不能按 E2 成功执行处理。"
                    ),
                    evidence_refs={"event_id": ev["id"], "node_id": ev["target_id"]},
                    coverage="UNVERIFIABLE",
                )
            for ev in malformed_noop:
                insp.summary["consumed_mismatch"] += 1
                insp.add_finding(
                    domain="tool", target_type="event", target_id=str(ev["id"]),
                    classification="AUTHORIZATION_STATE_MISMATCH", severity="CONTRADICTION",
                    execution_semantics="AUTHORIZATION_STATE_MISMATCH", coverage="UNVERIFIABLE",
                    action="MANUAL_REVIEW",
                    evidence_refs={"event_id": ev["id"], "event_type": ev["event_type"],
                                   "node_id": ev["target_id"]},
                    raw_evidence_refs=[_raw_ref("knowledge_events", ev["row"], "payload",
                                                event_id=ev["id"], parse_error=ev["parse_error"])],
                    replay_assessment=copy.deepcopy(REPLAY_BLOCKED_ASSESSMENT),
                    explanation="TOOL_EXECUTION_NOOP 缺少非空 execution_id，不能证明已授权执行。",
                    limit_reason="PAYLOAD_BINDING_MISMATCH",
                )

        # 已消费 execution_id 与授权行的全局唯一性。
        consumed_by_exec: dict[str, list[dict[str, Any]]] = {}
        for row in auth_rows:
            if row.get("status") == "CONSUMED" and _nonempty_str(row.get("consumed_execution_id")):
                consumed_by_exec.setdefault(row["consumed_execution_id"], []).append(row)

        events_by_exec: dict[str, list[dict[str, Any]]] = {}
        for ev in tool_events:
            exec_id = ev["payload"].get("execution_id")
            events_by_exec.setdefault(exec_id, []).append(ev)

        # 处理选中的授权凭证。
        for auth in selected_auth:
            insp.summary["tools_checked"] += 1
            self._inspect_one_authorization(
                insp, auth, events_by_exec, consumed_by_exec, nodes_by_id,
                revisions_by_node, target_key=target_key,
            )

        # 处理孤立/未消费 execution 事件（target_key 时仅检查该 execution_id 的孤立事件）。
        orphan_candidates = []
        if target_key is None:
            orphan_candidates = tool_events
        elif not selected_auth:
            orphan_candidates = [
                ev for ev in tool_events
                if isinstance(ev["payload"], dict) and ev["payload"].get("execution_id") == target_key
            ]
        for ev in orphan_candidates:
            exec_id = ev["payload"].get("execution_id")
            if exec_id in consumed_by_exec:
                continue
            insp.summary["orphan_execution_evidence"] += 1
            raw_ref = _raw_ref("knowledge_events", ev["row"], "payload",
                               event_id=ev["id"], parse_error=ev["parse_error"])
            insp.add_finding(
                domain="tool", target_type="execution", target_id=str(exec_id),
                classification="AUTHORIZATION_STATE_MISMATCH", severity="CONTRADICTION",
                execution_semantics="AUTHORIZATION_STATE_MISMATCH", coverage="UNVERIFIABLE",
                action="MANUAL_REVIEW",
                evidence_refs={
                    "execution_id": exec_id,
                    "event_id": ev["id"],
                    "event_type": ev["event_type"],
                    "node_id": ev["target_id"],
                },
                raw_evidence_refs=[raw_ref],
                replay_assessment=copy.deepcopy(REPLAY_BLOCKED_ASSESSMENT),
                explanation=(
                    "存在带 execution_id 的持久执行事件，但没有对应的 CONSUMED 授权凭证；"
                    "无法证明授权来源，需人工调查。"
                ),
                limit_reason="ORPHAN_EXECUTION_EVIDENCE",
            )

    def _inspect_one_authorization(self, insp: _Inspection, auth: dict[str, Any],
                                   events_by_exec: dict[str, list[dict[str, Any]]],
                                   consumed_by_exec: dict[str, list[dict[str, Any]]],
                                   nodes_by_id: dict[str, dict[str, Any]],
                                   revisions_by_node: dict[str, list[dict[str, Any]]],
                                   *, target_key: str | None) -> None:
        nonce = str(auth.get("nonce") or "")
        auth_ref = _authorization_ref(nonce)
        status = str(auth.get("status") or "")
        exec_id = auth.get("consumed_execution_id")
        evidence_base: dict[str, Any] = {
            "authorization_ref": auth_ref,
            "tool_name": auth.get("tool_name"),
            "risk": auth.get("risk"),
            "side_effect_scope": auth.get("side_effect_scope"),
            "status": status,
        }
        raw_secret_safe = [
            _raw_ref("tool_authorizations", auth, "credential_id", authorization_ref=auth_ref),
            _raw_ref("tool_authorizations", auth, "status", authorization_ref=auth_ref),
            _raw_ref("tool_authorizations", auth, "expires_at", authorization_ref=auth_ref),
        ]

        baseline_errors = self._validate_auth_baseline(auth)
        if baseline_errors:
            insp.summary["consumed_mismatch"] += 1
            self._add_auth_mismatch(
                insp, auth, auth_ref, evidence_base, raw_secret_safe,
                baseline_errors[0][0], baseline_errors[0][1],
                terminal_status=status,
            )
            return

        if status == "ISSUED":
            issued_field_errors = self._validate_issued_fields(auth)
            if issued_field_errors:
                insp.summary["consumed_mismatch"] += 1
                self._add_auth_mismatch(
                    insp, auth, auth_ref, evidence_base, raw_secret_safe,
                    issued_field_errors[0][0], issued_field_errors[0][1],
                    terminal_status=status,
                )
                return
            expires_dt = _parse_ts(auth.get("expires_at"))
            if expires_dt is not None and insp.now_dt >= expires_dt:
                insp.summary["authorizations_expired"] += 1
                classification = "AUTHORIZATION_EXPIRED"
                explanation = "授权仍为 ISSUED，但在检查基准时间已过 expires_at；只读显示，不消费不撤销。"
            else:
                insp.summary["authorizations_issued"] += 1
                classification = "AUTHORIZATION_ISSUED"
                explanation = "授权凭证仍为 ISSUED 且未过期；检查器不消费、不撤销。"
            insp.add_finding(
                domain="tool", target_type="authorization", target_id=auth_ref,
                classification=classification, severity="INFO",
                execution_semantics="NOT_APPLICABLE", coverage="FULL", action="NONE",
                evidence_refs={**evidence_base, "expires_at": auth.get("expires_at")},
                raw_evidence_refs=raw_secret_safe,
                explanation=explanation,
            )
            return

        if status == "CANCELLED":
            errors = self._validate_cancelled_fields(auth)
            if errors:
                insp.summary["consumed_mismatch"] += 1
                self._add_auth_mismatch(
                    insp, auth, auth_ref, evidence_base, raw_secret_safe,
                    errors[0][0], errors[0][1], terminal_status=status,
                )
                return
            insp.summary["authorizations_cancelled"] += 1
            insp.add_finding(
                domain="tool", target_type="authorization", target_id=auth_ref,
                classification="AUTHORIZATION_CANCELLED", severity="INFO",
                execution_semantics="NOT_APPLICABLE", coverage="FULL", action="NONE",
                evidence_refs={**evidence_base, "cancelled_at": auth.get("cancelled_at")},
                raw_evidence_refs=raw_secret_safe,
                explanation="授权已 CANCELLED 且取消字段完整；未执行、未消费。",
            )
            return

        if status != "CONSUMED":
            insp.summary["consumed_mismatch"] += 1
            self._add_auth_mismatch(
                insp, auth, auth_ref, evidence_base, raw_secret_safe,
                "UNKNOWN_AUTHORIZATION_STATUS", f"未知授权状态: {status!r}",
                terminal_status=status,
            )
            return

        # CONSUMED：校验消费字段并严格绑定唯一持久领域事件。
        consumed_errors = self._validate_consumed_fields(auth)
        if consumed_errors:
            insp.summary["consumed_mismatch"] += 1
            self._add_auth_mismatch(
                insp, auth, auth_ref, evidence_base, raw_secret_safe,
                consumed_errors[0][0], consumed_errors[0][1],
                terminal_status=status,
            )
            return
        exec_id = str(auth.get("consumed_execution_id"))
        evidence_base["execution_id"] = exec_id
        if len(consumed_by_exec.get(exec_id, [])) > 1:
            insp.summary["consumed_mismatch"] += 1
            self._add_auth_mismatch(
                insp, auth, auth_ref, evidence_base, raw_secret_safe,
                "DUPLICATE_CONSUMED_AUTHORIZATION",
                "同一 execution_id 被多个 CONSUMED 授权行引用，授权消费不唯一。",
                terminal_status=status,
            )
            return
        matching = events_by_exec.get(exec_id, [])
        if not matching:
            insp.summary["consumed_mismatch"] += 1
            self._add_auth_mismatch(
                insp, auth, auth_ref, evidence_base, raw_secret_safe,
                "MISSING_DOMAIN_EVIDENCE",
                "授权已 CONSUMED，但缺少 execution_id 对应的持久领域执行事件；拒绝报告成功。",
                terminal_status=status,
            )
            return
        if len(matching) > 1:
            insp.summary["consumed_mismatch"] += 1
            refs = list(raw_secret_safe)
            for ev in matching:
                refs.append(_raw_ref("knowledge_events", ev["row"], "payload",
                                     event_id=ev["id"], parse_error=ev["parse_error"]))
            self._add_auth_mismatch(
                insp, auth, auth_ref, evidence_base, refs,
                "DUPLICATE_EXECUTION_EVIDENCE",
                f"同一 execution_id 对应 {len(matching)} 个持久执行事件，执行证据不唯一。",
                terminal_status=status, extra_evidence={"event_ids": [ev["id"] for ev in matching]},
            )
            return

        ev = matching[0]
        raw_refs = list(raw_secret_safe)
        raw_refs.append(_raw_ref("knowledge_events", ev["row"], "payload",
                                 event_id=ev["id"], parse_error=ev["parse_error"]))
        ok, event_kind, reason, detail, extra_refs, binding_evidence = self._validate_tool_event_binding(
            auth, ev, nodes_by_id, revisions_by_node, raw_refs,
        )
        if not ok:
            insp.summary["consumed_mismatch"] += 1
            if reason == "CORRUPT_EVENT_PAYLOAD":
                insp.add_limitation(
                    "CORRUPT_EVENT_PAYLOAD", domain="tool",
                    explanation=f"执行事件 {ev['id']} payload 损坏，无法验证授权绑定。",
                    evidence_refs={"event_id": ev["id"], "authorization_ref": auth_ref},
                    coverage="UNVERIFIABLE",
                )
            elif reason == "CORRUPT_REVISION_SNAPSHOT":
                insp.add_limitation(
                    "CORRUPT_REVISION_SNAPSHOT", domain="tool",
                    explanation=f"节点修订快照损坏，无法验证事件 {ev['id']} 的 TRANSITION 边界。",
                    evidence_refs={"event_id": ev["id"], "node_id": ev.get("target_id")},
                    coverage="UNVERIFIABLE",
                )
            insp.add_finding(
                domain="tool", target_type="authorization", target_id=auth_ref,
                classification="AUTHORIZATION_STATE_MISMATCH", severity="CONTRADICTION",
                execution_semantics="AUTHORIZATION_STATE_MISMATCH", coverage="UNVERIFIABLE",
                action="MANUAL_REVIEW",
                evidence_refs={**evidence_base, "event_id": ev["id"],
                               "event_type": ev["event_type"], **binding_evidence},
                raw_evidence_refs=raw_refs,
                replay_assessment=copy.deepcopy(REPLAY_BLOCKED_ASSESSMENT),
                explanation=f"授权已消费但持久领域证据不匹配（{detail}）；拒绝报告成功并需人工调查。",
                limit_reason=reason,
            )
            return

        if event_kind == "NODE_DEPRECATED":
            insp.summary["consumed_state_changed"] += 1
            classification = "COMMITTED"
            execution_semantics = "STATE_CHANGED"
            explanation = "CONSUMED 授权与唯一 NODE_DEPRECATED 事件、节点废弃状态及 TRANSITION 修订一致。"
        else:
            insp.summary["consumed_noop"] += 1
            classification = "NOOP"
            execution_semantics = "NOOP"
            explanation = (
                "CONSUMED 授权与唯一 TOOL_EXECUTION_NOOP 事件一致：节点此前已 DEPRECATED，"
                "本次没有再次改变领域状态，但保留持久执行证据。"
            )
        insp.summary["replay_ready_consumed"] += 1
        insp.add_finding(
            domain="tool", target_type="authorization", target_id=auth_ref,
            classification=classification, severity="INFO",
            execution_semantics=execution_semantics, coverage="FULL", action="NONE",
            evidence_refs={**evidence_base, "event_id": ev["id"],
                           "event_type": ev["event_type"], **binding_evidence},
            raw_evidence_refs=raw_refs,
            replay_assessment=copy.deepcopy(REPLAY_READY_ASSESSMENT),
            explanation=explanation,
        )

    def _validate_auth_baseline(self, auth: dict[str, Any]) -> list[tuple[str, str]]:
        errors: list[tuple[str, str]] = []
        if not _nonempty_str(auth.get("nonce")):
            errors.append(("NONCE_MISSING", "授权 nonce 缺失"))
        if not _nonempty_str(auth.get("tool_name")):
            errors.append(("TOOL_NAME_MISSING", "tool_name 缺失"))
        if auth.get("risk") not in ("MEDIUM", "HIGH_LOCAL"):
            errors.append(("RISK_INVALID", "risk 非法"))
        if auth.get("side_effect_scope") != "INTERNAL_DB":
            errors.append(("SIDE_EFFECT_SCOPE_INVALID", "side_effect_scope 不是 INTERNAL_DB"))
        for col in ("args_hash", "descriptor_hash"):
            if not _nonempty_str(auth.get(col)):
                errors.append((f"{col.upper()}_MISSING", f"{col} 缺失"))
        if auth.get("risk") == "HIGH_LOCAL" and str(auth.get("draft_hash") or "") != "":
            errors.append(("DRAFT_HASH_NOT_EMPTY", "HIGH_LOCAL 授权 draft_hash 必须为空"))
        if auth.get("risk") == "MEDIUM" and not _nonempty_str(auth.get("draft_hash")):
            errors.append(("DRAFT_HASH_MISSING", "MEDIUM 授权 draft_hash 缺失"))
        if not _is_valid_issuer(auth.get("issued_by"), auth.get("risk")):
            errors.append(("ISSUER_INVALID", "issued_by 不是合法签发者"))
        issued_dt = _parse_ts(auth.get("issued_at"))
        expires_dt = _parse_ts(auth.get("expires_at"))
        if issued_dt is None:
            errors.append(("ISSUED_AT_INVALID", "issued_at 非法或缺少时区"))
        if expires_dt is None:
            errors.append(("EXPIRES_AT_INVALID", "expires_at 非法或缺少时区"))
        if issued_dt is not None and expires_dt is not None and expires_dt <= issued_dt:
            errors.append(("EXPIRES_NOT_AFTER_ISSUED", "expires_at 不晚于 issued_at"))
        return errors

    @staticmethod
    def _validate_issued_fields(auth: dict[str, Any]) -> list[tuple[str, str]]:
        errors: list[tuple[str, str]] = []
        if auth.get("consumed_execution_id") not in ("", None) or auth.get("consumed_at") not in ("", None):
            errors.append(("ISSUED_HAS_CONSUMED_FIELDS", "ISSUED 授权不应带消费字段"))
        if (auth.get("cancelled_by") not in ("", None) or auth.get("cancelled_at") not in ("", None)
                or auth.get("cancel_reason") not in ("", None)):
            errors.append(("ISSUED_HAS_CANCELLED_FIELDS", "ISSUED 授权不应带取消字段"))
        return errors

    @staticmethod
    def _validate_cancelled_fields(auth: dict[str, Any]) -> list[tuple[str, str]]:
        errors: list[tuple[str, str]] = []
        if auth.get("consumed_execution_id") not in ("", None) or auth.get("consumed_at") not in ("", None):
            errors.append(("CANCELLED_HAS_CONSUMED_FIELDS", "CANCELLED 授权不应带消费字段"))
        if not _is_human_actor(auth.get("cancelled_by")):
            errors.append(("CANCELLED_BY_INVALID", "cancelled_by 不是合法人类"))
        if _parse_ts(auth.get("cancelled_at")) is None:
            errors.append(("CANCELLED_AT_INVALID", "cancelled_at 非法或缺少时区"))
        if not isinstance(auth.get("cancel_reason"), str):
            errors.append(("CANCEL_REASON_INVALID", "cancel_reason 不是字符串"))
        return errors

    @staticmethod
    def _validate_consumed_fields(auth: dict[str, Any]) -> list[tuple[str, str]]:
        errors: list[tuple[str, str]] = []
        if not _nonempty_str(auth.get("consumed_execution_id")):
            errors.append(("CONSUMED_EXECUTION_ID_MISSING", "CONSUMED 授权缺 consumed_execution_id"))
        if _parse_ts(auth.get("consumed_at")) is None:
            errors.append(("CONSUMED_AT_INVALID", "consumed_at 非法或缺少时区"))
        if (auth.get("cancelled_by") not in ("", None) or auth.get("cancelled_at") not in ("", None)
                or auth.get("cancel_reason") not in ("", None)):
            errors.append(("CONSUMED_HAS_CANCELLED_FIELDS", "CONSUMED 授权不应带取消字段"))
        return errors

    def _add_auth_mismatch(self, insp: _Inspection, auth: dict[str, Any], auth_ref: str,
                           evidence_base: dict[str, Any], raw_refs: list[dict[str, Any]],
                           reason: str, detail: str, *, terminal_status: str,
                           extra_evidence: dict[str, Any] | None = None) -> None:
        evidence = {**evidence_base, **(extra_evidence or {})}
        insp.add_finding(
            domain="tool", target_type="authorization", target_id=auth_ref,
            classification="AUTHORIZATION_STATE_MISMATCH", severity="CONTRADICTION",
            execution_semantics="AUTHORIZATION_STATE_MISMATCH", coverage="UNVERIFIABLE",
            action="MANUAL_REVIEW", evidence_refs=evidence,
            raw_evidence_refs=raw_refs,
            replay_assessment=copy.deepcopy(REPLAY_BLOCKED_ASSESSMENT),
            explanation=f"授权状态/字段与持久证据不一致（{detail}），需人工调查。",
            limit_reason=reason,
        )

    def _validate_tool_event_binding(self, auth: dict[str, Any], ev: dict[str, Any],
                                     nodes_by_id: dict[str, dict[str, Any]],
                                     revisions_by_node: dict[str, list[dict[str, Any]]],
                                     raw_refs: list[dict[str, Any]]):
        def fail(reason: str, detail: str, evidence: dict[str, Any] | None = None):
            return False, None, reason, detail, raw_refs, evidence or {}

        if ev["parse_error"] or not isinstance(ev["payload"], dict):
            return fail("CORRUPT_EVENT_PAYLOAD", "事件 payload 不是可解析 JSON 对象")
        p = ev["payload"]
        evidence: dict[str, Any] = {}
        if p.get("execution_id") != auth.get("consumed_execution_id"):
            return fail("EXECUTION_ID_MISMATCH", "事件 execution_id 与授权消费 execution_id 不一致")
        if ev["event_type"] not in TOOL_EVENT_TYPES:
            return fail("EVENT_TYPE_MISMATCH", f"未知工具执行事件类型: {ev['event_type']}")
        if auth.get("tool_name") != "deprecate_node":
            return fail("UNSUPPORTED_TOOL_EVIDENCE", "F1 只识别内置 deprecate_node 的持久证据")
        if p.get("tool") != auth.get("tool_name"):
            return fail("TOOL_BINDING_MISMATCH", "payload.tool 与授权 tool_name 不一致")
        if p.get("risk") != auth.get("risk"):
            return fail("RISK_BINDING_MISMATCH", "payload.risk 与授权 risk 不一致")
        if p.get("side_effect_scope") != auth.get("side_effect_scope"):
            return fail("SCOPE_BINDING_MISMATCH", "payload.side_effect_scope 与授权不一致")
        if p.get("approved_by") != auth.get("issued_by"):
            return fail("APPROVER_BINDING_MISMATCH", "payload.approved_by 与授权 issued_by 不一致")
        executor = p.get("executor")
        if not _is_executor(executor) or executor != ev.get("actor"):
            return fail("EXECUTOR_BINDING_MISMATCH", "payload.executor 非法或与事件 actor 不一致")
        if ev.get("target_type") != "node":
            return fail("TARGET_TYPE_MISMATCH", "工具执行事件 target_type 不是 node")
        domain_result = p.get("domain_result")
        if not isinstance(domain_result, dict):
            return fail("DOMAIN_RESULT_MISSING", "payload.domain_result 缺失或不是对象")
        node_id = domain_result.get("node_id")
        if not _nonempty_str(node_id) or node_id != ev.get("target_id"):
            return fail("NODE_TARGET_MISMATCH", "domain_result.node_id 与事件 target_id 不一致")
        node = nodes_by_id.get(node_id)
        if node is None:
            return fail("ENTITY_EVIDENCE_MISSING", "事件指向的节点不存在")
        evidence["node_id"] = node_id
        raw_refs.append(_raw_ref("knowledge_nodes", node, "status", node_id=node_id))
        if domain_result.get("node_status") != "DEPRECATED":
            return fail("DOMAIN_NODE_STATUS_MISMATCH", "domain_result.node_status 不是 DEPRECATED")
        if node.get("status") != "DEPRECATED":
            return fail("NODE_STATUS_MISMATCH", "节点当前状态不是 DEPRECATED")
        if domain_result.get("node_version") != node.get("version"):
            return fail("NODE_VERSION_MISMATCH", "domain_result.node_version 与节点版本不一致")
        previous_status = domain_result.get("previous_status")
        if previous_status not in VALID_NODE_STATUSES:
            return fail("PREVIOUS_STATUS_INVALID", "domain_result.previous_status 非法")
        evidence["node_version"] = node.get("version")
        evidence["previous_status"] = previous_status
        if ev["event_type"] == "TOOL_EXECUTION_NOOP":
            if previous_status != "DEPRECATED":
                return fail("NOOP_PREVIOUS_STATUS_MISMATCH",
                            "TOOL_EXECUTION_NOOP 的 previous_status 必须为 DEPRECATED")
            evidence["domain_changed"] = False
            return True, "TOOL_EXECUTION_NOOP", "", "", raw_refs, evidence

        # NODE_DEPRECATED：必须是真实状态迁移 + 唯一匹配 TRANSITION 修订。
        if previous_status == "DEPRECATED":
            return fail("DEPRECATED_PREVIOUS_STATUS_MISMATCH",
                        "NODE_DEPRECATED 的 previous_status 不能是 DEPRECATED")
        matching_revisions = []
        revision_parse_error = False
        for rev in revisions_by_node.get(node_id, []):
            if rev.get("change_type") != "TRANSITION":
                continue
            if rev.get("version") != node.get("version"):
                continue
            if rev.get("actor") != executor:
                continue
            if rev.get("reason") != p.get("reason"):
                continue
            raw_refs.append(_raw_ref(
                "knowledge_node_revisions", rev, "snapshot",
                node_id=node_id, revision_id=rev.get("id"),
            ))
            snap_obj, snap_err = _parse_json_object(rev.get("snapshot"))
            if snap_err:
                revision_parse_error = True
                continue
            if snap_obj.get("version") != node.get("version"):
                continue
            if snap_obj.get("status") != previous_status:
                continue
            matching_revisions.append(rev)
        if revision_parse_error:
            return fail("CORRUPT_REVISION_SNAPSHOT", "TRANSITION 修订快照损坏，无法证明迁移边界")
        if len(matching_revisions) != 1:
            return fail("REVISION_EVIDENCE_MISMATCH",
                        f"匹配的 TRANSITION 修订数量为 {len(matching_revisions)}，必须为 1")
        evidence["revision_id"] = matching_revisions[0].get("id")
        evidence["domain_changed"] = True
        return True, "NODE_DEPRECATED", "", "", raw_refs, evidence

    # ---------------- 知识域通用检查 ----------------
    def _inspect_knowledge(self, insp: _Inspection, snap: _Snapshot, events: list[dict[str, Any]],
                           nodes_by_id: dict[str, dict[str, Any]],
                           revisions_by_node: dict[str, list[dict[str, Any]]],
                           proposal_id_set: set[str]) -> None:
        # 无法归属到 proposal/tool 的损坏事件，在知识域中明确标记为不可验证。
        for ev in events:
            if not ev["parse_error"]:
                continue
            tied_to_proposal = ev["target_type"] == "proposal" and ev["target_id"] in proposal_id_set
            tied_to_tool = ev["event_type"] in TOOL_EVENT_TYPES
            if tied_to_proposal or tied_to_tool:
                continue
            insp.add_finding(
                domain="knowledge", target_type="event", target_id=str(ev["id"]),
                classification="LEGACY_UNVERIFIABLE", severity="UNVERIFIABLE",
                execution_semantics="UNVERIFIABLE", coverage="UNVERIFIABLE",
                action="MANUAL_REVIEW",
                evidence_refs={"event_id": ev["id"], "event_type": ev["event_type"],
                               "target_type": ev["target_type"], "target_id": ev["target_id"]},
                raw_evidence_refs=[_raw_ref("knowledge_events", ev["row"], "payload",
                                            event_id=ev["id"], parse_error=ev["parse_error"])],
                explanation="知识事件 payload 损坏，无法证明其内容或关联。",
                limit_reason="CORRUPT_EVENT_PAYLOAD",
            )
        for node in snap.nodes:
            meta, meta_err = _parse_json_object(node.get("meta"))
            if meta_err:
                insp.add_limitation(
                    "CORRUPT_NODE_META", domain="knowledge",
                    explanation=f"节点 {node.get('id')} 的 meta 无法解析为 JSON 对象。",
                    evidence_refs={"node_id": node.get("id")},
                    coverage="UNVERIFIABLE",
                )
                insp.add_finding(
                    domain="knowledge", target_type="node", target_id=str(node.get("id")),
                    classification="LEGACY_UNVERIFIABLE", severity="UNVERIFIABLE",
                    execution_semantics="UNVERIFIABLE", coverage="UNVERIFIABLE",
                    action="MANUAL_REVIEW",
                    evidence_refs={"node_id": node.get("id"), "parse_error": meta_err},
                    raw_evidence_refs=[_raw_ref("knowledge_nodes", node, "meta",
                                                node_id=node.get("id"), parse_error=meta_err)],
                    explanation="节点 meta 损坏，无法核验其与提议/执行的关联。",
                    limit_reason="CORRUPT_NODE_META",
                )
        for rel in snap.relations:
            meta, meta_err = _parse_json_object(rel.get("meta"))
            if meta_err:
                insp.add_limitation(
                    "CORRUPT_RELATION_META", domain="knowledge",
                    explanation=f"关系 {rel.get('id')} 的 meta 无法解析为 JSON 对象。",
                    evidence_refs={"relation_id": rel.get("id")},
                    coverage="UNVERIFIABLE",
                )
                insp.add_finding(
                    domain="knowledge", target_type="relation", target_id=str(rel.get("id")),
                    classification="LEGACY_UNVERIFIABLE", severity="UNVERIFIABLE",
                    execution_semantics="UNVERIFIABLE", coverage="UNVERIFIABLE",
                    action="MANUAL_REVIEW",
                    evidence_refs={"relation_id": rel.get("id"), "parse_error": meta_err},
                    raw_evidence_refs=[_raw_ref("knowledge_relations", rel, "meta",
                                                relation_id=rel.get("id"), parse_error=meta_err)],
                    explanation="关系 meta 损坏，无法核验其来源与关联。",
                    limit_reason="CORRUPT_RELATION_META",
                )
        # 修订快照损坏（未在上面提议/工具匹配中消费时也要暴露）。
        for rev in snap.revisions:
            _, snap_err = _parse_json_object(rev.get("snapshot"))
            if snap_err:
                insp.add_limitation(
                    "CORRUPT_REVISION_SNAPSHOT", domain="knowledge",
                    explanation=f"节点修订 {rev.get('id')} 的快照损坏。",
                    evidence_refs={"node_id": rev.get("node_id"), "revision_id": rev.get("id")},
                    coverage="UNVERIFIABLE",
                )
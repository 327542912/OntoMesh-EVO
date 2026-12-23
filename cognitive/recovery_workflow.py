"""M6-D3-F2：RecoveryInspector 第二阶段（只读人工恢复工作流）。

F2 设计定稿 v0.2 的实现边界：
- 以 F1 已冻结的 `RecoveryInspector` 为唯一原始检查来源，不修改 F1；
- 生成不可变、内容寻址的恢复报告信封（规范 JSON + SHA-256）；
- 差异比较先判定 COMPARABLE / INCOMPARABLE；不可比时不输出业务差异；
- 跨域关联只使用 F1 可证明键，重复/孤立/缺失证据保持独立，不模糊合并；
- 多次检查时间线只保留观察语义，不把观察差异解释成非法操作/损坏/回滚；
- 人工核对记录是独立的追加式制品，不覆盖原报告/finding，不写领域表；
- 制品存储采用追加式接口；报告生成与持久化状态严格分离；
- 不迁移 schema、不新增数据库表、不读写真实研究库（除非调用方显式只读检查）。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from audit.audit_port import AuditTimestampError, parse_utc_timestamp
from cognitive.recovery_inspector import (
    RecoveryInspector,
    RecoveryReport,
    RecoveryValidationError,
)

CONTRACT_VERSION = "f2-report/1"
REVIEW_CONTRACT_VERSION = "f2-review/1"
CASE_VERSION = "f2-case/1"
INSPECTOR_VERSION = "m6-d3-f1/1"

REVIEW_STATUSES = frozenset({
    "CONFIRMED_FINDING",
    "FALSE_POSITIVE_REPORTED",
    "NEEDS_MORE_EVIDENCE",
    "NO_ACTION",
    "MANUAL_ACTION_RECOMMENDED",
    "UNRECOVERABLE",
    "INSUFFICIENT_EVIDENCE",
})

REPORT_TRUST_BOUNDARY = (
    "report_hash/review_hash 仅检测内容完整性，不证明报告来源、reviewer 身份、时间戳可信或"
    "数据库历史未被篡改；append-only 是逻辑存储约束，不等于物理介质绝对不可篡改。"
)

_REPORT_PAYLOAD_KEYS = frozenset({
    "contract_version", "report_version", "created_at", "inspector_version",
    "schema_version", "database_fingerprint", "scope", "status", "coverage",
    "findings", "summary", "limitations", "recommended_action",
    "source_observation", "snapshot_digest", "implemented_domains", "read_only",
})
_REVIEW_PAYLOAD_KEYS = frozenset({
    "contract_version", "report_id", "finding_id", "reviewer", "reviewed_at",
    "review_status", "reason", "evidence_refs", "supersedes_review_id",
    "advisory_only", "automatic", "executed_by_inspector",
})
_CASE_PAYLOAD_KEYS = frozenset({
    "case_version", "case_id", "report_id", "report_hash", "scope",
    "primary_targets", "links", "f1_snapshot_digest",
    "assessment_status", "assessment_coverage",
})


class RecoveryF2Error(RuntimeError):
    """F2 错误基类。"""

    code = "F2_ERROR"

    def __init__(self, message: str, *, code: str | None = None):
        super().__init__(message)
        if code:
            self.code = code


class ReportIntegrityError(RecoveryF2Error):
    code = "REPORT_INTEGRITY_ERROR"


class ReviewIntegrityError(RecoveryF2Error):
    code = "REVIEW_INTEGRITY_ERROR"


class ReviewValidationError(RecoveryF2Error, ValueError):
    code = "REVIEW_VALIDATION_ERROR"


class ReportNotFoundError(RecoveryF2Error):
    code = "REPORT_NOT_FOUND"


class ReviewNotFoundError(RecoveryF2Error):
    code = "REVIEW_NOT_FOUND"


class ReportIdConflict(RecoveryF2Error):
    code = "REPORT_ID_CONFLICT"


class ReviewAlreadyExists(RecoveryF2Error):
    code = "REVIEW_ALREADY_EXISTS"


class ReviewSupersedesNotFound(RecoveryF2Error):
    code = "REVIEW_SUPERSEDES_NOT_FOUND"


class ReviewSupersedesConflict(RecoveryF2Error):
    code = "REVIEW_SUPERSEDES_CONFLICT"


class ReviewSupersedesMismatch(RecoveryF2Error):
    code = "REVIEW_SUPERSEDES_TARGET_MISMATCH"


class ArtifactStoreError(RecoveryF2Error):
    code = "ARTIFACT_STORE_ERROR"


class ArtifactStoreNotAuthorized(ArtifactStoreError):
    code = "ARTIFACT_STORE_NOT_AUTHORIZED"


# ---------------- 规范 JSON / 时间 / 哈希 ----------------
def _normalize_json_value(value: Any) -> Any:
    """递归规范化为 JSON 安全值：键排序、空值保留为 null、NaN/Inf 拒绝。"""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON 规范化拒绝 NaN/Infinity")
        if value == 0.0:
            return 0.0
        return value
    if isinstance(value, datetime):
        return _format_timestamp(value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value.keys(), key=lambda k: str(k)):
            if not isinstance(key, str):
                raise ValueError("JSON 对象键必须是字符串")
            out[key] = _normalize_json_value(value[key])
        return out
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(v) for v in value]
    raise TypeError(f"不支持的 JSON 值类型: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """F2 唯一规范 JSON：UTF-8、键排序、无多余空白、不转义中文、拒绝 NaN。"""
    normalized = _normalize_json_value(value)
    return json.dumps(
        normalized, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _format_timestamp(value: Any, *, field_name: str = "timestamp") -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise RecoveryValidationError(f"{field_name} 必须是带时区时间")
        dt = value.astimezone(timezone.utc)
    elif isinstance(value, str):
        try:
            dt = parse_utc_timestamp(value)
        except (AuditTimestampError, TypeError, ValueError) as exc:
            raise RecoveryValidationError(f"{field_name} 非法或缺少时区") from exc
    else:
        raise RecoveryValidationError(f"{field_name} 必须是带时区 datetime 或 UTC ISO 字符串")
    return dt.astimezone(timezone.utc).isoformat()


def _normalize_now(now: datetime | str | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, datetime):
        if now.tzinfo is None or now.utcoffset() is None:
            raise RecoveryValidationError("now 必须是带时区 datetime")
        return now.astimezone(timezone.utc)
    if isinstance(now, str):
        try:
            return parse_utc_timestamp(now)
        except (AuditTimestampError, TypeError, ValueError) as exc:
            raise RecoveryValidationError(f"now 非法或缺少时区: {now!r}") from exc
    raise RecoveryValidationError("now 必须是带时区 datetime、UTC ISO 字符串或 None")


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _copy_json(value: Any) -> Any:
    return json.loads(canonical_json(value))


def _deep_freeze_copy(value: Any) -> Any:
    # 对外通过 JSON 深拷贝返回，内部只保留规范字符串；这里用于构造时的安全拷贝。
    return copy.deepcopy(value)


# ---------------- 报告信封 ----------------
@dataclass(frozen=True)
class RecoveryReportEnvelope:
    """不可变恢复报告信封。内部只保存规范 JSON 与身份字段，字段访问均返回拷贝。"""

    _payload_json: str = field(repr=False)
    report_id: str
    report_hash: str

    def _data(self) -> dict[str, Any]:
        return json.loads(self._payload_json)

    def to_dict(self) -> dict[str, Any]:
        data = self._data()
        data["report_id"] = self.report_id
        data["report_hash"] = self.report_hash
        return data

    @property
    def contract_version(self) -> str:
        return self._data()["contract_version"]

    @property
    def report_version(self) -> str:
        return self._data()["report_version"]

    @property
    def created_at(self) -> str:
        return self._data()["created_at"]

    @property
    def inspector_version(self) -> str:
        return self._data()["inspector_version"]

    @property
    def schema_version(self) -> int:
        return self._data()["schema_version"]

    @property
    def database_fingerprint(self) -> str:
        return self._data()["database_fingerprint"]

    @property
    def scope(self) -> str:
        return self._data()["scope"]

    @property
    def status(self) -> str:
        return self._data()["status"]

    @property
    def coverage(self) -> str:
        return self._data()["coverage"]

    @property
    def findings(self) -> list[dict[str, Any]]:
        return self._data()["findings"]

    @property
    def summary(self) -> dict[str, Any]:
        return self._data()["summary"]

    @property
    def limitations(self) -> list[dict[str, Any]]:
        return self._data()["limitations"]

    @property
    def recommended_action(self) -> dict[str, Any]:
        return self._data()["recommended_action"]

    @property
    def source_observation(self) -> dict[str, Any]:
        return self._data()["source_observation"]

    @property
    def snapshot_digest(self) -> str:
        return self._data()["snapshot_digest"]

    @property
    def implemented_domains(self) -> list[str]:
        return self._data()["implemented_domains"]

    @property
    def read_only(self) -> bool:
        return bool(self._data()["read_only"])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecoveryReportEnvelope":
        if not isinstance(data, dict):
            raise ReportIntegrityError("报告必须是 JSON 对象")
        raw = copy.deepcopy(data)
        report_id = raw.pop("report_id", None)
        report_hash = raw.pop("report_hash", None)
        if not isinstance(report_id, str) or not isinstance(report_hash, str):
            raise ReportIntegrityError("报告缺少 report_id/report_hash")
        if set(raw) != set(_REPORT_PAYLOAD_KEYS):
            raise ReportIntegrityError("报告字段集合不符合契约")
        payload_json = canonical_json(raw)
        expected_hash = "sha256:" + _sha256_hex(payload_json)
        if report_hash != expected_hash:
            raise ReportIntegrityError("报告内容哈希不匹配", code="REPORT_INTEGRITY_ERROR")
        expected_id = "rpt_" + expected_hash[len("sha256:"):][:24]
        if report_id != expected_id:
            raise ReportIntegrityError("报告身份与内容哈希不匹配", code="REPORT_INTEGRITY_ERROR")
        return cls(_payload_json=payload_json, report_id=report_id, report_hash=report_hash)


def build_report(f1_report: RecoveryReport | dict[str, Any], *, now: datetime | str | None = None,
                 inspector_version: str = INSPECTOR_VERSION,
                 contract_version: str = CONTRACT_VERSION) -> RecoveryReportEnvelope:
    """从 F1 只读报告构造不可变 F2 报告信封；不访问/不写入数据库。"""
    raw = f1_report.to_dict() if hasattr(f1_report, "to_dict") else copy.deepcopy(f1_report)
    if not isinstance(raw, dict):
        raise RecoveryValidationError("f1_report 必须是 RecoveryReport 或 dict")
    for key in ("report_version", "scope", "status", "coverage", "findings",
                "summary", "limitations", "recommended_action",
                "source_observation", "snapshot_digest", "database_schema_version"):
        if key not in raw:
            raise RecoveryValidationError(f"F1 报告缺少字段: {key}")
    if not isinstance(inspector_version, str) or not inspector_version.strip():
        raise RecoveryValidationError("inspector_version 必须是非空字符串")
    if not isinstance(contract_version, str) or not contract_version.strip():
        raise RecoveryValidationError("contract_version 必须是非空字符串")

    f1_created = raw.get("generated_at")
    if now is not None:
        created_dt = _normalize_now(now)
    elif isinstance(f1_created, str):
        created_dt = _normalize_now(f1_created)
    else:
        raise RecoveryValidationError("缺少显式 now 且 F1 报告无 generated_at")
    created_at = created_dt.isoformat()

    schema_version = raw["database_schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise RecoveryValidationError("database_schema_version 必须是整数")
    snapshot_digest = raw["snapshot_digest"]
    if not isinstance(snapshot_digest, str) or not snapshot_digest:
        raise RecoveryValidationError("snapshot_digest 缺失")
    scope = str(raw["scope"])
    if scope == "all":
        implemented_domains = ["proposal", "tool", "knowledge"]
    elif scope.startswith("proposal:"):
        implemented_domains = ["proposal"]
    elif scope.startswith("tool:"):
        implemented_domains = ["tool"]
    elif scope == "knowledge":
        implemented_domains = ["knowledge"]
    else:
        implemented_domains = []

    payload = {
        "contract_version": contract_version,
        "report_version": str(raw["report_version"]),
        "created_at": created_at,
        "inspector_version": inspector_version,
        "schema_version": schema_version,
        "database_fingerprint": "dbf:sha256:" + snapshot_digest,
        "scope": scope,
        "status": str(raw["status"]),
        "coverage": str(raw["coverage"]),
        "findings": _copy_json(raw["findings"]),
        "summary": _copy_json(raw["summary"]),
        "limitations": _copy_json(raw["limitations"]),
        "recommended_action": _copy_json(raw["recommended_action"]),
        "source_observation": _copy_json(raw["source_observation"]),
        "snapshot_digest": snapshot_digest,
        "implemented_domains": implemented_domains,
        "read_only": True,
    }
    payload_json = canonical_json(payload)
    report_hash = "sha256:" + _sha256_hex(payload_json)
    report_id = "rpt_" + report_hash[len("sha256:"):][:24]
    return RecoveryReportEnvelope(_payload_json=payload_json, report_id=report_id, report_hash=report_hash)


def verify_report(report: RecoveryReportEnvelope | dict[str, Any]) -> bool:
    """校验报告规范内容、哈希与内容寻址 ID；失败抛 ReportIntegrityError。"""
    if isinstance(report, dict):
        RecoveryReportEnvelope.from_dict(report)
        return True
    if not isinstance(report, RecoveryReportEnvelope):
        raise ReportIntegrityError("不是 RecoveryReportEnvelope")
    payload = json.loads(report._payload_json)
    if canonical_json(payload) != report._payload_json:
        raise ReportIntegrityError("报告规范 JSON 不可复现")
    if "report_id" in payload or "report_hash" in payload:
        raise ReportIntegrityError("报告规范负载不得包含身份/哈希字段")
    if set(payload) != set(_REPORT_PAYLOAD_KEYS):
        raise ReportIntegrityError("报告字段集合不符合契约")
    expected_hash = "sha256:" + _sha256_hex(report._payload_json)
    if report.report_hash != expected_hash:
        raise ReportIntegrityError("报告内容哈希不匹配")
    expected_id = "rpt_" + expected_hash[len("sha256:"):][:24]
    if report.report_id != expected_id:
        raise ReportIntegrityError("报告 ID 与报告哈希不匹配")
    return True


# ---------------- 报告比较 ----------------
@dataclass(frozen=True)
class ComparableReportDiff:
    comparability: str
    incomparable_reasons: tuple[str, ...]
    previous_report_id: str | None
    current_report_id: str | None
    snapshot_changed: bool | None
    status_change: dict[str, Any] | None
    coverage_change: dict[str, Any] | None
    finding_changes: tuple[dict[str, Any], ...]
    limitation_changes: tuple[dict[str, Any], ...]
    summary_deltas: dict[str, dict[str, Any]] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparability": self.comparability,
            "incomparable_reasons": list(self.incomparable_reasons),
            "previous_report_id": self.previous_report_id,
            "current_report_id": self.current_report_id,
            "snapshot_changed": self.snapshot_changed,
            "status_change": copy.deepcopy(self.status_change),
            "coverage_change": copy.deepcopy(self.coverage_change),
            "finding_changes": [copy.deepcopy(x) for x in self.finding_changes],
            "limitation_changes": [copy.deepcopy(x) for x in self.limitation_changes],
            "summary_deltas": copy.deepcopy(self.summary_deltas),
        }


def _as_report(value: RecoveryReportEnvelope | dict[str, Any]) -> RecoveryReportEnvelope:
    if isinstance(value, RecoveryReportEnvelope):
        verify_report(value)
        return value
    if isinstance(value, dict):
        return RecoveryReportEnvelope.from_dict(value)
    raise ReportIntegrityError("不是可校验的报告对象")


def compare_reports(previous: RecoveryReportEnvelope | dict[str, Any],
                    current: RecoveryReportEnvelope | dict[str, Any]) -> ComparableReportDiff:
    """先校验完整性与可比性，再输出中性观察差异；不可比时不输出业务差异。"""
    prev_obj: RecoveryReportEnvelope | None = None
    curr_obj: RecoveryReportEnvelope | None = None
    prev_id = previous.get("report_id") if isinstance(previous, dict) else getattr(previous, "report_id", None)
    curr_id = current.get("report_id") if isinstance(current, dict) else getattr(current, "report_id", None)
    reasons: list[str] = []
    try:
        prev_obj = _as_report(previous)
    except ReportIntegrityError:
        reasons.append("REPORT_INTEGRITY_INVALID")
    try:
        curr_obj = _as_report(current)
    except ReportIntegrityError:
        reasons.append("REPORT_INTEGRITY_INVALID")
    if reasons:
        # 去重原因，保持稳定顺序
        return ComparableReportDiff(
            comparability="INCOMPARABLE",
            incomparable_reasons=tuple(dict.fromkeys(reasons)),
            previous_report_id=prev_id if isinstance(prev_id, str) else None,
            current_report_id=curr_id if isinstance(curr_id, str) else None,
            snapshot_changed=None,
            status_change=None, coverage_change=None,
            finding_changes=(), limitation_changes=(), summary_deltas=None,
        )
    assert prev_obj is not None and curr_obj is not None
    if prev_obj.contract_version != curr_obj.contract_version:
        reasons.append("CONTRACT_VERSION_MISMATCH")
    if prev_obj.report_version != curr_obj.report_version:
        reasons.append("REPORT_VERSION_MISMATCH")
    if prev_obj.inspector_version != curr_obj.inspector_version:
        reasons.append("INSPECTOR_VERSION_MISMATCH")
    if prev_obj.schema_version != curr_obj.schema_version:
        reasons.append("SCHEMA_VERSION_MISMATCH")
    if prev_obj.scope != curr_obj.scope:
        reasons.append("SCOPE_MISMATCH")
    if prev_obj.implemented_domains != curr_obj.implemented_domains:
        reasons.append("COVERAGE_DOMAIN_MISMATCH")
    if reasons:
        return ComparableReportDiff(
            comparability="INCOMPARABLE",
            incomparable_reasons=tuple(reasons),
            previous_report_id=prev_obj.report_id,
            current_report_id=curr_obj.report_id,
            snapshot_changed=prev_obj.database_fingerprint != curr_obj.database_fingerprint,
            status_change=None, coverage_change=None,
            finding_changes=(), limitation_changes=(), summary_deltas=None,
        )

    status_change = {
        "observation": "STATUS_UNCHANGED" if prev_obj.status == curr_obj.status else "STATUS_CHANGED",
        "previous": prev_obj.status,
        "current": curr_obj.status,
    }
    coverage_change = {
        "observation": "COVERAGE_UNCHANGED" if prev_obj.coverage == curr_obj.coverage else "COVERAGE_CHANGED",
        "previous": prev_obj.coverage,
        "current": curr_obj.coverage,
    }
    prev_findings = {f["finding_id"]: f for f in prev_obj.findings}
    curr_findings = {f["finding_id"]: f for f in curr_obj.findings}
    finding_changes: list[dict[str, Any]] = []
    for fid in sorted(set(prev_findings) | set(curr_findings)):
        p = prev_findings.get(fid)
        c = curr_findings.get(fid)
        if p is None and c is not None:
            change = "APPEARED"
            sample = c
        elif p is not None and c is None:
            change = "DISAPPEARED"
            sample = p
        elif canonical_json(p) == canonical_json(c):
            change = "UNCHANGED"
            sample = c
        else:
            change = "CHANGED"
            sample = c
        finding_changes.append({
            "change": change,
            "finding_id": fid,
            "domain": sample.get("domain"),
            "classification": sample.get("classification"),
            "severity": sample.get("severity"),
            "limit_reason": sample.get("limit_reason", ""),
        })
    finding_changes.sort(key=lambda x: (x["finding_id"], x["change"]))

    prev_lims = {canonical_json(x): x for x in prev_obj.limitations}
    curr_lims = {canonical_json(x): x for x in curr_obj.limitations}
    limitation_changes: list[dict[str, Any]] = []
    for key in sorted(set(prev_lims) | set(curr_lims)):
        p = prev_lims.get(key)
        c = curr_lims.get(key)
        if p is None:
            change = "ADDED"
            sample = c
        elif c is None:
            change = "REMOVED"
            sample = p
        else:
            change = "UNCHANGED"
            sample = c
        limitation_changes.append({
            "change": change,
            "code": sample.get("code"),
            "domain": sample.get("domain"),
            "scope": sample.get("scope"),
        })
    limitation_changes.sort(key=lambda x: (x["code"] or "", x["domain"] or "", x["scope"] or "", x["change"]))

    prev_summary = prev_obj.summary
    curr_summary = curr_obj.summary
    summary_deltas: dict[str, dict[str, Any]] = {}
    for key in sorted(set(prev_summary) | set(curr_summary)):
        pv = prev_summary.get(key)
        cv = curr_summary.get(key)
        delta = (cv - pv) if isinstance(cv, (int, float)) and isinstance(pv, (int, float)) else None
        summary_deltas[key] = {"previous": pv, "current": cv, "delta": delta}

    return ComparableReportDiff(
        comparability="COMPARABLE",
        incomparable_reasons=(),
        previous_report_id=prev_obj.report_id,
        current_report_id=curr_obj.report_id,
        snapshot_changed=prev_obj.database_fingerprint != curr_obj.database_fingerprint,
        status_change=status_change,
        coverage_change=coverage_change,
        finding_changes=tuple(finding_changes),
        limitation_changes=tuple(limitation_changes),
        summary_deltas=summary_deltas,
    )


# ---------------- 跨域可证明键关联 ----------------
@dataclass(frozen=True)
class RecoveryCase:
    _payload_json: str = field(repr=False)
    case_id: str

    def _data(self) -> dict[str, Any]:
        return json.loads(self._payload_json)

    @property
    def report_id(self) -> str:
        return self._data()["report_id"]

    @property
    def report_hash(self) -> str:
        return self._data()["report_hash"]

    @property
    def scope(self) -> str:
        return self._data()["scope"]

    @property
    def primary_targets(self) -> list[dict[str, Any]]:
        return self._data()["primary_targets"]

    @property
    def links(self) -> list[dict[str, Any]]:
        return self._data()["links"]

    @property
    def f1_snapshot_digest(self) -> str:
        return self._data()["f1_snapshot_digest"]

    @property
    def assessment_status(self) -> str:
        return self._data()["assessment_status"]

    @property
    def assessment_coverage(self) -> str:
        return self._data()["assessment_coverage"]

    def to_dict(self) -> dict[str, Any]:
        data = self._data()
        data["case_id"] = self.case_id
        return data


def _link_kind_for_finding(finding: dict[str, Any]) -> tuple[str, dict[str, Any] | None, list[str]]:
    domain = finding.get("domain")
    classification = finding.get("classification")
    limit_reason = finding.get("limit_reason", "")
    ev = finding.get("evidence_refs") or {}
    keys: dict[str, Any] = {}
    for name in ("proposal_id", "execution_id", "node_id", "relation_id",
                 "revision_id", "authorization_ref", "event_id"):
        value = ev.get(name)
        if isinstance(value, str) and value:
            keys[name] = value
    missing: list[str] = []

    if domain == "tool":
        if limit_reason == "ORPHAN_EXECUTION_EVIDENCE":
            return "ORPHAN_EVIDENCE", keys or None, []
        if limit_reason in ("DUPLICATE_EXECUTION_EVIDENCE", "DUPLICATE_CONSUMED_AUTHORIZATION"):
            return "AMBIGUOUS_LINK", keys or None, []
        if classification in ("COMMITTED", "NOOP"):
            required = ("execution_id", "node_id", "authorization_ref")
            missing = [k for k in required if k not in keys]
            if missing:
                return "MISSING_LINK", keys or None, missing
            return "VERIFIED_LINK", {k: keys[k] for k in required}, []
        if limit_reason in ("MISSING_DOMAIN_EVIDENCE", "PAYLOAD_BINDING_MISMATCH",
                            "LEGACY_EVENT_NO_EXECUTION_LINK"):
            return "MISSING_LINK", keys or None, ["persistent_binding_key"]
        return "AMBIGUOUS_LINK", keys or None, []

    if domain == "proposal":
        if classification == "COMMITTED":
            # 只有 F1 验证通过且显式键齐全的实体/修订/关系键才进入 VERIFIED_LINK。
            if not keys.get("proposal_id"):
                return "MISSING_LINK", keys or None, ["proposal_id"]
            for entity_key in ("relation_id", "revision_id", "node_id"):
                if keys.get(entity_key):
                    return "VERIFIED_LINK", {
                        "proposal_id": keys["proposal_id"],
                        entity_key: keys[entity_key],
                    }, []
            return "MISSING_LINK", keys or None, ["explicit_entity_key"]
        if classification in ("PENDING_UNVERIFIABLE_HISTORY", "LEGACY_UNVERIFIABLE"):
            return "MISSING_LINK", keys or None, ["persistent_terminal_link"]
        if classification in ("LEGACY_INCONSISTENT", "PROPOSAL_STATE_INCONSISTENT"):
            return "AMBIGUOUS_LINK", keys or None, []
        if classification == "REJECTED_VERIFIED":
            return "UNRELATED", keys or None, []
        if classification in ("APPLY_FAILED_NO_CHANGE",):
            return "UNRELATED", keys or None, []
        return "MISSING_LINK", keys or None, ["comparison_not_verified"]

    # knowledge 域或未知域：不臆造跨域关联。
    if not keys:
        return "MISSING_LINK", None, ["explicit_persistent_key"]
    return "AMBIGUOUS_LINK", keys, []


def build_recovery_case(report: RecoveryReportEnvelope | dict[str, Any]) -> RecoveryCase:
    envelope = _as_report(report)
    primary_targets: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    for finding in envelope.findings:
        fid = finding["finding_id"]
        ev = finding.get("evidence_refs") or {}
        for key_name in ("proposal_id", "execution_id", "node_id", "relation_id",
                         "revision_id", "authorization_ref", "event_id"):
            value = ev.get(key_name)
            if isinstance(value, str) and value:
                target = {"type": key_name, "id": value}
                sig = canonical_json(target)
                if sig not in seen_targets:
                    seen_targets.add(sig)
                    primary_targets.append(target)
        link_kind, correlation_key, missing_keys = _link_kind_for_finding(finding)
        if link_kind == "MISSING_LINK":
            # 关联键缺失时不把部分键包装成可关联键；原始 evidence_refs 仍保留供人工核对。
            correlation_key = None
        link_payload = {
            "finding_id": fid,
            "domain": finding.get("domain"),
            "classification": finding.get("classification"),
            "link_kind": link_kind,
            "correlation_key": correlation_key,
            "missing_keys": missing_keys,
            "target": {
                "type": finding.get("target_type"),
                "id": finding.get("target_id"),
            },
            "evidence_refs": _copy_json(finding.get("evidence_refs") or {}),
            "raw_evidence_refs": _copy_json(finding.get("raw_evidence_refs") or []),
        }
        link_id = "lnk_" + _sha256_hex(canonical_json(link_payload))[:24]
        link_payload["link_id"] = link_id
        links.append(link_payload)
    primary_targets.sort(key=lambda x: (x["type"], x["id"]))
    links.sort(key=lambda x: (x["link_kind"], x["finding_id"], x["link_id"]))
    scope = envelope.scope
    case_id = "case_" + _sha256_hex(canonical_json({
        "case_version": CASE_VERSION, "scope": scope,
        "implemented_domains": envelope.implemented_domains,
    }))[:24]
    payload = {
        "case_version": CASE_VERSION,
        "case_id": case_id,
        "report_id": envelope.report_id,
        "report_hash": envelope.report_hash,
        "scope": scope,
        "primary_targets": primary_targets,
        "links": links,
        "f1_snapshot_digest": envelope.snapshot_digest,
        "assessment_status": envelope.status,
        "assessment_coverage": envelope.coverage,
    }
    return RecoveryCase(_payload_json=canonical_json(payload), case_id=case_id)


class RecoveryCaseBuilder:
    @staticmethod
    def from_report(report: RecoveryReportEnvelope | dict[str, Any]) -> RecoveryCase:
        return build_recovery_case(report)


# ---------------- 人工核对记录 ----------------
@dataclass(frozen=True)
class ManualReviewRecord:
    _payload_json: str = field(repr=False)
    review_id: str
    review_hash: str

    def _data(self) -> dict[str, Any]:
        return json.loads(self._payload_json)

    def to_dict(self) -> dict[str, Any]:
        data = self._data()
        data["review_id"] = self.review_id
        data["review_hash"] = self.review_hash
        return data

    @property
    def report_id(self) -> str:
        return self._data()["report_id"]

    @property
    def finding_id(self) -> str | None:
        return self._data()["finding_id"]

    @property
    def reviewer(self) -> str:
        return self._data()["reviewer"]

    @property
    def reviewed_at(self) -> str:
        return self._data()["reviewed_at"]

    @property
    def review_status(self) -> str:
        return self._data()["review_status"]

    @property
    def reason(self) -> str:
        return self._data()["reason"]

    @property
    def evidence_refs(self) -> Any:
        return self._data()["evidence_refs"]

    @property
    def supersedes_review_id(self) -> str | None:
        return self._data()["supersedes_review_id"]

    @property
    def advisory_only(self) -> bool:
        return bool(self._data()["advisory_only"])

    @property
    def automatic(self) -> bool:
        return bool(self._data()["automatic"])

    @property
    def executed_by_inspector(self) -> bool:
        return bool(self._data()["executed_by_inspector"])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ManualReviewRecord":
        if not isinstance(data, dict):
            raise ReviewIntegrityError("人工核对记录必须是 JSON 对象")
        raw = copy.deepcopy(data)
        rid = raw.pop("review_id", None)
        rhash = raw.pop("review_hash", None)
        if not isinstance(rid, str) or not isinstance(rhash, str):
            raise ReviewIntegrityError("人工核对记录缺少 review_id/review_hash")
        if set(raw) != set(_REVIEW_PAYLOAD_KEYS):
            raise ReviewIntegrityError("人工核对记录字段集合不符合契约")
        payload_json = canonical_json(raw)
        expected_hash = "sha256:" + _sha256_hex(payload_json)
        if rhash != expected_hash:
            raise ReviewIntegrityError("人工核对记录哈希不匹配")
        expected_id = "rev_" + expected_hash[len("sha256:"):][:24]
        if rid != expected_id:
            raise ReviewIntegrityError("人工核对记录 ID 与哈希不匹配")
        return cls(_payload_json=payload_json, review_id=rid, review_hash=rhash)


def build_manual_review(*, report_id: str, finding_id: str | None,
                        reviewer: str, reviewed_at: datetime | str,
                        review_status: str, reason: str, evidence_refs: Any,
                        supersedes_review_id: str | None = None,
                        contract_version: str = REVIEW_CONTRACT_VERSION) -> ManualReviewRecord:
    if not isinstance(report_id, str) or not report_id.strip():
        raise ReviewValidationError("report_id 必须是非空字符串")
    if finding_id is not None and (not isinstance(finding_id, str) or not finding_id.strip()):
        raise ReviewValidationError("finding_id 必须是非空字符串或 null")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ReviewValidationError("reviewer 必须是非空人类标识")
    if not isinstance(review_status, str) or review_status not in REVIEW_STATUSES:
        raise ReviewValidationError(f"非法 review_status: {review_status!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ReviewValidationError("reason 必须非空")
    if supersedes_review_id is not None and (
            not isinstance(supersedes_review_id, str) or not supersedes_review_id.strip()):
        raise ReviewValidationError("supersedes_review_id 必须是非空字符串或 null")
    reviewed_at_s = _format_timestamp(reviewed_at, field_name="reviewed_at")
    try:
        normalized_evidence = _copy_json(evidence_refs)
    except (TypeError, ValueError) as exc:
        raise ReviewValidationError(f"evidence_refs 不可 JSON 序列化: {exc}") from exc
    payload = {
        "contract_version": contract_version,
        "report_id": report_id,
        "finding_id": finding_id,
        "reviewer": reviewer,
        "reviewed_at": reviewed_at_s,
        "review_status": review_status,
        "reason": reason,
        "evidence_refs": normalized_evidence,
        "supersedes_review_id": supersedes_review_id,
        "advisory_only": True,
        "automatic": False,
        "executed_by_inspector": False,
    }
    payload_json = canonical_json(payload)
    review_hash = "sha256:" + _sha256_hex(payload_json)
    review_id = "rev_" + review_hash[len("sha256:"):][:24]
    return ManualReviewRecord(_payload_json=payload_json, review_id=review_id, review_hash=review_hash)


def verify_review(record: ManualReviewRecord | dict[str, Any]) -> bool:
    if isinstance(record, dict):
        ManualReviewRecord.from_dict(record)
        return True
    if not isinstance(record, ManualReviewRecord):
        raise ReviewIntegrityError("不是 ManualReviewRecord")
    payload = json.loads(record._payload_json)
    if canonical_json(payload) != record._payload_json:
        raise ReviewIntegrityError("人工记录规范 JSON 不可复现")
    if "review_id" in payload or "review_hash" in payload:
        raise ReviewIntegrityError("人工记录规范负载不得包含身份/哈希字段")
    if set(payload) != set(_REVIEW_PAYLOAD_KEYS):
        raise ReviewIntegrityError("人工记录字段集合不符合契约")
    expected_hash = "sha256:" + _sha256_hex(record._payload_json)
    if record.review_hash != expected_hash:
        raise ReviewIntegrityError("人工记录哈希不匹配")
    expected_id = "rev_" + expected_hash[len("sha256:"):][:24]
    if record.review_id != expected_id:
        raise ReviewIntegrityError("人工记录 ID 与哈希不匹配")
    if payload.get("advisory_only") is not True or payload.get("automatic") is not False \
            or payload.get("executed_by_inspector") is not False:
        raise ReviewIntegrityError("人工记录隔离标志被篡改")
    return True


# ---------------- Append-only 制品存储 ----------------
class RecoveryArtifactStore(Protocol):
    def append_report(self, report: RecoveryReportEnvelope) -> RecoveryReportEnvelope: ...
    def get_report(self, report_id: str) -> RecoveryReportEnvelope | None: ...
    def list_reports(self) -> list[RecoveryReportEnvelope]: ...
    def append_review(self, review: ManualReviewRecord) -> ManualReviewRecord: ...
    def get_review(self, review_id: str) -> ManualReviewRecord | None: ...
    def list_reviews(self, report_id: str | None = None) -> list[ManualReviewRecord]: ...


class InMemoryRecoveryArtifactStore:
    """追加式制品存储参考实现；仅使用内存，不触碰领域数据库。"""

    append_only = True

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._reports: dict[str, RecoveryReportEnvelope] = {}
        self._report_order: list[str] = []
        self._reviews: dict[str, ManualReviewRecord] = {}
        self._review_order: list[str] = []
        self._superseded_by: dict[str, str] = {}

    def append_report(self, report: RecoveryReportEnvelope | dict[str, Any]) -> RecoveryReportEnvelope:
        env = _as_report(report)
        with self._lock:
            existing = self._reports.get(env.report_id)
            if existing is not None:
                if existing.report_hash == env.report_hash and existing._payload_json == env._payload_json:
                    return existing
                raise ReportIdConflict("同一 report_id 不能对应不同报告内容")
            self._reports[env.report_id] = env
            self._report_order.append(env.report_id)
            return env

    def get_report(self, report_id: str) -> RecoveryReportEnvelope | None:
        with self._lock:
            return self._reports.get(report_id)

    def list_reports(self) -> list[RecoveryReportEnvelope]:
        with self._lock:
            return [self._reports[rid] for rid in self._report_order]

    def append_review(self, review: ManualReviewRecord | dict[str, Any]) -> ManualReviewRecord:
        rec = review
        if isinstance(rec, dict):
            rec = ManualReviewRecord.from_dict(rec)
        elif not isinstance(rec, ManualReviewRecord):
            raise ReviewIntegrityError("不是 ManualReviewRecord")
        verify_review(rec)
        with self._lock:
            if rec.review_id in self._reviews:
                raise ReviewAlreadyExists("人工核对记录 ID 已存在；append-only 不允许覆盖")
            sid = rec.supersedes_review_id
            if sid is not None:
                if sid == rec.review_id:
                    raise ReviewSupersedesConflict("人工核对记录不能自我替代")
                target = self._reviews.get(sid)
                if target is None:
                    raise ReviewSupersedesNotFound("被替代的人工核对记录不存在")
                if target.report_id != rec.report_id or target.finding_id != rec.finding_id:
                    raise ReviewSupersedesMismatch("替代记录必须与被替代记录指向同一报告/finding")
                if sid in self._superseded_by:
                    raise ReviewSupersedesConflict(
                        "该人工核对记录已有替代记录，不允许并发分叉产生矛盾替代链"
                    )
                self._superseded_by[sid] = rec.review_id
            self._reviews[rec.review_id] = rec
            self._review_order.append(rec.review_id)
            return rec

    def get_review(self, review_id: str) -> ManualReviewRecord | None:
        with self._lock:
            return self._reviews.get(review_id)

    def list_reviews(self, report_id: str | None = None) -> list[ManualReviewRecord]:
        with self._lock:
            rows = [self._reviews[rid] for rid in self._review_order]
        if report_id is not None:
            rows = [r for r in rows if r.report_id == report_id]
        return rows


def record_manual_review(store: RecoveryArtifactStore, *, report_id: str,
                         finding_id: str | None, reviewer: str,
                         reviewed_at: datetime | str, review_status: str,
                         reason: str, evidence_refs: Any,
                         supersedes_review_id: str | None = None) -> ManualReviewRecord:
    """向独立制品存储追加人工核对记录；不访问、不写领域数据库。"""
    if store is None:
        raise ArtifactStoreNotAuthorized("未提供 append-only 制品存储")
    report = store.get_report(report_id)
    if report is None:
        raise ReportNotFoundError("被核对报告不存在")
    verify_report(report)
    if finding_id is not None:
        valid_ids = {f.get("finding_id") for f in report.findings}
        if finding_id not in valid_ids:
            raise ReviewValidationError("finding_id 不属于指定报告")
    record = build_manual_review(
        report_id=report_id, finding_id=finding_id, reviewer=reviewer,
        reviewed_at=reviewed_at, review_status=review_status, reason=reason,
        evidence_refs=evidence_refs, supersedes_review_id=supersedes_review_id,
    )
    return store.append_review(record)


# ---------------- 时间线 ----------------
class RecoveryTimeline:
    """同一 scope/案件的只读观察时间线；只追加报告引用，不改变报告或业务状态。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._reports: list[RecoveryReportEnvelope] = []
        self._events: list[dict[str, Any]] = []

    def append_report(self, report: RecoveryReportEnvelope | dict[str, Any]) -> dict[str, Any]:
        env = _as_report(report)
        with self._lock:
            prev = self._reports[-1] if self._reports else None
            if prev is None:
                observation = "FIRST_OBSERVED"
                comparability = "COMPARABLE"
                reasons: list[str] = []
                diff_payload: dict[str, Any] | None = None
            else:
                diff = compare_reports(prev, env)
                comparability = diff.comparability
                reasons = list(diff.incomparable_reasons)
                if comparability != "COMPARABLE":
                    observation = "INCOMPARABLE"
                    diff_payload = {
                        "comparability": "INCOMPARABLE",
                        "incomparable_reasons": reasons,
                        "business_delta_suppressed": True,
                    }
                else:
                    diff_payload = diff.to_dict()
                    if prev.status != env.status or prev.coverage != env.coverage:
                        observation = "OBSERVED_STATUS_CHANGE"
                    elif _only_temporal_lifecycle(prev, env):
                        observation = "OBSERVED_TEMPORAL_LIFECYCLE_CHANGE"
                    elif _finding_classes(prev) != _finding_classes(env):
                        observation = "OBSERVED_FINDING_CHANGE"
                    elif prev.limitations != env.limitations:
                        observation = "OBSERVED_LIMITATION_CHANGE"
                    elif prev.findings != env.findings or prev.summary != env.summary:
                        observation = "OBSERVED_FINDING_CHANGE"
                    else:
                        observation = "NO_CHANGE"
            event_payload = {
                "observation": observation,
                "report_id": env.report_id,
                "previous_report_id": prev.report_id if prev else None,
                "report_hash": env.report_hash,
                "previous_report_hash": prev.report_hash if prev else None,
                "observed_at": env.created_at,
                "comparability": comparability,
                "incomparable_reasons": reasons,
                "observed_status": env.status,
                "observed_coverage": env.coverage,
                "observed_finding_classes": sorted(_finding_classes(env)),
                "observed_delta": diff_payload,
            }
            event_id = "evt_" + _sha256_hex(canonical_json(event_payload))[:24]
            event_payload["event_id"] = event_id
            self._reports.append(env)
            self._events.append(event_payload)
            return copy.deepcopy(event_payload)

    @property
    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._events)

    @property
    def reports(self) -> list[RecoveryReportEnvelope]:
        with self._lock:
            return list(self._reports)


def _finding_classes(report: RecoveryReportEnvelope) -> set[str]:
    return {str(f.get("classification")) for f in report.findings}


def _only_temporal_lifecycle(prev: RecoveryReportEnvelope, curr: RecoveryReportEnvelope) -> bool:
    prev_classes = _finding_classes(prev)
    curr_classes = _finding_classes(curr)
    if prev_classes == curr_classes:
        return False
    diff_classes = prev_classes ^ curr_classes
    if not diff_classes <= {"AUTHORIZATION_ISSUED", "AUTHORIZATION_EXPIRED"}:
        return False
    # 除生命周期 finding 外，其他 findings/limitations/summary 必须不变。
    def strip_lifecycle(fs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [f for f in fs if f.get("classification") not in
                {"AUTHORIZATION_ISSUED", "AUTHORIZATION_EXPIRED"}]
    return (strip_lifecycle(prev.findings) == strip_lifecycle(curr.findings)
            and prev.limitations == curr.limitations
            and prev.summary == curr.summary)


# ---------------- 人工处置边界 ----------------
_CORRUPT_LIMITS = frozenset({
    "SCHEMA_PRE_A2", "TABLE_MISSING_PRE_E1", "TABLE_MISSING_KNOWLEDGE_PROPOSALS",
    "CORRUPT_EVENT_PAYLOAD", "CORRUPT_RESULT_JSON", "CORRUPT_PROPOSAL_PAYLOAD",
    "CORRUPT_NODE_META", "CORRUPT_RELATION_META", "CORRUPT_REVISION_SNAPSHOT",
    "CORRUPT_FAILURE_EVIDENCE", "FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE",
})


def disposition_for_finding(finding: dict[str, Any]) -> dict[str, Any]:
    classification = finding.get("classification")
    limit_reason = finding.get("limit_reason", "")
    if classification == "APPLY_FAILED_NO_CHANGE":
        disposition = "MANUAL_RETRY_NEW_ATTEMPT"
        scope = "HUMAN_NEW_ATTEMPT_ONLY"
        boundary = "完整失败审计、领域状态未变；只能由人类通过受控入口创建新 attempt/新授权，检查器不重试。"
    elif classification in ("PENDING_UNVERIFIABLE_HISTORY", "LEGACY_UNVERIFIABLE"):
        disposition = "INSUFFICIENT_EVIDENCE"
        scope = "MANUAL_DOMAIN_CHECK"
        boundary = "缺少可证明的历史/关联证据；不补写事件、不宣称已回滚、不降级为 CLEAN。"
    elif classification in ("AUTHORIZATION_STATE_MISMATCH", "PROPOSAL_STATE_INCONSISTENT", "LEGACY_INCONSISTENT"):
        disposition = "MANUAL_DOMAIN_CHECK"
        scope = "HUMAN_INVESTIGATION"
        boundary = "状态或证据关系矛盾；优先人工比对原始证据，禁止自动重放/覆盖状态/重新审批。"
    elif classification == "REJECTED_VERIFIED":
        disposition = "NO_ACTION"
        scope = "NONE"
        boundary = "拒绝路径证据一致，无实体副作用；仅可人工留档。"
    elif classification in ("COMMITTED", "NOOP", "AUTHORIZATION_ISSUED", "AUTHORIZATION_EXPIRED", "AUTHORIZATION_CANCELLED"):
        disposition = "NO_ACTION"
        scope = "NONE"
        boundary = "F1 只读观察已给出对应语义；检查器不自动执行进一步恢复操作。"
    elif limit_reason in _CORRUPT_LIMITS or classification == "LEGACY_UNVERIFIABLE":
        disposition = "BLOCKED_BY_MISSING_EVIDENCE"
        scope = "MANUAL_ENVIRONMENT_CHECK"
        boundary = "证据/环境不完整；保留 limitation 与原始证据定位，禁止自动迁移或补全历史。"
    else:
        disposition = "UNRECOVERABLE_OR_MANUAL_ESCALATION"
        scope = "MANUAL_ESCALATION"
        boundary = "无法建立唯一可证明恢复路径；保留原始证据并由人工升级处理，不猜测性修复。"
    return {
        "finding_id": finding.get("finding_id"),
        "domain": finding.get("domain"),
        "classification": classification,
        "limit_reason": limit_reason,
        "disposition": disposition,
        "manual_review_scope": scope,
        "boundary": boundary,
        "requires_user_action": disposition != "NO_ACTION",
        "automatic": False,
        "executed_by_inspector": False,
    }


def disposition_for_report(report: RecoveryReportEnvelope | dict[str, Any]) -> dict[str, Any]:
    env = _as_report(report)
    items = [disposition_for_finding(f) for f in env.findings]
    report_level: list[dict[str, Any]] = []
    for lim in env.limitations:
        code = lim.get("code")
        if code in _CORRUPT_LIMITS or code == "DOMAIN_NOT_IMPLEMENTED":
            report_level.append({
                "code": code,
                "domain": lim.get("domain"),
                "disposition": "BLOCKED_BY_MISSING_EVIDENCE" if code != "DOMAIN_NOT_IMPLEMENTED" else "INSUFFICIENT_EVIDENCE",
                "manual_review_scope": "MANUAL_ENVIRONMENT_CHECK",
                "boundary": "该域/证据未实现或不可观测；不能把缺失视为无异常。",
                "automatic": False,
                "executed_by_inspector": False,
            })
    if not items and not report_level and env.coverage != "FULL":
        report_level.append({
            "code": "COVERAGE_NOT_FULL",
            "domain": "report",
            "disposition": "BLOCKED_BY_MISSING_EVIDENCE",
            "manual_review_scope": "MANUAL_ENVIRONMENT_CHECK",
            "boundary": "报告覆盖不完整，不能得出清洁结论。",
            "automatic": False,
            "executed_by_inspector": False,
        })
    report_disposition = "NO_ACTION"
    dispositions = {item["disposition"] for item in items + report_level}
    if "UNRECOVERABLE_OR_MANUAL_ESCALATION" in dispositions:
        report_disposition = "UNRECOVERABLE_OR_MANUAL_ESCALATION"
    elif "MANUAL_DOMAIN_CHECK" in dispositions:
        report_disposition = "MANUAL_DOMAIN_CHECK"
    elif "MANUAL_RETRY_NEW_ATTEMPT" in dispositions:
        report_disposition = "MANUAL_RETRY_NEW_ATTEMPT"
    elif "BLOCKED_BY_MISSING_EVIDENCE" in dispositions:
        report_disposition = "BLOCKED_BY_MISSING_EVIDENCE"
    elif "INSUFFICIENT_EVIDENCE" in dispositions:
        report_disposition = "INSUFFICIENT_EVIDENCE"
    return {
        "report_id": env.report_id,
        "report_hash": env.report_hash,
        "status": env.status,
        "coverage": env.coverage,
        "disposition": report_disposition,
        "items": items,
        "limitations_boundary": report_level,
        "automatic": False,
        "executed_by_inspector": False,
        "trust_boundary": REPORT_TRUST_BOUNDARY,
    }


# ---------------- 报告发布与 Workflow ----------------
@dataclass(frozen=True)
class ReportPublicationResult:
    report_id: str
    report_hash: str
    generation_status: str
    persistence_status: str
    persisted: bool
    error_code: str | None = None
    error_message: str | None = None
    report: RecoveryReportEnvelope | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "report_hash": self.report_hash,
            "generation_status": self.generation_status,
            "persistence_status": self.persistence_status,
            "persisted": self.persisted,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


def publish_report(report: RecoveryReportEnvelope | dict[str, Any],
                   store: RecoveryArtifactStore | None) -> ReportPublicationResult:
    """发布报告到 append-only 制品存储；失败绝不宣称 PERSISTED。"""
    env = _as_report(report)
    if store is None:
        return ReportPublicationResult(
            report_id=env.report_id, report_hash=env.report_hash,
            generation_status="GENERATED", persistence_status="NOT_REQUESTED",
            persisted=False, report=env,
        )
    try:
        store.append_report(env)
    except ArtifactStoreError as exc:
        return ReportPublicationResult(
            report_id=env.report_id, report_hash=env.report_hash,
            generation_status="GENERATED", persistence_status="PERSIST_FAILED",
            persisted=False, error_code=exc.code, error_message=str(exc), report=env,
        )
    except Exception as exc:  # noqa: BLE001 - 存储失败必须显式返回状态，不伪装成功
        return ReportPublicationResult(
            report_id=env.report_id, report_hash=env.report_hash,
            generation_status="GENERATED", persistence_status="PERSIST_FAILED",
            persisted=False, error_code="ARTIFACT_STORE_WRITE_FAILED",
            error_message=f"{type(exc).__name__}: {exc}", report=env,
        )
    return ReportPublicationResult(
        report_id=env.report_id, report_hash=env.report_hash,
        generation_status="GENERATED", persistence_status="PERSISTED",
        persisted=True, report=env,
    )


class RecoveryWorkflow:
    """F2 入口：包装 F1 只读检查，提供报告/案件/历史/人工核对工作流。"""

    def __init__(self, db_or_path: Any, *, inspector_version: str = INSPECTOR_VERSION,
                 contract_version: str = CONTRACT_VERSION,
                 artifact_store: RecoveryArtifactStore | None = None) -> None:
        self._inspector = RecoveryInspector(db_or_path)
        self.inspector_version = inspector_version
        self.contract_version = contract_version
        self.artifact_store = artifact_store

    def generate_report(self, scope: str = "all", now: datetime | str | None = None) -> RecoveryReportEnvelope:
        f1_report = self._inspector.inspect(scope=scope, now=now)
        return build_report(
            f1_report, now=now, inspector_version=self.inspector_version,
            contract_version=self.contract_version,
        )

    def inspect(self, scope: str = "all", now: datetime | str | None = None) -> RecoveryReportEnvelope:
        return self.generate_report(scope=scope, now=now)

    def inspect_and_publish(self, scope: str = "all", now: datetime | str | None = None,
                            store: RecoveryArtifactStore | None = None) -> ReportPublicationResult:
        report = self.generate_report(scope=scope, now=now)
        return publish_report(report, store if store is not None else self.artifact_store)

    def generate_case(self, scope: str = "all", now: datetime | str | None = None) -> RecoveryCase:
        return build_recovery_case(self.generate_report(scope=scope, now=now))

    def build_case(self, report: RecoveryReportEnvelope | dict[str, Any]) -> RecoveryCase:
        return build_recovery_case(report)

    def inspect_case(self, scope: str = "all", now: datetime | str | None = None) -> RecoveryCase:
        return self.generate_case(scope=scope, now=now)

    def record_review(self, store: RecoveryArtifactStore, *, report_id: str,
                      finding_id: str | None, reviewer: str,
                      reviewed_at: datetime | str, review_status: str,
                      reason: str, evidence_refs: Any,
                      supersedes_review_id: str | None = None) -> ManualReviewRecord:
        return record_manual_review(
            store, report_id=report_id, finding_id=finding_id, reviewer=reviewer,
            reviewed_at=reviewed_at, review_status=review_status, reason=reason,
            evidence_refs=evidence_refs, supersedes_review_id=supersedes_review_id,
        )

    def disposition(self, report: RecoveryReportEnvelope | dict[str, Any]) -> dict[str, Any]:
        return disposition_for_report(report)

    def case_view(self, report: RecoveryReportEnvelope | dict[str, Any],
                  store: RecoveryArtifactStore | None = None) -> dict[str, Any]:
        env = _as_report(report)
        reviews = []
        if store is not None:
            reviews = [r.to_dict() for r in store.list_reviews(report_id=env.report_id)]
        return {
            "observed": {
                "report_id": env.report_id,
                "report_hash": env.report_hash,
                "status": env.status,
                "coverage": env.coverage,
                "findings": env.findings,
                "limitations": env.limitations,
                "recommended_action": env.recommended_action,
                "snapshot_digest": env.snapshot_digest,
            },
            "manual_reviews": reviews,
            "dispositions": disposition_for_report(env),
            "observation_only": True,
            "business_state_modified": False,
            "trust_boundary": REPORT_TRUST_BOUNDARY,
        }
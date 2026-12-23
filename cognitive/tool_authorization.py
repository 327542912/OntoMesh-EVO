"""M6-D3-E1：持久化工具授权凭证生命周期。

本模块只负责授权凭证本身（`tool_authorizations`）：
- 签发、绑定校验、过期判定、撤销、以及供后续 E2 执行事务复用的消费原语；
- **不实现工具 handler 执行，也不代表工具已经执行/执行成功**；
- `tool_authorizations` 是凭证/生命周期状态表，不是事件日志；A4 `TOOL_AUDIT` 仍为
  VOLATILE，本模块不新增 `AuditSource`、不写 `knowledge_events`；
- 只读模式下签发、消费、撤销在打开写事务前拒绝；查询允许只读。

生命周期字段（issuance / consumed / cancelled）即持久审计记录：只允许
`ISSUED -> CONSUMED`（条件 UPDATE）或 `ISSUED -> CANCELLED`；终态不可回退、
绑定字段不可修改（数据库触发器 + 管理器双保险）。
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from audit.audit_port import AuditTimestampError, parse_utc_timestamp
from memory.database import Database

DEFAULT_AUTHORIZATION_TTL_SECONDS = 300


class AuthorizationRisk(str, Enum):
    MEDIUM = "MEDIUM"
    HIGH_LOCAL = "HIGH_LOCAL"


class SideEffectScope(str, Enum):
    NONE = "NONE"
    INTERNAL_DB = "INTERNAL_DB"
    EXTERNAL = "EXTERNAL"


class AuthorizationError(Exception):
    code = "AUTHORIZATION_ERROR"

    def __init__(self, message: str = "", *, code: str | None = None):
        if code is not None:
            self.code = code
        super().__init__(message)


class AuthorizationValidationError(AuthorizationError, ValueError):
    code = "AUTHORIZATION_INVALID"


class AuthorizationReadOnlyError(AuthorizationError):
    code = "READ_ONLY_MODE"


class AuthorizationRiskDisabled(AuthorizationError):
    code = "AUTHORIZATION_RISK_DISABLED"


class AuthorizationNotFound(AuthorizationError):
    code = "AUTHORIZATION_NOT_FOUND"


class AuthorizationExpired(AuthorizationError):
    code = "AUTHORIZATION_EXPIRED"


class AuthorizationCancelled(AuthorizationError):
    code = "AUTHORIZATION_CANCELLED"


class AuthorizationAlreadyConsumed(AuthorizationError):
    code = "APPROVAL_REUSED"


class AuthorizationBindingMismatch(AuthorizationError):
    code = "AUTHORIZATION_BINDING_MISMATCH"

    def __init__(self, mismatches: list[str]):
        self.mismatches = list(mismatches)
        super().__init__(
            "授权凭证与本次调用绑定不匹配: " + ", ".join(self.mismatches)
        )


class AuthorizationNonceConflict(AuthorizationError):
    code = "AUTHORIZATION_NONCE_CONFLICT"


class AuthorizationStateConflict(AuthorizationError):
    code = "AUTHORIZATION_STATE_CONFLICT"

    def __init__(self, message: str = "", *, code: str | None = None, status: str = ""):
        self.status = status
        super().__init__(message, code=code)


# ---------------- 规范化指纹（排序 JSON、不可解析值显式拒绝） ----------------
def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AuthorizationValidationError(
            "绑定载荷无法规范化：只接受 JSON 可表示的确定性值"
        ) from exc


def authorization_payload_hash(payload: Any, *, label: str = "payload") -> str:
    if not isinstance(payload, dict):
        raise AuthorizationValidationError(f"{label} 必须是 JSON 对象（dict）")
    if not all(isinstance(k, str) for k in payload):
        raise AuthorizationValidationError(f"{label} 的键必须是字符串")
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def authorization_args_hash(args: dict[str, Any]) -> str:
    return authorization_payload_hash(args, label="args")


def authorization_draft_hash(draft: dict[str, Any]) -> str:
    return authorization_payload_hash(draft, label="draft")


def authorization_descriptor_hash(descriptor: dict[str, Any]) -> str:
    return authorization_payload_hash(descriptor, label="descriptor")


# 兼容更短的调用名
args_fingerprint = authorization_args_hash
draft_fingerprint = authorization_draft_hash
descriptor_fingerprint = authorization_descriptor_hash


# ---------------- 内部校验 ----------------
def _normalize_risk_for_issue(risk: Any) -> str:
    value = risk.value if isinstance(risk, Enum) else risk
    if not isinstance(value, str):
        raise AuthorizationValidationError("risk 必须是 MEDIUM 或 HIGH_LOCAL")
    norm = value.strip().upper()
    if norm == "HIGH_EXTERNAL":
        raise AuthorizationRiskDisabled("HIGH_EXTERNAL 基线禁用，不能签发/使用授权凭证")
    if norm == "LOW":
        raise AuthorizationValidationError("LOW 工具无需授权凭证")
    if norm not in {r.value for r in AuthorizationRisk}:
        raise AuthorizationValidationError(
            f"持久化授权仅支持 MEDIUM / HIGH_LOCAL，收到: {risk!r}"
        )
    return norm


def _normalize_risk_for_binding(risk: Any) -> str:
    value = risk.value if isinstance(risk, Enum) else risk
    if not isinstance(value, str) or not value.strip():
        raise AuthorizationValidationError("risk 必须是非空字符串")
    return value.strip().upper()


def _normalize_scope_for_issue(scope: Any) -> str:
    value = scope.value if isinstance(scope, Enum) else scope
    if not isinstance(value, str) or not value.strip():
        raise AuthorizationValidationError("side_effect_scope 必须是非空字符串")
    norm = value.strip().upper()
    if norm == "EXTERNAL":
        raise AuthorizationRiskDisabled("EXTERNAL 副作用工具基线禁用，不能签发授权")
    if norm != SideEffectScope.INTERNAL_DB.value:
        raise AuthorizationValidationError(
            "MEDIUM / HIGH_LOCAL 授权凭证仅支持 side_effect_scope=INTERNAL_DB"
        )
    return norm


def _normalize_scope_for_binding(scope: Any) -> str:
    value = scope.value if isinstance(scope, Enum) else scope
    if not isinstance(value, str) or not value.strip():
        raise AuthorizationValidationError("side_effect_scope 必须是非空字符串")
    return value.strip().upper()


def _normalize_tool_name(tool_name: Any) -> str:
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise AuthorizationValidationError("tool_name 必须是非空字符串")
    return tool_name.strip()


def _normalize_hash_value(value: Any, *, field: str, required: bool) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise AuthorizationValidationError(f"{field} 必须是字符串")
    if value and value.strip() != value:
        # 哈希不允许首尾空白，避免同一指纹出现多种编码。
        raise AuthorizationValidationError(f"{field} 不能包含首尾空白")
    if required and not value:
        raise AuthorizationValidationError(f"{field} 必填")
    return value


def _normalize_issuer(issued_by: Any, *, risk: str) -> str:
    if not isinstance(issued_by, str):
        raise AuthorizationValidationError("issued_by 必须是字符串")
    value = issued_by.strip()
    if not value or any(ch.isspace() for ch in value):
        raise AuthorizationValidationError("issued_by 必须是非空且不含空白的字符串")
    human = value == "user" or (
        value.startswith("user:") and len(value) > len("user:")
    )
    if human:
        return value
    if risk == AuthorizationRisk.MEDIUM.value and value.startswith("confirmation:") and len(value) > len("confirmation:"):
        return value
    if risk == AuthorizationRisk.HIGH_LOCAL.value:
        raise AuthorizationValidationError("HIGH_LOCAL 必须由人类审批者 user[:id] 签发")
    raise AuthorizationValidationError(
        "issued_by 必须是人类审批者 user[:id]（MEDIUM 也接受 confirmation:<id>）"
    )


def _normalize_actor(actor: Any) -> str:
    if not isinstance(actor, str):
        raise AuthorizationValidationError("actor 必须是字符串")
    value = actor.strip()
    if value == "user" or (value.startswith("user:") and len(value) > len("user:")):
        if not any(ch.isspace() for ch in value):
            return value
    raise AuthorizationValidationError("actor 必须是人类审批者 user[:id]")


def _coerce_now(now: datetime | str | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, datetime):
        if now.tzinfo is None:
            raise AuthorizationValidationError("now 必须是带时区的 datetime")
        return now.astimezone(timezone.utc)
    if isinstance(now, str):
        try:
            return parse_utc_timestamp(now)
        except (AuditTimestampError, TypeError) as exc:
            raise AuthorizationValidationError("now 必须是带时区的 ISO-8601 时间") from exc
    raise AuthorizationValidationError("now 必须是 datetime / ISO-8601 字符串 / None")


def _coerce_timestamp(value: datetime | str, *, field: str) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise AuthorizationValidationError(f"{field} 必须是带时区的 datetime")
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        try:
            return parse_utc_timestamp(value)
        except (AuditTimestampError, TypeError) as exc:
            raise AuthorizationValidationError(f"{field} 必须是带时区的 UTC ISO-8601 时间") from exc
    raise AuthorizationValidationError(f"{field} 必须是 datetime 或 ISO-8601 字符串")


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _expires_dt(row: sqlite3.Row) -> datetime:
    try:
        return parse_utc_timestamp(row["expires_at"])
    except (AuditTimestampError, TypeError) as exc:
        raise AuthorizationStateConflict(
            "授权凭证 expires_at 无法解析", code="AUTHORIZATION_STORAGE_CORRUPT"
        ) from exc


def _is_expired(row: sqlite3.Row, now_dt: datetime) -> bool:
    return now_dt >= _expires_dt(row)


def _view_from_row(row: sqlite3.Row, now_dt: datetime) -> dict[str, Any]:
    stored_status = row["status"]
    expired = stored_status == "ISSUED" and _is_expired(row, now_dt)
    effective_status = "EXPIRED" if expired else stored_status
    return {
        "tool_name": row["tool_name"],
        "risk": row["risk"],
        "side_effect_scope": row["side_effect_scope"],
        "issued_by": row["issued_by"],
        "issued_at": row["issued_at"],
        "expires_at": row["expires_at"],
        "status": stored_status,
        "effective_status": effective_status,
        "expired": expired,
        "consumed_execution_id": row["consumed_execution_id"],
        "consumed_at": row["consumed_at"],
        "cancelled_by": row["cancelled_by"],
        "cancelled_at": row["cancelled_at"],
        "cancel_reason": row["cancel_reason"],
    }


def _fetch_row(conn: sqlite3.Connection, nonce: Any) -> sqlite3.Row | None:
    if not isinstance(nonce, str) or not nonce.strip():
        return None
    return conn.execute(
        "SELECT * FROM tool_authorizations WHERE nonce=?", (nonce,)
    ).fetchone()


class AuthorizationQuery:
    """只读授权查询：始终以 `Database(path, readonly=True)` 打开，不写库。

    返回结果刻意不包含 nonce、原始参数、args_hash/draft_hash/descriptor_hash，
    避免把不必要的授权绑定细节暴露给查询方。
    """

    def __init__(self, db_or_path: Database | str | Path):
        self.path = Path(db_or_path.path) if isinstance(db_or_path, Database) else Path(db_or_path)

    def get_authorization(self, nonce: str, *, now: datetime | str | None = None) -> dict[str, Any] | None:
        now_dt = _coerce_now(now)
        if not isinstance(nonce, str) or not nonce.strip():
            return None
        db = Database(self.path, readonly=True)
        with db.cursor() as conn:
            row = _fetch_row(conn, nonce)
        if row is None:
            return None
        return _view_from_row(row, now_dt)


class ToolAuthorizationManager:
    """持久化授权凭证生命周期管理器（E1 不执行工具 handler）。"""

    def __init__(self, db: Database):
        self.db = db

    def _reject_readonly(self) -> None:
        if self.db.readonly:
            raise AuthorizationReadOnlyError("只读模式禁止签发、消费或撤销工具授权凭证")

    def issue_authorization(
        self,
        *,
        tool_name: str,
        risk: Any,
        side_effect_scope: Any,
        args: dict[str, Any],
        descriptor_hash: str,
        issued_by: str,
        draft_hash: str | None = None,
        ttl_seconds: float = DEFAULT_AUTHORIZATION_TTL_SECONDS,
        expires_at: datetime | str | None = None,
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        """签发一次性持久凭证。失败不留下半成品记录；不执行任何工具。"""
        self._reject_readonly()
        tool = _normalize_tool_name(tool_name)
        risk_value = _normalize_risk_for_issue(risk)
        scope_value = _normalize_scope_for_issue(side_effect_scope)
        args_hash = authorization_args_hash(args)
        descriptor = _normalize_hash_value(descriptor_hash, field="descriptor_hash", required=True)
        draft = _normalize_hash_value(draft_hash, field="draft_hash", required=False)
        if risk_value == AuthorizationRisk.MEDIUM.value and not draft:
            raise AuthorizationValidationError("MEDIUM 授权凭证必须绑定非空 draft_hash")
        if risk_value == AuthorizationRisk.HIGH_LOCAL.value and draft:
            raise AuthorizationValidationError("HIGH_LOCAL 授权凭证的 draft_hash 必须为空")
        issuer = _normalize_issuer(issued_by, risk=risk_value)
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or ttl_seconds <= 0:
            raise AuthorizationValidationError("ttl_seconds 必须是正数")
        now_dt = _coerce_now(now)
        if expires_at is None:
            expires_dt = now_dt + timedelta(seconds=float(ttl_seconds))
        else:
            expires_dt = _coerce_timestamp(expires_at, field="expires_at")
        if expires_dt <= now_dt:
            raise AuthorizationValidationError("expires_at 必须晚于签发时间")
        issued_at_s = _format_utc(now_dt)
        expires_at_s = _format_utc(expires_dt)
        nonce = "auth_" + secrets.token_urlsafe(24)

        try:
            with self.db.write_unit() as unit:
                conn = unit.conn
                conn.execute(
                    """INSERT INTO tool_authorizations
                       (nonce, tool_name, risk, side_effect_scope, args_hash, draft_hash,
                        descriptor_hash, issued_by, issued_at, expires_at, status)
                       VALUES (?,?,?,?,?,?,?,?,?,?,'ISSUED')""",
                    (nonce, tool, risk_value, scope_value, args_hash, draft,
                     descriptor, issuer, issued_at_s, expires_at_s),
                )
                row = _fetch_row(conn, nonce)
                assert row is not None
                view = _view_from_row(row, now_dt)
        except sqlite3.IntegrityError as exc:
            message = str(exc).lower()
            if "tool_authorizations.nonce" in message or "unique constraint failed" in message and "nonce" in message:
                raise AuthorizationNonceConflict("授权 nonce 已存在，不能重复签发") from exc
            raise
        view["nonce"] = nonce
        return view

    def get_authorization(self, nonce: str, *, now: datetime | str | None = None) -> dict[str, Any] | None:
        """只读便捷入口，等价于 AuthorizationQuery(self.db).get_authorization(...)。"""
        return AuthorizationQuery(self.db).get_authorization(nonce, now=now)

    def _assert_usable(
        self,
        row: sqlite3.Row,
        *,
        tool_name: str,
        risk: str,
        side_effect_scope: str,
        args_hash: str,
        draft_hash: str,
        descriptor_hash: str,
        now_dt: datetime,
    ) -> None:
        status = row["status"]
        if status == "CONSUMED":
            raise AuthorizationAlreadyConsumed(
                "授权凭证已被消费，不能重复使用", code="APPROVAL_REUSED"
            )
        if status == "CANCELLED":
            raise AuthorizationCancelled("授权凭证已撤销，不能使用")
        if status != "ISSUED":
            raise AuthorizationStateConflict(
                f"授权凭证处于不可用状态: {status}", status=status
            )
        if _is_expired(row, now_dt):
            raise AuthorizationExpired("授权凭证已过期")
        mismatches: list[str] = []
        if row["tool_name"] != tool_name:
            mismatches.append("tool_name")
        if row["risk"] != risk:
            mismatches.append("risk")
        if row["side_effect_scope"] != side_effect_scope:
            mismatches.append("side_effect_scope")
        if row["args_hash"] != args_hash:
            mismatches.append("args_hash")
        if row["draft_hash"] != draft_hash:
            mismatches.append("draft_hash")
        if row["descriptor_hash"] != descriptor_hash:
            mismatches.append("descriptor_hash")
        if mismatches:
            raise AuthorizationBindingMismatch(mismatches)

    def _normalize_binding_inputs(
        self, *, tool_name: Any, risk: Any, side_effect_scope: Any,
        args: dict[str, Any], descriptor_hash: Any, draft_hash: Any,
    ) -> tuple[str, str, str, str, str, str]:
        return (
            _normalize_tool_name(tool_name),
            _normalize_risk_for_binding(risk),
            _normalize_scope_for_binding(side_effect_scope),
            authorization_args_hash(args),
            _normalize_hash_value(draft_hash, field="draft_hash", required=False),
            _normalize_hash_value(descriptor_hash, field="descriptor_hash", required=True),
        )

    def validate_authorization(
        self,
        nonce: str,
        *,
        tool_name: str,
        risk: Any,
        side_effect_scope: Any,
        args: dict[str, Any],
        descriptor_hash: str,
        draft_hash: str | None = None,
        now: datetime | str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        """只读校验凭证是否可用于给定绑定；不修改任何状态。"""
        tool, risk_value, scope_value, args_hash, draft, descriptor = self._normalize_binding_inputs(
            tool_name=tool_name, risk=risk, side_effect_scope=side_effect_scope,
            args=args, descriptor_hash=descriptor_hash, draft_hash=draft_hash,
        )
        now_dt = _coerce_now(now)
        if conn is not None:
            row = _fetch_row(conn, nonce)
        else:
            with self.db.cursor() as c:
                row = _fetch_row(c, nonce)
        if row is None:
            raise AuthorizationNotFound("授权凭证不存在")
        self._assert_usable(
            row, tool_name=tool, risk=risk_value, side_effect_scope=scope_value,
            args_hash=args_hash, draft_hash=draft, descriptor_hash=descriptor,
            now_dt=now_dt,
        )
        return _view_from_row(row, now_dt)

    def consume_authorization_in_tx(
        self,
        conn: sqlite3.Connection,
        nonce: str,
        *,
        tool_name: str,
        risk: Any,
        side_effect_scope: Any,
        args: dict[str, Any],
        descriptor_hash: str,
        draft_hash: str | None = None,
        execution_id: str,
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        """在调用方 WriteUnit 内把 ISSUED -> CONSUMED 的低层原语。

        **仅改变授权凭证状态**：不调用工具 handler、不写领域状态/领域事件，也不代表
        工具已执行或成功。E2 的 handler 必须复用本方法于同一个 WriteUnit，使
        消费、领域写入、领域事件一起提交/回滚。
        """
        self._reject_readonly()
        if conn is None or not hasattr(conn, "execute"):
            raise TypeError("consume_authorization_in_tx 需要事务绑定的 sqlite3.Connection")
        if not bool(getattr(conn, "in_transaction", False)):
            raise AuthorizationStateConflict(
                "consume_authorization_in_tx 必须在已开启的 WriteUnit/事务连接内调用",
                code="AUTHORIZATION_TRANSACTION_REQUIRED",
            )
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise AuthorizationValidationError("execution_id 必须是非空字符串")
        execution_id = execution_id.strip()
        tool, risk_value, scope_value, args_hash, draft, descriptor = self._normalize_binding_inputs(
            tool_name=tool_name, risk=risk, side_effect_scope=side_effect_scope,
            args=args, descriptor_hash=descriptor_hash, draft_hash=draft_hash,
        )
        now_dt = _coerce_now(now)
        row = _fetch_row(conn, nonce)
        if row is None:
            raise AuthorizationNotFound("授权凭证不存在")
        self._assert_usable(
            row, tool_name=tool, risk=risk_value, side_effect_scope=scope_value,
            args_hash=args_hash, draft_hash=draft, descriptor_hash=descriptor,
            now_dt=now_dt,
        )
        consumed_at = _format_utc(now_dt)
        try:
            cur = conn.execute(
                """UPDATE tool_authorizations
                   SET status='CONSUMED', consumed_execution_id=?, consumed_at=?
                   WHERE nonce=? AND status='ISSUED'""",
                (execution_id, consumed_at, nonce),
            )
        except sqlite3.IntegrityError as exc:
            message = str(exc).lower()
            if ("uq_tool_authorizations_consumed_execution_id" in message
                    or "tool_authorizations.consumed_execution_id" in message):
                raise AuthorizationStateConflict(
                    "consumed_execution_id 已被其他授权凭证使用",
                    code="AUTHORIZATION_EXECUTION_ID_CONFLICT",
                ) from exc
            raise
        if cur.rowcount != 1:
            current = _fetch_row(conn, nonce)
            status = current["status"] if current is not None else ""
            if status == "CONSUMED":
                raise AuthorizationAlreadyConsumed("授权凭证已被消费，不能重复使用")
            if status == "CANCELLED":
                raise AuthorizationCancelled("授权凭证已撤销，不能使用")
            raise AuthorizationStateConflict(
                f"授权凭证条件更新失败（status={status!r}, rowcount={cur.rowcount}）",
                status=status,
            )
        updated = _fetch_row(conn, nonce)
        assert updated is not None
        return _view_from_row(updated, now_dt)

    def consume_authorization(
        self,
        nonce: str,
        *,
        tool_name: str,
        risk: Any,
        side_effect_scope: Any,
        args: dict[str, Any],
        descriptor_hash: str,
        draft_hash: str | None = None,
        execution_id: str,
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        """E1 生命周期消费原语（独立单事务）；不代表工具已经执行。

        E2 将使用 `consume_authorization_in_tx` 把消费与领域写入/领域事件放入同一
        WriteUnit；本便捷入口只用于凭证生命周期测试/管理。
        """
        self._reject_readonly()
        with self.db.write_unit() as unit:
            return self.consume_authorization_in_tx(
                unit.conn, nonce, tool_name=tool_name, risk=risk,
                side_effect_scope=side_effect_scope, args=args,
                descriptor_hash=descriptor_hash, draft_hash=draft_hash,
                execution_id=execution_id, now=now,
            )

    def cancel_authorization(
        self,
        nonce: str,
        actor: str,
        *,
        reason: str = "",
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        """撤销 ISSUED 凭证；已消费/已撤销/不存在拒绝且零写入。"""
        self._reject_readonly()
        actor_value = _normalize_actor(actor)
        if not isinstance(reason, str):
            raise AuthorizationValidationError("reason 必须是字符串")
        now_dt = _coerce_now(now)
        with self.db.write_unit() as unit:
            conn = unit.conn
            row = _fetch_row(conn, nonce)
            if row is None:
                raise AuthorizationNotFound("授权凭证不存在")
            status = row["status"]
            if status == "CONSUMED":
                raise AuthorizationAlreadyConsumed("授权凭证已被消费，不能撤销")
            if status == "CANCELLED":
                raise AuthorizationCancelled("授权凭证已撤销，不能重复撤销")
            if status != "ISSUED":
                raise AuthorizationStateConflict(
                    f"授权凭证处于不可撤销状态: {status}", status=status
                )
            cancelled_at = _format_utc(now_dt)
            cur = conn.execute(
                """UPDATE tool_authorizations
                   SET status='CANCELLED', cancelled_by=?, cancelled_at=?, cancel_reason=?
                   WHERE nonce=? AND status='ISSUED'""",
                (actor_value, cancelled_at, reason, nonce),
            )
            if cur.rowcount != 1:
                current = _fetch_row(conn, nonce)
                st = current["status"] if current is not None else ""
                if st == "CONSUMED":
                    raise AuthorizationAlreadyConsumed("授权凭证已被消费，不能撤销")
                if st == "CANCELLED":
                    raise AuthorizationCancelled("授权凭证已撤销，不能重复撤销")
                raise AuthorizationStateConflict(
                    f"授权凭证撤销条件更新失败（status={st!r}, rowcount={cur.rowcount}）",
                    status=st,
                )
            updated = _fetch_row(conn, nonce)
            assert updated is not None
            return _view_from_row(updated, now_dt)
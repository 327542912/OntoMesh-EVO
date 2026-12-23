"""M6-D3-E2：HIGH_LOCAL 授权消费与领域写入原子化。

职责边界：
- 只执行已注册的 HIGH_LOCAL / INTERNAL_DB 本地工具（E2 内置 `deprecate_node`）；
- 每次执行在**同一个 WriteUnit** 内完成：读取凭证、绑定/执行者/scope 校验、
  条件消费授权（ISSUED -> CONSUMED）、调用事务绑定 handler_in_tx、写领域状态与
  持久领域事件、提交；任何异常完整回滚，授权保持 ISSUED、领域无变化；
- `CONSUMED` 只是授权消费记录，**不等于执行成功**；成功必须同时看到本事务提交的
  领域状态/持久领域事件（响应中返回 `domain_result`、`event_id`、`authorization_status`）；
- 提交成功后精确重放同一执行请求（同一 nonce + execution_id + 绑定 + executor）
  返回已提交结果（`outcome="REPLAYED"`，零写入零 handler），不重复执行；
  同一授权凭证绑定不同执行请求拒绝 `APPROVAL_REUSED` 或绑定不匹配；
- 只读数据库在打开写事务前拒绝，不消费/不撤销凭证、不调用 handler；
- 不支持 HIGH_EXTERNAL（也不支持 MEDIUM/LOW 走本执行入口），不新增审计表/A4 来源，
  不修改旧 `assistant/tools.py` 内存审批路径。
"""
from __future__ import annotations

import inspect
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from audit.audit_port import parse_utc_timestamp
from cognitive.tool_authorization import (
    AuthorizationAlreadyConsumed,
    AuthorizationBindingMismatch,
    AuthorizationCancelled,
    AuthorizationError,
    AuthorizationExpired,
    AuthorizationNotFound,
    AuthorizationReadOnlyError,
    AuthorizationStateConflict,
    AuthorizationValidationError,
    _coerce_now,
    authorization_args_hash,
    authorization_descriptor_hash,
)
from memory.database import Database

REQUIRED_HANDLER_PARAMS = {"conn", "execution_id", "args", "executor", "approved_by"}
ALLOWED_RISK = "HIGH_LOCAL"
ALLOWED_SCOPE = "INTERNAL_DB"


class ToolExecutionError(AuthorizationError):
    code = "TOOL_EXECUTION_ERROR"


class ToolNotRegistered(ToolExecutionError):
    code = "TOOL_NOT_REGISTERED"


class ToolRiskNotSupported(ToolExecutionError):
    code = "TOOL_RISK_NOT_EXECUTABLE"


class ToolDescriptorInvalid(ToolExecutionError):
    code = "TOOL_DESCRIPTOR_INVALID"


class ToolArgsInvalid(ToolExecutionError):
    code = "TOOL_ARGS_INVALID"


class ToolExecutorNotAllowed(ToolExecutionError):
    code = "EXECUTOR_NOT_ALLOWED"


class ToolExecutionStateMismatch(AuthorizationError):
    code = "AUTHORIZATION_STATE_MISMATCH"


class ToolHandlerTransactionViolation(ToolExecutionError):
    code = "TOOL_HANDLER_TRANSACTION_VIOLATION"


def _normalize_executor(executor: Any) -> str:
    if not isinstance(executor, str):
        raise ToolExecutorNotAllowed("executor 必须是 assistant 或 user[:id]")
    value = executor.strip()
    if not value or any(ch.isspace() for ch in value):
        raise ToolExecutorNotAllowed("executor 必须是非空且不含空白的字符串")
    if value == "assistant" or value == "user" or (
        value.startswith("user:") and len(value) > len("user:")
    ):
        return value
    raise ToolExecutorNotAllowed("executor 仅允许 assistant 或人类 user[:id]")


def _is_human_approver(issued_by: Any) -> bool:
    if not isinstance(issued_by, str):
        return False
    value = issued_by.strip()
    if value != issued_by or not value or any(ch.isspace() for ch in value):
        return False
    return value == "user" or (
        value.startswith("user:") and len(value) > len("user:")
    )


def _validate_deprecate_args(args: dict[str, Any]) -> None:
    if not isinstance(args, dict):
        raise ToolArgsInvalid("deprecate_node 参数必须是 JSON 对象")
    if set(args) != {"node_id", "reason"}:
        raise ToolArgsInvalid("deprecate_node 参数必须且仅包含 node_id 与 reason")
    if not isinstance(args.get("node_id"), str) or not args["node_id"].strip():
        raise ToolArgsInvalid("deprecate_node.node_id 必须是非空字符串")
    if not isinstance(args.get("reason"), str) or not args["reason"].strip():
        raise ToolArgsInvalid("deprecate_node.reason 必须是非空字符串")


@dataclass(frozen=True)
class LocalToolDescriptor:
    """HIGH_LOCAL 本地工具声明。

    `canonical_dict()` / `descriptor_hash` 只包含稳定注册描述（名称、描述、风险、
    scope、允许执行者范围、参数契约、版本），不含 handler 对象；注册/替换描述会
    改变 descriptor_hash，从而让旧凭证绑定失败。
    """

    name: str
    description: str
    risk: str
    side_effect_scope: str
    allowed_executors: tuple[str, ...]
    args_contract: tuple[str, ...]
    arg_validator: Callable[[dict[str, Any]], None]
    handler_in_tx: Callable[..., dict[str, Any]]
    lookup_execution: Callable[..., dict[str, Any] | None]
    version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ToolDescriptorInvalid("工具名必须是非空字符串")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ToolDescriptorInvalid("工具描述必须是非空字符串")
        risk = self.risk.value if hasattr(self.risk, "value") else self.risk
        scope = (self.side_effect_scope.value
                 if hasattr(self.side_effect_scope, "value") else self.side_effect_scope)
        if risk != ALLOWED_RISK:
            raise ToolRiskNotSupported(
                f"E2 只注册 HIGH_LOCAL 工具，收到 risk={self.risk!r}"
            )
        if scope != ALLOWED_SCOPE:
            raise ToolRiskNotSupported(
                f"HIGH_LOCAL 工具只允许 side_effect_scope=INTERNAL_DB，收到 {self.side_effect_scope!r}"
            )
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ToolDescriptorInvalid("version 必须是正整数")
        if not isinstance(self.allowed_executors, (tuple, list)) or not self.allowed_executors:
            raise ToolDescriptorInvalid("allowed_executors 必须是非空集合")
        patterns: list[str] = []
        for raw in self.allowed_executors:
            if not isinstance(raw, str):
                raise ToolDescriptorInvalid("allowed_executors 元素必须是字符串")
            p = raw.strip()
            if not p or any(ch.isspace() for ch in p):
                raise ToolDescriptorInvalid("allowed_executors 不能包含空白")
            if "*" in p and (not p.endswith("*") or p.count("*") != 1):
                raise ToolDescriptorInvalid("allowed_executors 通配符只能出现在末尾")
            patterns.append(p)
        if not isinstance(self.args_contract, (tuple, list)):
            raise ToolDescriptorInvalid("args_contract 必须是字符串元组")
        contract: list[str] = []
        for raw in self.args_contract:
            if not isinstance(raw, str) or not raw.strip() or any(ch.isspace() for ch in raw):
                raise ToolDescriptorInvalid("args_contract 元素必须是非空且无空白字符串")
            if raw in contract:
                raise ToolDescriptorInvalid("args_contract 不能重复")
            contract.append(raw)
        if not callable(self.arg_validator):
            raise ToolDescriptorInvalid("arg_validator 必须可调用")
        if not callable(self.handler_in_tx):
            raise ToolDescriptorInvalid("handler_in_tx 必须可调用")
        if not callable(self.lookup_execution):
            raise ToolDescriptorInvalid("lookup_execution 必须可调用")
        for label, fn in (("handler_in_tx", self.handler_in_tx),
                          ("lookup_execution", self.lookup_execution)):
            try:
                params = set(inspect.signature(fn).parameters)
            except (TypeError, ValueError) as exc:
                raise ToolDescriptorInvalid(f"{label} 签名无法检查") from exc
            missing = REQUIRED_HANDLER_PARAMS - params
            if missing:
                raise ToolDescriptorInvalid(
                    f"{label} 必须事务绑定且接受参数 {sorted(REQUIRED_HANDLER_PARAMS)}，"
                    f"缺少 {sorted(missing)}"
                )
        object.__setattr__(self, "allowed_executors", tuple(sorted(set(patterns))))
        object.__setattr__(self, "args_contract", tuple(contract))
        object.__setattr__(self, "risk", ALLOWED_RISK)
        object.__setattr__(self, "side_effect_scope", ALLOWED_SCOPE)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "risk": self.risk,
            "side_effect_scope": self.side_effect_scope,
            "allowed_executors": list(self.allowed_executors),
            "args_contract": list(self.args_contract),
            "version": self.version,
        }

    @property
    def descriptor_hash(self) -> str:
        return authorization_descriptor_hash(self.canonical_dict())

    def executor_allowed(self, executor: str) -> bool:
        for pattern in self.allowed_executors:
            if pattern == executor:
                return True
            if pattern.endswith("*") and executor.startswith(pattern[:-1]):
                return True
        return False

    def validate_args(self, args: Any) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ToolArgsInvalid("工具参数必须是 JSON 对象（dict）")
        try:
            self.arg_validator(args)
        except ToolExecutionError:
            raise
        except AuthorizationError:
            raise
        except Exception as exc:  # noqa: BLE001 - 参数校验失败统一为明确参数错误
            raise ToolArgsInvalid(f"工具参数不合法: {exc}") from exc
        return dict(args)


class AuthorizedToolExecutor:
    """HIGH_LOCAL 持久授权执行器（单一 WriteUnit 原子执行）。"""

    def __init__(self, mem: Any, *, register_builtin: bool = True):
        self.mem = mem
        self.db: Database = mem.db
        self._tools: dict[str, LocalToolDescriptor] = {}
        if register_builtin:
            self._register_builtin_tools()

    # ---------------- registry ----------------
    def _register_builtin_tools(self) -> None:
        self.register_tool(LocalToolDescriptor(
            name="deprecate_node",
            description="废弃一个知识节点（不可逆）",
            risk="HIGH_LOCAL",
            side_effect_scope="INTERNAL_DB",
            allowed_executors=("assistant", "user:*"),
            args_contract=("node_id", "reason"),
            arg_validator=_validate_deprecate_args,
            handler_in_tx=self._deprecate_handler,
            lookup_execution=self._lookup_deprecate,
            version=1,
        ))

    def register_tool(self, descriptor: LocalToolDescriptor) -> None:
        if not isinstance(descriptor, LocalToolDescriptor):
            raise ToolDescriptorInvalid("只能注册 LocalToolDescriptor")
        if descriptor.name in self._tools:
            raise ToolDescriptorInvalid(f"工具已注册: {descriptor.name}")
        self._tools[descriptor.name] = descriptor

    def get_descriptor(self, tool_name: str) -> LocalToolDescriptor:
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ToolNotRegistered("工具名必须是非空字符串")
        desc = self._tools.get(tool_name.strip())
        if desc is None:
            raise ToolNotRegistered(f"未注册的本地工具: {tool_name}")
        return desc

    def descriptor_hash(self, tool_name: str) -> str:
        return self.get_descriptor(tool_name).descriptor_hash

    # ---------------- 签发便捷入口 ----------------
    def issue_authorization(
        self, *, tool_name: str, args: dict[str, Any], issued_by: str,
        ttl_seconds: float = 300, expires_at: datetime | str | None = None,
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        desc = self.get_descriptor(tool_name)
        args_copy = desc.validate_args(args)
        return self.mem.tool_authorizations.issue_authorization(
            tool_name=desc.name, risk=desc.risk, side_effect_scope=desc.side_effect_scope,
            args=args_copy, draft_hash="", descriptor_hash=desc.descriptor_hash,
            issued_by=issued_by, ttl_seconds=ttl_seconds, expires_at=expires_at, now=now,
        )

    # ---------------- 内置工具 handler / replay lookup ----------------
    def _deprecate_handler(
        self, conn: sqlite3.Connection, execution_id: str, args: dict[str, Any],
        executor: str, approved_by: str,
    ) -> dict[str, Any]:
        return self.mem.nodes.deprecate_for_execution_in_tx(
            conn, args["node_id"], args["reason"],
            actor=executor, execution_id=execution_id, approved_by=approved_by,
        )

    def _lookup_deprecate(
        self, conn: sqlite3.Connection, execution_id: str, args: dict[str, Any],
        executor: str, approved_by: str,
    ) -> dict[str, Any] | None:
        node_id = args["node_id"]
        events = self.mem.repo.list_events(target_id=node_id, conn=conn)
        for ev in events:
            payload = ev.payload if isinstance(ev.payload, dict) else {}
            if (ev.event_type != "NODE_DEPRECATED"
                    and ev.event_type != "TOOL_EXECUTION_NOOP"):
                continue
            if payload.get("execution_id") != execution_id:
                continue
            if payload.get("tool") not in (None, "deprecate_node"):
                raise ToolExecutionStateMismatch(
                    "已提交领域事件绑定的工具与当前请求不一致"
                )
            if payload.get("executor") not in (None, executor):
                raise ToolExecutionStateMismatch(
                    "已提交领域事件的执行者与当前重放请求不一致"
                )
            if payload.get("approved_by") not in (None, approved_by):
                raise ToolExecutionStateMismatch(
                    "已提交领域事件的审批者与当前凭证不一致"
                )
            domain_result = payload.get("domain_result")
            if not isinstance(domain_result, dict):
                raise ToolExecutionStateMismatch("已提交领域事件缺少可核验的 domain_result")
            return {
                "domain_result": dict(domain_result),
                "event_id": ev.id,
                "event_type": ev.event_type,
            }
        # CONSUMED 但没有本 execution_id 的持久领域证据（无论节点当前状态如何）：
        # 不凭 CONSUMED 宣称成功，也不允许重新执行。
        return None

    # ---------------- 响应构造 ----------------
    @staticmethod
    def _response(
        *, outcome: str, replayed: bool, domain_changed: bool, already_applied: bool,
        execution_id: str, descriptor: LocalToolDescriptor, executor: str,
        approved_by: str, consumed_at: str, event_id: str | None,
        event_type: str | None, domain_result: dict[str, Any],
    ) -> dict[str, Any]:
        dr = dict(domain_result)
        if event_id is not None:
            dr.setdefault("event_id", event_id)
        if event_type is not None:
            dr.setdefault("event_type", event_type)
        return {
            "outcome": outcome,
            "committed": False,
            "replayed": replayed,
            "domain_changed": domain_changed,
            "already_applied": already_applied,
            "execution_id": execution_id,
            "tool_name": descriptor.name,
            "risk": descriptor.risk,
            "side_effect_scope": descriptor.side_effect_scope,
            "executor": executor,
            "approved_by": approved_by,
            "authorization_status": "CONSUMED",
            "authorization_consumed_at": consumed_at,
            "event_id": event_id,
            "domain_result": dr,
        }

    @staticmethod
    def _binding_mismatches(
        row: sqlite3.Row, *, descriptor: LocalToolDescriptor,
        args_hash: str,
    ) -> list[str]:
        mismatches: list[str] = []
        if row["tool_name"] != descriptor.name:
            mismatches.append("tool_name")
        if row["risk"] != descriptor.risk:
            mismatches.append("risk")
        if row["side_effect_scope"] != descriptor.side_effect_scope:
            mismatches.append("side_effect_scope")
        if row["args_hash"] != args_hash:
            mismatches.append("args_hash")
        if row["draft_hash"] != "":
            mismatches.append("draft_hash")
        if row["descriptor_hash"] != descriptor.descriptor_hash:
            mismatches.append("descriptor_hash")
        return mismatches

    # ---------------- 唯一执行入口 ----------------
    def execute_authorized(
        self, nonce: str, *, tool_name: str, args: dict[str, Any], execution_id: str,
        executor: str = "assistant", now: datetime | str | None = None,
    ) -> dict[str, Any]:
        """在单一 WriteUnit 内执行一次 HIGH_LOCAL 授权调用。

        `committed=True` 只有在 WriteUnit COMMIT 成功后写入返回对象；提交失败会
        直接抛异常，调用方不会收到伪装成功的结果。
        """
        if self.db.readonly:
            raise AuthorizationReadOnlyError(
                "只读模式禁止执行 HIGH_LOCAL 写工具；未打开写事务、未消费或撤销凭证"
            )
        with self.db.write_unit() as unit:
            response = self._execute_in_tx(
                unit.conn, nonce, tool_name=tool_name, args=args,
                execution_id=execution_id, executor=executor, now=now,
            )
        response["committed"] = True
        return response

    def _execute_in_tx(
        self, conn: sqlite3.Connection, nonce: str, *, tool_name: str,
        args: dict[str, Any], execution_id: str, executor: str,
        now: datetime | str | None,
    ) -> dict[str, Any]:
        desc = self.get_descriptor(tool_name)
        args_copy = desc.validate_args(args)
        executor_norm = _normalize_executor(executor)
        if not desc.executor_allowed(executor_norm):
            raise ToolExecutorNotAllowed(
                f"执行者 {executor_norm} 不在工具 {desc.name} 的授权执行范围内"
            )
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise AuthorizationValidationError("execution_id 必须是非空字符串")
        execution_id = execution_id.strip()
        now_dt = _coerce_now(now)
        args_hash = authorization_args_hash(args_copy)

        row = None
        if isinstance(nonce, str) and nonce.strip():
            row = conn.execute(
                "SELECT * FROM tool_authorizations WHERE nonce=?", (nonce,)
            ).fetchone()
        if row is None:
            raise AuthorizationNotFound("授权凭证不存在")
        mismatches = self._binding_mismatches(
            row, descriptor=desc, args_hash=args_hash
        )
        status = row["status"]
        if status == "CANCELLED":
            raise AuthorizationCancelled("授权凭证已撤销，不能执行")
        if status not in ("ISSUED", "CONSUMED"):
            raise AuthorizationStateConflict(
                f"授权凭证处于不可执行状态: {status}", status=status
            )

        if status == "CONSUMED":
            if mismatches:
                raise AuthorizationBindingMismatch(mismatches)
            if not _is_human_approver(row["issued_by"]):
                raise ToolExecutionStateMismatch(
                    "HIGH_LOCAL 授权凭证的签发者不是人类 user[:id]"
                )
            stored_execution_id = row["consumed_execution_id"]
            if stored_execution_id != execution_id:
                raise AuthorizationAlreadyConsumed(
                    "授权凭证已被其他执行请求消费，不能重复使用",
                    code="APPROVAL_REUSED",
                )
            if not row["consumed_at"]:
                raise ToolExecutionStateMismatch("已消费授权凭证缺少 consumed_at")
            # 精确重放同一执行请求：不再检查 TTL（消费提交时已在有效期内），
            # 不进入 handler、不写任何表，只读取已提交的领域证据并返回成功。
            lookup = desc.lookup_execution(
                conn, execution_id, dict(args_copy), executor_norm, row["issued_by"]
            )
            if not isinstance(lookup, dict) or not isinstance(lookup.get("domain_result"), dict):
                raise ToolExecutionStateMismatch(
                    "授权凭证已 CONSUMED，但未找到与之对应的已提交领域结果；禁止重新执行"
                )
            event_id = lookup.get("event_id")
            event_type = lookup.get("event_type")
            domain_result = dict(lookup["domain_result"])
            if event_id is not None:
                domain_result.setdefault("event_id", event_id)
            if event_type is not None:
                domain_result.setdefault("event_type", event_type)
            return self._response(
                outcome="REPLAYED", replayed=True, domain_changed=False,
                already_applied=True, execution_id=execution_id, descriptor=desc,
                executor=executor_norm, approved_by=row["issued_by"],
                consumed_at=row["consumed_at"], event_id=event_id,
                event_type=event_type, domain_result=domain_result,
            )

        # status == ISSUED
        if mismatches:
            raise AuthorizationBindingMismatch(mismatches)
        if not _is_human_approver(row["issued_by"]):
            raise ToolExecutionStateMismatch(
                "HIGH_LOCAL 授权凭证的签发者不是人类 user[:id]"
            )
        try:
            expires_dt = parse_utc_timestamp(row["expires_at"])
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionStateMismatch(
                "授权凭证 expires_at 无法解析；拒绝执行"
            ) from exc
        if now_dt >= expires_dt:
            raise AuthorizationExpired("授权凭证已过期，不能执行")

        consumed = self.mem.tool_authorizations.consume_authorization_in_tx(
            conn, nonce, tool_name=desc.name, risk=desc.risk,
            side_effect_scope=desc.side_effect_scope, args=args_copy,
            draft_hash="", descriptor_hash=desc.descriptor_hash,
            execution_id=execution_id, now=now_dt,
        )
        if consumed.get("status") != "CONSUMED":
            raise ToolExecutionStateMismatch("授权消费后状态不是 CONSUMED")
        handler_out = desc.handler_in_tx(
            conn, execution_id, dict(args_copy), executor_norm, row["issued_by"]
        )
        if not bool(getattr(conn, "in_transaction", False)):
            raise ToolHandlerTransactionViolation(
                "handler_in_tx 不得提交、回滚或结束调用方 WriteUnit 事务"
            )
        if not isinstance(handler_out, dict):
            raise ToolExecutionError("handler_in_tx 必须返回 dict")
        domain_result = handler_out.get("domain_result")
        if not isinstance(domain_result, dict):
            raise ToolExecutionError("handler_in_tx 必须返回 domain_result dict")
        domain_changed = handler_out.get("domain_changed")
        already_applied = handler_out.get("already_applied")
        if not isinstance(domain_changed, bool) or not isinstance(already_applied, bool):
            raise ToolExecutionError(
                "handler_in_tx 必须明确返回布尔 domain_changed 与 already_applied"
            )
        if domain_changed == already_applied:
            raise ToolExecutionError(
                "domain_changed 与 already_applied 必须互斥且恰有一个为真"
            )
        event_id = handler_out.get("event_id")
        event_type = handler_out.get("event_type")
        if event_id is not None and (not isinstance(event_id, str) or not event_id.strip()):
            raise ToolExecutionError("event_id 必须是非空字符串或 None")
        if event_type is not None and (not isinstance(event_type, str) or not event_type.strip()):
            raise ToolExecutionError("event_type 必须是非空字符串或 None")
        if domain_changed:
            if not event_id:
                raise ToolExecutionError(
                    "执行了领域变更的 handler_in_tx 必须写入并返回持久领域事件 ID"
                )
            persisted = conn.execute(
                "SELECT 1 FROM knowledge_events WHERE id=?", (event_id,)
            ).fetchone()
            if persisted is None:
                raise ToolExecutionError(
                    "handler_in_tx 返回的持久领域事件未在同一事务中写入"
                )
        outcome = "EXECUTED" if domain_changed else "NOOP"
        return self._response(
            outcome=outcome, replayed=False, domain_changed=domain_changed,
            already_applied=already_applied, execution_id=execution_id,
            descriptor=desc, executor=executor_norm, approved_by=row["issued_by"],
            consumed_at=consumed["consumed_at"], event_id=event_id,
            event_type=event_type, domain_result=domain_result,
        )
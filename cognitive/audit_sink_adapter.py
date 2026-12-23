"""M6-A4.4 AuditSink 单源写入适配器。

边界：
- 一个 ``AuditSinkAdapter`` 只绑定一个 ``AuditSource`` 与固定 ``AuditPersistence``；
  一次 ``record`` 只写入该来源对应的既有事件表/内存日志，不 fan-out、不新增表；
- 五张持久化事件表只执行 INSERT：不初始化 schema、不迁移历史事件、不更新任何业务表；
- ``KNOWLEDGE`` 保持既有独立事件事务（自己开启并提交/回滚，不接受调用方 ``conn``）；
- 任务/训练/模型/Teacher 四种来源在传入 ``conn`` 时只在该连接上执行 INSERT，
  绝不 commit/rollback/BEGIN；未传 ``conn`` 时按来源既有事务语义在独立事务中写入；
- ``TOOL_AUDIT`` 只向 ToolRegistry 的内存 ``audit_log`` 追加，保持 VOLATILE，不接触数据库；
- SQLite 写入异常原样向上传播（不吞错、不重试、不后台补写）；适配器不做幂等去重；
- 写入前验证 DTO 能否无损映射到目标表：不能保存的 details/raw_payload 字段显式拒绝，
  不静默截断、不改写缺失字段、不用当前时间补齐空 timestamp。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from audit.audit_port import (
    AuditEvent,
    AuditPersistence,
    AuditSource,
    AuditTimestampError,
    parse_utc_timestamp,
)
from memory.database import Database


class AuditWriteError(ValueError):
    """AuditEvent 无法按目标来源语义无损写入时显式报错。"""


_DETAIL_SPECS: dict[AuditSource, tuple[str, str, str]] = {
    AuditSource.LEARNING_TASK: ("learning_task_events", "task_id", "learning_task"),
    AuditSource.TRAINING_JOB: ("training_job_events", "job_id", "training_job"),
    AuditSource.MODEL_VERSION: ("model_version_events", "model_version_id", "model_version"),
    AuditSource.TEACHER_REVIEW: ("teacher_review_events", "item_id", "teacher_review_item"),
}

def _parse_persisted_id(source: AuditSource, source_event_id: str) -> int:
    """四张自增表使用显式整数主键，确保写入后 ``event_id`` 与行 ``id`` 一致映射。"""
    if not source_event_id or not source_event_id.isdigit():
        raise AuditWriteError(
            f"{source.value} 的 source_event_id 必须是十进制正整数（与目标表 id 一致）: "
            f"{source_event_id!r}"
        )
    value = int(source_event_id)
    if value < 1 or str(value) != source_event_id:
        raise AuditWriteError(
            f"{source.value} 的 source_event_id 必须是规范十进制正整数（无前导零/符号）: "
            f"{source_event_id!r}"
        )
    return value


def _validate_timestamp(timestamp: str) -> None:
    """空 timestamp 允许（保持缺失）；非空则必须是可查询的 UTC ISO 时间，原样写入。"""
    if timestamp == "":
        return
    try:
        parse_utc_timestamp(timestamp)
    except AuditTimestampError as exc:
        raise AuditWriteError(f"timestamp 非法，拒绝写入以免污染查询: {exc}") from exc


def _validate_raw_columns(raw_payload: Mapping[str, Any], expected: Mapping[str, Any],
                          source: AuditSource) -> None:
    """确认 raw_payload 不含目标表无法保存的字段，且已提供字段与最终落库值一致。"""
    if not raw_payload:
        return
    unknown = sorted(set(raw_payload) - set(expected))
    if unknown:
        raise AuditWriteError(
            f"{source.value} 的 raw_payload 包含目标表无法无损保存的字段: {unknown}"
        )
    for key, value in raw_payload.items():
        if value != expected[key]:
            raise AuditWriteError(
                f"{source.value} 的 raw_payload[{key!r}] 与事件/落库字段不一致，"
                "无法同时无损保存"
            )


def _tool_entry_expected_type(entry: Mapping[str, Any]) -> tuple[str, bool]:
    """与 A4.3 查询映射保持同一规则：返回 (event_type, 是否派生 event_type)。"""
    for key in ("event_type", "action"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value, False
    if "tool" in entry and ("risk" in entry or "approved" in entry):
        return "TOOL_INVOKED", True
    return "TOOL_EVENT_UNKNOWN", True


class AuditSinkAdapter:
    """实现 ``AuditSink`` 的单源写入适配器（每实例固定一个 source/persistence）。"""

    def __init__(self, source: AuditSource | str, db: Any | None = None, *,
                 tool_registry: Any | None = None, tool_log: Any | None = None):
        if isinstance(source, str) and not isinstance(source, AuditSource):
            source = AuditSource(source)
        if not isinstance(source, AuditSource):
            raise TypeError("source 必须是 AuditSource 或合法来源字符串")
        self._source = source
        self._persistence = (AuditPersistence.VOLATILE
                             if source == AuditSource.TOOL_AUDIT
                             else AuditPersistence.PERSISTED)

        if source == AuditSource.TOOL_AUDIT:
            if db is not None:
                raise AuditWriteError("TOOL_AUDIT 是 VOLATILE 内存来源，不接受 Database/路径")
            if tool_registry is None and tool_log is not None:
                tool_registry = tool_log
            if tool_registry is None:
                raise TypeError("TOOL_AUDIT sink 需要 ToolRegistry 或 audit_log list")
            log = tool_registry if isinstance(tool_registry, list) else getattr(
                tool_registry, "audit_log", None
            )
            if not isinstance(log, list):
                raise TypeError("tool_registry.audit_log 必须是可追加的 list")
            self._tool_log = log
            self._db: Database | None = None
            return

        if tool_registry is not None or tool_log is not None:
            raise TypeError("持久化来源 sink 不接受 tool_registry/tool_log")
        if db is None:
            raise TypeError("持久化来源 sink 需要 Database、数据库路径或带 .db 的对象")
        if isinstance(db, Database):
            database = db
        elif isinstance(db, (str, Path)):
            database = Database(db, readonly=False)
        elif getattr(db, "db", None) is not None and hasattr(db.db, "path"):
            inner = db.db
            if isinstance(inner, Database):
                database = inner
            else:
                database = Database(inner.path, readonly=bool(getattr(inner, "readonly", False)))
        else:
            raise TypeError("持久化来源 sink 需要 Database、数据库路径或带 .db.path 的对象")
        if database.readonly:
            raise AuditWriteError("只读 Database 禁止 AuditSink 写入")
        self._db = database
        self._tool_log = None

    @property
    def source(self) -> AuditSource:
        return self._source

    @property
    def persistence(self) -> AuditPersistence:
        return self._persistence

    def record(self, event: AuditEvent, conn: Any | None = None) -> str:
        if not isinstance(event, AuditEvent):
            raise TypeError("event 必须是 AuditEvent")
        if event.source != self._source:
            raise AuditWriteError(
                f"单源 sink 只接受 {self._source.value} 事件，收到 {event.source.value}"
            )
        if event.persistence != self._persistence:
            raise AuditWriteError(
                f"{self._source.value} 事件的 persistence 必须是 {self._persistence.value}"
            )

        if self._source == AuditSource.TOOL_AUDIT:
            if conn is not None:
                raise AuditWriteError("TOOL_AUDIT 不参与 SQLite 事务，record 不接受 conn")
            return self._record_tool(event)

        if self._source == AuditSource.KNOWLEDGE and conn is not None:
            raise AuditWriteError(
                "KNOWLEDGE 保持既有独立事件事务，record 不接受调用方 conn；请以 conn=None 调用"
            )

        sql, params = self._prepare_persisted(event)
        if conn is None:
            # 独立事务：提交/回滚由本 sink 自己的事务边界负责（与既有生产者一致）。
            with self._db.transaction() as own_conn:
                own_conn.execute(sql, params)
        else:
            # 调用方事务连接：只执行 INSERT，绝不 commit/rollback/BEGIN。
            if not hasattr(conn, "execute"):
                raise TypeError("conn 必须是可执行 SQL 的数据库连接")
            conn.execute(sql, params)
        return event.event_id

    # ---------------- persisted preparation ----------------
    def _prepare_persisted(self, event: AuditEvent) -> tuple[str, tuple[Any, ...]]:
        _validate_timestamp(event.timestamp)
        if self._source == AuditSource.KNOWLEDGE:
            return self._prepare_knowledge(event)
        return self._prepare_detail(event)

    def _prepare_knowledge(self, event: AuditEvent) -> tuple[str, tuple[Any, ...]]:
        expected = {
            "id": event.source_event_id,
            "event_type": event.event_type,
            "actor": event.actor,
            "target_type": event.target_type,
            "target_id": event.target_id,
            "payload": event.details,
            "created_at": event.timestamp,
        }
        _validate_raw_columns(event.raw_payload, expected, self._source)
        try:
            payload_json = json.dumps(event.details, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError, RecursionError) as exc:
            raise AuditWriteError(f"knowledge details 无法序列化为 JSON payload: {exc}") from exc
        sql = ("INSERT INTO knowledge_events "
               "(id, event_type, actor, target_type, target_id, payload, created_at) "
               "VALUES (?,?,?,?,?,?,?)")
        params = (
            event.source_event_id,
            event.event_type,
            event.actor,
            event.target_type,
            event.target_id,
            payload_json,
            event.timestamp,
        )
        return sql, params

    def _prepare_detail(self, event: AuditEvent) -> tuple[str, tuple[Any, ...]]:
        table, id_col, canonical_target_type = _DETAIL_SPECS[self._source]
        if event.target_type != canonical_target_type:
            raise AuditWriteError(
                f"{self._source.value} 的 target_type 必须是 {canonical_target_type!r}"
                f"（收到 {event.target_type!r}）；目标表无法保存其他 target_type"
            )
        numeric_id = _parse_persisted_id(self._source, event.source_event_id)

        extra_detail_keys = sorted(set(event.details) - {"detail"})
        if extra_detail_keys:
            raise AuditWriteError(
                f"{self._source.value} 目标表只有 detail 文本列，无法无损保存 details 键: "
                f"{extra_detail_keys}"
            )
        detail = event.details.get("detail", "")
        if not isinstance(detail, str):
            raise AuditWriteError(
                f"{self._source.value} 的 details['detail'] 必须是 str，"
                "否则查询读回时会发生类型变化"
            )

        expected = {
            "id": numeric_id,
            id_col: event.target_id,
            "event_type": event.event_type,
            "actor": event.actor,
            "detail": detail,
            "created_at": event.timestamp,
        }
        if event.raw_payload:
            raw = event.raw_payload
            unknown = sorted(set(raw) - set(expected))
            if unknown:
                raise AuditWriteError(
                    f"{self._source.value} 的 raw_payload 包含目标表无法无损保存的字段: "
                    f"{unknown}"
                )
            if "id" in raw and (type(raw["id"]) is not int or raw["id"] != numeric_id):
                raise AuditWriteError(
                    f"{self._source.value} 的 raw_payload['id'] 必须是整数 {numeric_id}"
                )
            for key, value in raw.items():
                if key != "id" and value != expected[key]:
                    raise AuditWriteError(
                        f"{self._source.value} 的 raw_payload[{key!r}] 与事件/落库字段不一致，"
                        "无法同时无损保存"
                    )

        sql = (f"INSERT INTO {table} (id, {id_col}, event_type, actor, detail, created_at) "
               "VALUES (?,?,?,?,?,?)")
        params = (
            numeric_id,
            event.target_id,
            event.event_type,
            event.actor,
            detail,
            event.timestamp,
        )
        return sql, params

    # ---------------- VOLATILE tool audit ----------------
    def _record_tool(self, event: AuditEvent) -> str:
        if "source_event_id" not in event.missing_fields:
            raise AuditWriteError(
                "TOOL_AUDIT 事件必须在 missing_fields 中声明 source_event_id 缺失"
            )
        for field_name in ("actor", "timestamp", "target_type", "target_id"):
            if getattr(event, field_name) != "":
                raise AuditWriteError(
                    f"TOOL_AUDIT 的内存日志无法保存 {field_name}；该字段必须保持为空"
                )
        if event.raw_payload and event.details and event.raw_payload != event.details:
            raise AuditWriteError(
                "TOOL_AUDIT 的 raw_payload 与 details 不一致，无法无损选择单条日志内容"
            )
        entry = event.raw_payload or event.details
        if not entry:
            raise AuditWriteError("TOOL_AUDIT 需要非空 details 或 raw_payload 作为日志内容")
        expected_type, derived_type = _tool_entry_expected_type(entry)
        if event.event_type != expected_type:
            raise AuditWriteError(
                f"TOOL_AUDIT 的 event_type={event.event_type!r} 与日志内容查询映射"
                f" {expected_type!r} 不一致，会丢失原始事件类型"
            )
        if derived_type and "event_type" not in event.missing_fields:
            raise AuditWriteError(
                "TOOL_AUDIT 日志没有 event_type/action，必须在 missing_fields 中声明 event_type 缺失"
            )
        self._tool_log.append(copy.deepcopy(dict(entry)))
        return event.event_id
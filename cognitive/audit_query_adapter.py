"""M6-A4.3 统一审计只读查询适配器（AuditQuery 的只读实现）。

边界：
- 始终以 `Database(path, readonly=True)` 重新打开独立 mode=ro 连接，只执行 SELECT；
- 不初始化 schema、不执行任何 INSERT/UPDATE/DELETE、不迁移事件、不改变生产者；
- 不把 ToolRegistry 内存日志持久化；每次查询开始时先取一次一致的内存快照，
  再基于同一快照过滤与分页，并标记为 VOLATILE；
- 时间字段保留来源原始字符串用于展示与游标；时间过滤/跨来源排序按规范 UTC ISO 解析值比较，
  非法时间值显式抛出 AuditTimestampError，不静默排除；
- 游标使用完整排序键（规范 UTC 时间、source、source_event_id），分页采用严格 `>` 条件。
"""
from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping

from audit.audit_port import (
    AuditCursor,
    AuditEvent,
    AuditQueryRequest,
    AuditQueryResult,
    AuditSource,
    AuditTimestampError,
    parse_event_id,
    parse_utc_timestamp,
)
from memory.database import Database


class AuditDataError(ValueError):
    """来源行无法映射为 AuditEvent（例如缺少必要 event_type/id）时显式报错。"""


_KNOWLEDGE_TABLE = "knowledge_events"
_DETAIL_SPECS: dict[AuditSource, tuple[str, str, str]] = {
    AuditSource.LEARNING_TASK: ("learning_task_events", "task_id", "learning_task"),
    AuditSource.TRAINING_JOB: ("training_job_events", "job_id", "training_job"),
    AuditSource.MODEL_VERSION: ("model_version_events", "model_version_id", "model_version"),
    AuditSource.TEACHER_REVIEW: ("teacher_review_events", "item_id", "teacher_review_item"),
}
_PERSISTED_SOURCES = (
    AuditSource.KNOWLEDGE,
    AuditSource.LEARNING_TASK,
    AuditSource.TRAINING_JOB,
    AuditSource.MODEL_VERSION,
    AuditSource.TEACHER_REVIEW,
)


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)


def _row_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, Mapping):
        return {str(k): copy.deepcopy(v) for k, v in row.items()}
    keys = getattr(row, "keys", None)
    if keys is None:
        raise AuditDataError("SQLite 行不支持 keys()")
    return {str(k): copy.deepcopy(row[k]) for k in keys()}


class AuditQueryAdapter:
    """实现 `AuditQuery` 的只读聚合适配器（五张持久化事件表 + 可选 ToolRegistry 快照）。"""

    readonly = True

    def __init__(self, source: Any, tool_registry: Any | None = None, *,
                 snapshot_scope: str | None = None, tool_log: Any | None = None):
        """接受 Database / 路径 / 带 .db.path 的对象；无论传入是否只读，都重新以 mode=ro 打开。

        ``tool_registry`` 可为具有 ``audit_log`` 属性的 ToolRegistry（或直接传入内存 list，
        亦可用 ``tool_log`` 关键字）。``snapshot_scope`` 可显式固定 ToolRegistry 定位符命名空间。
        """
        if isinstance(source, Database):
            db_path = Path(source.path)
        elif isinstance(source, (str, Path)):
            db_path = Path(source)
        elif getattr(source, "db", None) is not None and hasattr(source.db, "path"):
            db_path = Path(source.db.path)
        elif hasattr(source, "path"):
            db_path = Path(source.path)
        else:
            raise TypeError("AuditQueryAdapter 需要 Database、数据库路径或带 .db.path 的对象")
        self.db_path = db_path.resolve()
        self._db = Database(self.db_path, readonly=True)
        if tool_registry is None and tool_log is not None:
            tool_registry = tool_log
        self._tool_registry = tool_registry
        if snapshot_scope is not None:
            if not isinstance(snapshot_scope, str) or not snapshot_scope:
                raise ValueError("snapshot_scope 必须是非空字符串")
            self._snapshot_scope = snapshot_scope
        elif tool_registry is not None:
            self._snapshot_scope = f"registry-{id(tool_registry):x}"
        else:
            self._snapshot_scope = "none"

    # ---------------- read-only SQLite snapshot ----------------
    @contextmanager
    def _snapshot_connection(self) -> Iterator[Any]:
        """单个只读连接 + 单个只读事务，保证跨表 SELECT 使用一致视图。"""
        with self._db.cursor() as conn:
            conn.execute("BEGIN")
            try:
                yield conn
            finally:
                conn.rollback()

    @staticmethod
    def _table_exists(conn: Any, table: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        return row is not None

    # ---------------- row mapping ----------------
    @staticmethod
    def _knowledge_row(row: Any) -> AuditEvent:
        raw = _row_dict(row)
        source_event_id = _text(raw.get("id"))
        payload_raw = raw.get("payload", "{}")
        if isinstance(payload_raw, str):
            try:
                parsed = json.loads(payload_raw)
            except Exception as exc:  # 保留坏 payload 原文，不丢整条审计事件
                raw["payload"] = payload_raw
                details: dict[str, Any] = {
                    "payload": payload_raw,
                    "payload_parse_error": str(exc),
                }
            else:
                raw["payload"] = copy.deepcopy(parsed)
                details = parsed if isinstance(parsed, dict) else {"payload": parsed}
        else:
            details = payload_raw if isinstance(payload_raw, dict) else {"payload": payload_raw}
        try:
            return AuditEvent(
                source=AuditSource.KNOWLEDGE,
                source_event_id=source_event_id,
                event_type=_text(raw.get("event_type")),
                actor=_text(raw.get("actor")),
                timestamp=_text(raw.get("created_at")),
                target_type=_text(raw.get("target_type")),
                target_id=_text(raw.get("target_id")),
                details=copy.deepcopy(details),
                raw_payload=copy.deepcopy(raw),
            )
        except (TypeError, ValueError) as exc:
            raise AuditDataError(
                f"knowledge_events 行 id={source_event_id!r} 无法映射为 AuditEvent: {exc}"
            ) from exc

    @staticmethod
    def _detail_row(source: AuditSource, row: Any,
                    id_col: str, target_type: str) -> AuditEvent:
        raw = _row_dict(row)
        source_event_id = _text(raw.get("id"))
        detail_raw = raw.get("detail", "")
        detail_text = _text(detail_raw)
        try:
            return AuditEvent(
                source=source,
                source_event_id=source_event_id,
                event_type=_text(raw.get("event_type")),
                actor=_text(raw.get("actor")),
                timestamp=_text(raw.get("created_at")),
                target_type=target_type,
                target_id=_text(raw.get(id_col)),
                details={"detail": detail_text},
                raw_payload=copy.deepcopy(raw),
            )
        except (TypeError, ValueError) as exc:
            raise AuditDataError(
                f"{source.value} 行 id={source_event_id!r} 无法映射为 AuditEvent: {exc}"
            ) from exc

    def _load_persisted(self, conn: Any, source: AuditSource) -> list[AuditEvent]:
        if source == AuditSource.KNOWLEDGE:
            if not self._table_exists(conn, _KNOWLEDGE_TABLE):
                return []
            rows = conn.execute(f"SELECT * FROM {_KNOWLEDGE_TABLE} ORDER BY rowid").fetchall()
            return [self._knowledge_row(r) for r in rows]
        spec = _DETAIL_SPECS.get(source)
        if spec is None:
            return []
        table, id_col, target_type = spec
        if not self._table_exists(conn, table):
            return []
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
        return [self._detail_row(source, r, id_col, target_type) for r in rows]

    # ---------------- ToolRegistry VOLATILE snapshot ----------------
    def _tool_snapshot_entries(self) -> list[Any]:
        if self._tool_registry is None:
            return []
        if isinstance(self._tool_registry, (list, tuple)):
            return copy.deepcopy(list(self._tool_registry))
        log = getattr(self._tool_registry, "audit_log", None)
        if log is None:
            return []
        # 单次查询只取一次深拷贝快照，之后过滤/分页都只看这份快照。
        return copy.deepcopy(list(log))

    def _tool_event(self, index: int, entry: Any) -> AuditEvent:
        if isinstance(entry, Mapping):
            raw = copy.deepcopy(dict(entry))
        else:
            raw = {"value": copy.deepcopy(entry)}
        original_event_type = None
        for key in ("event_type", "action"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                original_event_type = value
                break
        missing = ["source_event_id"]
        if original_event_type is None:
            if "tool" in raw and ("risk" in raw or "approved" in raw):
                event_type = "TOOL_INVOKED"   # invoke 日志无 action；显式归类，raw 原样保留
            else:
                event_type = "TOOL_EVENT_UNKNOWN"
            missing.append("event_type")
        else:
            event_type = original_event_type
        locator = f"snapshot:{self._snapshot_scope}:{index}"
        try:
            return AuditEvent(
                source=AuditSource.TOOL_AUDIT,
                source_event_id=locator,
                event_type=event_type,
                actor="", timestamp="", target_type="", target_id="",
                details=copy.deepcopy(raw), raw_payload=copy.deepcopy(raw),
                missing_fields=tuple(missing),
            )
        except (TypeError, ValueError) as exc:
            raise AuditDataError(
                f"ToolRegistry audit_log 第 {index} 条无法映射为 AuditEvent: {exc}"
            ) from exc

    def _tool_events(self) -> list[AuditEvent]:
        return [self._tool_event(i, e) for i, e in enumerate(self._tool_snapshot_entries())]

    # ---------------- canonical time / order keys ----------------
    @staticmethod
    def _event_parsed_time(event: AuditEvent) -> datetime:
        try:
            return parse_utc_timestamp(event.timestamp)
        except AuditTimestampError as exc:
            raise AuditTimestampError(
                f"事件 {event.event_id} 的 timestamp 非法（不能静默排除）: {exc}"
            ) from exc

    def _event_order_key(self, event: AuditEvent) -> tuple[int, datetime | None, str, str]:
        if event.timestamp == "":
            return (0, None, event.source.value, event.source_event_id)
        return (1, self._event_parsed_time(event), event.source.value, event.source_event_id)

    @staticmethod
    def _cursor_order_key(cursor: AuditCursor) -> tuple[int, datetime | None, str, str]:
        if cursor.timestamp == "":
            return (0, None, cursor.source.value, cursor.source_event_id)
        try:
            parsed = parse_utc_timestamp(cursor.timestamp)
        except AuditTimestampError as exc:
            raise AuditTimestampError(f"游标 timestamp 非法: {exc}") from exc
        return (1, parsed, cursor.source.value, cursor.source_event_id)

    # ---------------- source / request helpers ----------------
    @staticmethod
    def _selected_sources(request: AuditQueryRequest) -> tuple[AuditSource, ...]:
        if request.sources:
            raw: list[AuditSource] = []
            for s in request.sources:
                if s not in raw:
                    raw.append(s)
        else:
            raw = list(AuditSource)
        return tuple(
            s for s in raw
            if not (s == AuditSource.TOOL_AUDIT and not request.include_volatile)
        )

    @staticmethod
    def _empty_for_request(request: AuditQueryRequest) -> AuditQueryResult:
        selected = AuditQueryAdapter._selected_sources(request)
        return AuditQueryResult(
            events=(), next_cursor=None, sources_queried=selected,
            volatile_included=AuditSource.TOOL_AUDIT in selected,
        )

    # ---------------- AuditQuery ----------------
    def list_events(self, request: AuditQueryRequest) -> AuditQueryResult:
        if not isinstance(request, AuditQueryRequest):
            raise TypeError("request 必须是 AuditQueryRequest")
        selected = self._selected_sources(request)
        if not selected:
            return AuditQueryResult(events=(), next_cursor=None,
                                    sources_queried=(), volatile_included=False)
        since_dt = parse_utc_timestamp(request.since) if request.since is not None else None
        until_dt = parse_utc_timestamp(request.until) if request.until is not None else None
        cursor_key = self._cursor_order_key(request.cursor) if request.cursor is not None else None

        # 先取一致快照：SQLite 跨表只读事务 + ToolRegistry 单次深拷贝列表。
        with self._snapshot_connection() as conn:
            candidates: list[AuditEvent] = []
            for source in selected:
                if source == AuditSource.TOOL_AUDIT:
                    continue
                candidates.extend(self._load_persisted(conn, source))
        if AuditSource.TOOL_AUDIT in selected:
            candidates.extend(self._tool_events())

        rows: list[tuple[tuple[int, datetime | None, str, str], AuditEvent]] = []
        for event in candidates:
            if request.event_types and event.event_type not in request.event_types:
                continue
            if request.actor is not None and event.actor != request.actor:
                continue
            if request.target_type is not None and event.target_type != request.target_type:
                continue
            if request.target_id is not None and event.target_id != request.target_id:
                continue
            if since_dt is not None or until_dt is not None:
                if event.timestamp == "":
                    # 无时间事件无法判定是否落在范围，按契约在时间范围查询中排除（不伪造时间）。
                    continue
                event_dt = self._event_parsed_time(event)
                if since_dt is not None and event_dt < since_dt:
                    continue
                if until_dt is not None and event_dt >= until_dt:
                    continue
                key: tuple[int, datetime | None, str, str] = (
                    1, event_dt, event.source.value, event.source_event_id)
            else:
                key = self._event_order_key(event)
            if cursor_key is not None and not (key > cursor_key):
                continue
            rows.append((key, event))

        rows.sort(key=lambda item: item[0])
        page_rows = rows[:request.limit]
        events = tuple(event for _, event in page_rows)
        has_more = len(rows) > request.limit
        next_cursor = AuditCursor.from_event(events[-1]) if has_more and events else None
        return AuditQueryResult(
            events=events,
            next_cursor=next_cursor,
            sources_queried=selected,
            volatile_included=AuditSource.TOOL_AUDIT in selected,
        )

    def get_event(self, event_id: str) -> AuditEvent | None:
        if not isinstance(event_id, str):
            raise TypeError("event_id 必须是 str")
        try:
            source, source_event_id = parse_event_id(event_id)
        except (TypeError, ValueError):
            # 未知来源/非命名空间字符串都按“不存在”处理，不产生伪事件。
            return None
        if source_event_id == "":
            return None
        if source == AuditSource.TOOL_AUDIT:
            for event in self._tool_events():
                if event.source_event_id == source_event_id:
                    return event
            return None
        with self._snapshot_connection() as conn:
            if source == AuditSource.KNOWLEDGE:
                if not self._table_exists(conn, _KNOWLEDGE_TABLE):
                    return None
                row = conn.execute(
                    f"SELECT * FROM {_KNOWLEDGE_TABLE} WHERE id=?", (source_event_id,)
                ).fetchone()
                return self._knowledge_row(row) if row is not None else None
            spec = _DETAIL_SPECS.get(source)
            if spec is None:
                return None
            table, id_col, target_type = spec
            if not self._table_exists(conn, table):
                return None
            row = conn.execute(
                f"SELECT * FROM {table} WHERE id=?", (source_event_id,)
            ).fetchone()
            if row is None:
                return None
            return self._detail_row(source, row, id_col, target_type)

    def list_by_actor(self, actor: str,
                      request: AuditQueryRequest | None = None) -> AuditQueryResult:
        if not isinstance(actor, str):
            raise TypeError("actor 必须是 str")
        if request is None:
            request = AuditQueryRequest()
        if not isinstance(request, AuditQueryRequest):
            raise TypeError("request 必须是 AuditQueryRequest 或 None")
        if request.actor is not None and request.actor != actor:
            return self._empty_for_request(request)
        return self.list_events(replace(request, actor=actor))

    def list_by_target(self, target_type: str, target_id: str,
                       request: AuditQueryRequest | None = None) -> AuditQueryResult:
        if not isinstance(target_type, str) or not isinstance(target_id, str):
            raise TypeError("target_type/target_id 必须是 str")
        if request is None:
            request = AuditQueryRequest()
        if not isinstance(request, AuditQueryRequest):
            raise TypeError("request 必须是 AuditQueryRequest 或 None")
        if ((request.target_type is not None and request.target_type != target_type)
                or (request.target_id is not None and request.target_id != target_id)):
            return self._empty_for_request(request)
        return self.list_events(replace(
            request, target_type=target_type, target_id=target_id))

    def list_by_source(self, source: AuditSource,
                       request: AuditQueryRequest | None = None) -> AuditQueryResult:
        if isinstance(source, str) and not isinstance(source, AuditSource):
            source = AuditSource(source)
        if not isinstance(source, AuditSource):
            raise TypeError("source 必须是 AuditSource")
        if request is None:
            request = AuditQueryRequest()
        if not isinstance(request, AuditQueryRequest):
            raise TypeError("request 必须是 AuditQueryRequest 或 None")
        if request.sources and source not in request.sources:
            return AuditQueryResult(events=(), next_cursor=None,
                                    sources_queried=(), volatile_included=False)
        return self.list_events(replace(request, sources=(source,)))
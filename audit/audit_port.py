"""M6-A4.2 统一审计 DTO 与读写契约（只定义类型与协议，不含数据库查询/写入实现）。

边界：
- 本模块只依赖标准库，不导入 Repository、Database、memory.*、assistant 或任何事件生产者；
- 不包含数据库查询、事件表写入、ToolRegistry 持久化或 schema 初始化；
- 所有 DTO 为 frozen dataclass；只读查询/写入适配实现留待 A4.3/A4.4。
- `AuditEvent.event_id` 是来源命名空间下的确定性逻辑 ID：``source:source_event_id``，
  不替代原始来源 ID（``source_event_id`` 仍独立保存）。
- TOOL_AUDIT 没有任何原始事件 ID/时间/actor/target：`source_event_id` 保存适配器赋予的
  快照内稳定定位符（如 ``snapshot:<id>:<index>``），`missing_fields` 必须显式包含
  ``"source_event_id"`` 以及缺失的原始字段，且 persistence 固定为 VOLATILE。
- `raw_payload` 保存原始事件完整字段；`details` 是规范化后的结构化内容，二者独立。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence

__all__ = [
    "AuditSource",
    "AuditPersistence",
    "AuditEvent",
    "AuditQueryRequest",
    "AuditCursor",
    "AuditQueryResult",
    "AuditQuery",
    "AuditSink",
    "AuditTimestampError",
    "make_event_id",
    "parse_event_id",
    "parse_utc_timestamp",
    "event_sort_key",
]


class AuditTimestampError(ValueError):
    """UTC ISO-8601 时间值非法/不明确；查询层必须显式报错，不能静默排除。"""


def parse_utc_timestamp(value: str) -> datetime:
    """把带时区的 ISO-8601 字符串解析为 UTC aware datetime。

    允许 ``Z`` 或 ``±HH:MM`` 偏移，支持小数秒；要求显式时区，拒绝 naive/非法值。
    保留原始字符串用于展示与游标，聚合比较使用本函数返回的规范 UTC 值。
    """
    if not isinstance(value, str):
        raise TypeError("timestamp 必须是 str")
    text = value.strip()
    if not text:
        raise AuditTimestampError("时间戳不能为空")
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise AuditTimestampError(f"非法 ISO-8601 时间戳: {value!r}") from exc
    if parsed.tzinfo is None:
        raise AuditTimestampError(f"时间戳缺少时区（必须是 UTC ISO-8601）: {value!r}")
    return parsed.astimezone(timezone.utc)


class AuditSource(str, Enum):
    """审计来源；取值与现有实际存储/容器一一对应。"""

    KNOWLEDGE = "knowledge"              # knowledge_events
    LEARNING_TASK = "learning_task"      # learning_task_events
    TRAINING_JOB = "training_job"        # training_job_events
    MODEL_VERSION = "model_version"      # model_version_events
    TEACHER_REVIEW = "teacher_review"    # teacher_review_events
    TOOL_AUDIT = "tool_audit"            # ToolRegistry.audit_log（内存，VOLATILE）


class AuditPersistence(str, Enum):
    """事件持久性；VOLATILE 不能被伪装/标注为 PERSISTED。"""

    PERSISTED = "PERSISTED"
    VOLATILE = "VOLATILE"


_PERSISTED_SOURCES = frozenset({
    AuditSource.KNOWLEDGE,
    AuditSource.LEARNING_TASK,
    AuditSource.TRAINING_JOB,
    AuditSource.MODEL_VERSION,
    AuditSource.TEACHER_REVIEW,
})


def make_event_id(source: AuditSource, source_event_id: str) -> str:
    """由来源与原始事件 ID 确定性生成命名空间逻辑 ID。"""
    if not isinstance(source, AuditSource):
        raise TypeError("source 必须是 AuditSource")
    if not isinstance(source_event_id, str):
        raise TypeError("source_event_id 必须是 str")
    return f"{source.value}:{source_event_id}"


def parse_event_id(event_id: str) -> tuple[AuditSource, str]:
    """解析 ``source:source_event_id``；只允许一个来源命名空间前缀。"""
    if not isinstance(event_id, str):
        raise TypeError("event_id 必须是 str")
    prefix, sep, source_event_id = event_id.partition(":")
    if not sep or not prefix:
        raise ValueError("event_id 格式必须为 source:source_event_id")
    try:
        source = AuditSource(prefix)
    except ValueError as exc:
        raise ValueError(f"未知审计来源: {prefix}") from exc
    return source, source_event_id


def _as_tuple(value: Sequence[Any] | None, name: str) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} 必须是序列")
    return tuple(value)


def _copy_mapping(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} 必须是 mapping")
    # 深拷贝，避免 details/raw_payload 与外部对象或彼此共享可变引用。
    return copy.deepcopy(dict(value))


@dataclass(frozen=True)
class AuditEvent:
    """统一审计事件视图；保留来源原值与缺失标记，不补造字段。"""

    source: AuditSource
    source_event_id: str
    event_type: str
    actor: str = ""
    timestamp: str = ""
    target_type: str = ""
    target_id: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    raw_payload: dict[str, Any] = field(default_factory=dict)
    persistence: AuditPersistence | None = None
    missing_fields: tuple[str, ...] = ()
    event_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.source, AuditSource):
            raise TypeError("source 必须是 AuditSource")
        if not isinstance(self.source_event_id, str):
            raise TypeError("source_event_id 必须是 str")
        if not self.source_event_id:
            # TOOL_AUDIT 无原始事件 ID：适配器必须给出快照内稳定定位符
            # （如 snapshot:<id>:<index>），同时用 missing_fields 标出原始 ID 缺失。
            raise ValueError("source_event_id 必须非空，以保证 event_id 在来源命名空间内唯一")
        if not isinstance(self.event_type, str) or not self.event_type.strip():
            raise ValueError("event_type 必须是非空 str")
        for name in ("actor", "timestamp", "target_type", "target_id", "event_id"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} 必须是 str")
        details = _copy_mapping(self.details, "details")
        raw_payload = _copy_mapping(self.raw_payload, "raw_payload")

        # 持久性由来源固定：TOOL_AUDIT 只能 VOLATILE，其余来源只能 PERSISTED。
        persistence = self.persistence
        if persistence is None:
            persistence = (AuditPersistence.VOLATILE
                           if self.source == AuditSource.TOOL_AUDIT
                           else AuditPersistence.PERSISTED)
        if not isinstance(persistence, AuditPersistence):
            raise TypeError("persistence 必须是 AuditPersistence")
        if self.source == AuditSource.TOOL_AUDIT and persistence != AuditPersistence.VOLATILE:
            raise ValueError("TOOL_AUDIT 事件必须是 VOLATILE，不能伪装为 PERSISTED")
        if self.source in _PERSISTED_SOURCES and persistence != AuditPersistence.PERSISTED:
            raise ValueError("持久化事件来源必须是 PERSISTED")

        expected_id = make_event_id(self.source, self.source_event_id)
        if self.event_id and self.event_id != expected_id:
            raise ValueError(
                f"event_id 必须等于来源命名空间 ID {expected_id!r}，不能替换原始 source_event_id"
            )

        # 缺失字段显式记录：空值保持为空，同时自动合并显式声明的缺失字段。
        explicit_missing: list[str] = []
        for item in _as_tuple(self.missing_fields, "missing_fields"):
            if not isinstance(item, str) or not item:
                raise TypeError("missing_fields 元素必须是非空 str")
            if item not in explicit_missing:
                explicit_missing.append(item)
        derived: list[str] = []
        for field_name in ("source_event_id", "actor", "timestamp", "target_type", "target_id"):
            if getattr(self, field_name) == "":
                derived.append(field_name)
        missing: list[str] = []
        for item in [*derived, *explicit_missing]:
            if item not in missing:
                missing.append(item)

        object.__setattr__(self, "event_id", expected_id)
        object.__setattr__(self, "persistence", persistence)
        object.__setattr__(self, "details", details)
        object.__setattr__(self, "raw_payload", raw_payload)
        object.__setattr__(self, "missing_fields", tuple(missing))

    @property
    def sort_key(self) -> tuple[str, str, str]:
        """统一稳定排序键；只保证确定性，不代表严格因果顺序。"""
        return (self.timestamp, self.source.value, self.source_event_id)

    @property
    def is_volatile(self) -> bool:
        return self.persistence == AuditPersistence.VOLATILE

    @property
    def is_persisted(self) -> bool:
        return self.persistence == AuditPersistence.PERSISTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "source": self.source.value,
            "source_event_id": self.source_event_id,
            "event_type": self.event_type,
            "actor": self.actor,
            "timestamp": self.timestamp,
            "target_type": self.target_type,
            "target_id": self.target_id,
            "details": copy.deepcopy(self.details),
            "raw_payload": copy.deepcopy(self.raw_payload),
            "persistence": self.persistence.value if self.persistence else "",
            "missing_fields": list(self.missing_fields),
        }


@dataclass(frozen=True)
class AuditCursor:
    """分页游标：包含完整排序键，不能只用 timestamp。"""

    timestamp: str
    source: AuditSource
    source_event_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, str):
            raise TypeError("timestamp 必须是 str")
        if isinstance(self.source, str) and not isinstance(self.source, AuditSource):
            # 允许 JSON 反序列化时字符串化；仍拒绝未知来源。
            object.__setattr__(self, "source", AuditSource(self.source))
        if not isinstance(self.source, AuditSource):
            raise TypeError("source 必须是 AuditSource")
        if not isinstance(self.source_event_id, str):
            raise TypeError("source_event_id 必须是 str")

    @property
    def sort_key(self) -> tuple[str, str, str]:
        return (self.timestamp, self.source.value, self.source_event_id)

    @property
    def event_id(self) -> str:
        return make_event_id(self.source, self.source_event_id)

    @classmethod
    def from_event(cls, event: AuditEvent) -> "AuditCursor":
        if not isinstance(event, AuditEvent):
            raise TypeError("from_event 需要 AuditEvent")
        return cls(timestamp=event.timestamp, source=event.source,
                   source_event_id=event.source_event_id)

    def to_dict(self) -> dict[str, str]:
        return {"timestamp": self.timestamp, "source": self.source.value,
                "source_event_id": self.source_event_id}


@dataclass(frozen=True)
class AuditQueryRequest:
    """统一审计查询请求；时间范围语义为 [since, until)，边界按规范 UTC ISO 解析后比较。"""

    since: str | None = None
    until: str | None = None
    sources: tuple[AuditSource, ...] = ()
    event_types: tuple[str, ...] = ()
    actor: str | None = None
    target_type: str | None = None
    target_id: str | None = None
    include_volatile: bool = True
    limit: int = 100
    cursor: AuditCursor | None = None

    def __post_init__(self) -> None:
        for name in ("since", "until"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, str):
                    raise TypeError(f"{name} 必须是 str 或 None")
                if not value.strip():
                    raise ValueError(f"{name} 不能为空字符串；不需要时间过滤请用 None")
        if self.since is not None:
            parse_utc_timestamp(self.since)
        if self.until is not None:
            parse_utc_timestamp(self.until)
        # 不做原始字符串字典序比较：允许不同 UTC 写法/偏移混用，按规范 UTC 比较；
        # 单个边界也必须是合法带时区 UTC ISO 字符串，非法值显式报错。
        if self.since is not None and self.until is not None:
            if parse_utc_timestamp(self.since) > parse_utc_timestamp(self.until):
                raise ValueError("since 不能晚于 until")

        sources = []
        for item in _as_tuple(self.sources, "sources"):
            if isinstance(item, AuditSource):
                sources.append(item)
            elif isinstance(item, str):
                sources.append(AuditSource(item))
            else:
                raise TypeError("sources 元素必须是 AuditSource")
        event_types = []
        for item in _as_tuple(self.event_types, "event_types"):
            if not isinstance(item, str):
                raise TypeError("event_types 元素必须是 str")
            event_types.append(item)
        for name in ("actor", "target_type", "target_id"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} 必须是 str 或 None")
        if not isinstance(self.include_volatile, bool):
            raise TypeError("include_volatile 必须是 bool")
        if not isinstance(self.limit, int) or isinstance(self.limit, bool):
            raise TypeError("limit 必须是整数")
        if self.limit < 1:
            raise ValueError("limit 必须 >= 1")
        if self.cursor is not None and not isinstance(self.cursor, AuditCursor):
            raise TypeError("cursor 必须是 AuditCursor 或 None")

        object.__setattr__(self, "sources", tuple(sources))
        object.__setattr__(self, "event_types", tuple(event_types))

    @property
    def empty_filters(self) -> bool:
        return (self.since is None and self.until is None and not self.sources
                and not self.event_types and self.actor is None and self.target_type is None
                and self.target_id is None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "since": self.since, "until": self.until,
            "sources": [s.value for s in self.sources],
            "event_types": list(self.event_types),
            "actor": self.actor, "target_type": self.target_type, "target_id": self.target_id,
            "include_volatile": self.include_volatile, "limit": self.limit,
            "cursor": self.cursor.to_dict() if self.cursor else None,
        }


@dataclass(frozen=True)
class AuditQueryResult:
    """统一查询结果；空结果使用空 tuple 与 next_cursor=None 明确表达。"""

    events: tuple[AuditEvent, ...] = ()
    next_cursor: AuditCursor | None = None
    sources_queried: tuple[AuditSource, ...] = ()
    volatile_included: bool = False

    def __post_init__(self) -> None:
        events = _as_tuple(self.events, "events")
        for event in events:
            if not isinstance(event, AuditEvent):
                raise TypeError("events 元素必须是 AuditEvent")
        if self.next_cursor is not None and not isinstance(self.next_cursor, AuditCursor):
            raise TypeError("next_cursor 必须是 AuditCursor 或 None")
        sources = []
        for item in _as_tuple(self.sources_queried, "sources_queried"):
            if isinstance(item, AuditSource):
                sources.append(item)
            elif isinstance(item, str):
                sources.append(AuditSource(item))
            else:
                raise TypeError("sources_queried 元素必须是 AuditSource")
        if not isinstance(self.volatile_included, bool):
            raise TypeError("volatile_included 必须是 bool")
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "sources_queried", tuple(sources))

    @property
    def is_empty(self) -> bool:
        return not self.events

    @property
    def has_more(self) -> bool:
        return self.next_cursor is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "events": [e.to_dict() for e in self.events],
            "next_cursor": self.next_cursor.to_dict() if self.next_cursor else None,
            "sources_queried": [s.value for s in self.sources_queried],
            "volatile_included": self.volatile_included,
        }


def event_sort_key(event: AuditEvent | AuditCursor) -> tuple[str, str, str]:
    """统一稳定排序键： (timestamp, source.value, source_event_id)。"""
    if not isinstance(event, (AuditEvent, AuditCursor)):
        raise TypeError("event_sort_key 需要 AuditEvent 或 AuditCursor")
    return event.sort_key


class AuditQuery(Protocol):
    """统一只读审计查询契约；实现（A4.3）必须只读，不写事件、不改状态。"""

    def list_events(self, request: AuditQueryRequest) -> AuditQueryResult:
        """按时间范围/来源/类型/actor/target/游标分页查询，按统一排序键升序返回。"""
        ...

    def get_event(self, event_id: str) -> AuditEvent | None:
        """按来源命名空间 event_id 获取单个事件；不存在返回 None。"""
        ...

    def list_by_actor(self, actor: str,
                      request: AuditQueryRequest | None = None) -> AuditQueryResult:
        """按 actor 精确过滤；request 为空时使用默认 AuditQueryRequest(actor=actor)。"""
        ...

    def list_by_target(self, target_type: str, target_id: str,
                       request: AuditQueryRequest | None = None) -> AuditQueryResult:
        """按 target_type + target_id 精确过滤。"""
        ...

    def list_by_source(self, source: AuditSource,
                       request: AuditQueryRequest | None = None) -> AuditQueryResult:
        """按来源精确过滤（可同时继承 request 的其他过滤/分页条件）。"""
        ...


class AuditSink(Protocol):
    """单源写入适配契约（A4.4 实现）；不是跨表统一数据库写入连接。

    适配器必须：
    - 只把事件路由到自身来源的既有写入入口，不 fan-out 到其他表；
    - 允许调用方通过 ``conn`` 传入原业务事务连接并复用它，以保持原有事务边界；
    - 失败按原事务语义传播，不得吞错或后台补写；
    - TOOL_AUDIT 只能内存追加并保持 VOLATILE，不能伪装为持久化事件。
    """

    @property
    def source(self) -> AuditSource:
        ...

    @property
    def persistence(self) -> AuditPersistence:
        ...

    def record(self, event: AuditEvent, conn: Any | None = None) -> str:
        """记录单源事件；返回命名空间 event_id；``conn`` 为调用方原事务连接（可空）。"""
        ...
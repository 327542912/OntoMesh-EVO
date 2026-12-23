"""M6-A1 认知记忆读取接口契约（只定义类型与协议，不包含实现）。

边界约束：
- `MemoryReadPort` 是唯一事实读取与判定入口：检索、准入过滤、冲突识别、证据组装
  都由实现层完成；`AssistantRuntime` 不得再自行判断知识准入。
- 本模块只依赖 `core.types`，不导入 `assistant`、`memory.database` 或任何写入模块。
- 实现方必须基于 `Database(readonly=True)` 与 `Repository` 只读方法工作；
  不得调用 `init_schema`、`reset`、`transaction` 写入或任何 Node/Relation/Proposal 写方法。
- 只读端口不得暴露 `.db`、`.repo`、`.mem` 等可写句柄。
- 所有结果类型为 frozen dataclass，容器字段统一为 tuple；本模块不产生数据库写入。
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, Sequence

from core.types import ADMITTED_STATUSES

__all__ = [
    "AnswerDecision",
    "EvidenceRef",
    "ConflictRef",
    "MemoryHit",
    "MemoryQueryRequest",
    "MemoryQueryResult",
    "RevisionRecord",
    "LineageEntry",
    "NodeHistory",
    "MemoryReadPort",
]


class AnswerDecision(str, Enum):
    """事实性回答决策；只描述知识库证据状态，不代表模型生成质量。

    对应旧 `MemoryReader.answer` 的五态：
    - ANSWERABLE <- answered
    - CONFLICT <- conflict
    - INSUFFICIENT_EVIDENCE <- insufficient_evidence
    - NOT_FOUND <- unknown
    - NOT_ADMITTED <- inactive_only
    """

    ANSWERABLE = "ANSWERABLE"
    CONFLICT = "CONFLICT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NOT_FOUND = "NOT_FOUND"
    NOT_ADMITTED = "NOT_ADMITTED"


def _as_tuple(value: Sequence[Any] | None) -> tuple[Any, ...]:
    return tuple(value) if value is not None else ()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value):
        out = {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
        if isinstance(value, MemoryHit):
            out["admitted"] = value.admitted
        return out
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class EvidenceRef:
    """单条证据引用；证据 id 被引用但 evidence 表无记录时 missing=True。"""

    evidence_id: str
    source_type: str = ""
    source_ref: str = ""
    excerpt: str = ""
    license: str = ""
    content_hash: str = ""
    missing: bool = False

    @classmethod
    def missing_ref(cls, evidence_id: str) -> "EvidenceRef":
        return cls(evidence_id=evidence_id, missing=True)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self)


@dataclass(frozen=True)
class ConflictRef:
    """显式 ACTIVE CONTRADICTS 关系；node_id 是本次视图的锚点节点。"""

    relation_id: str
    node_id: str
    other_node_id: str
    other_title: str = ""
    other_status: str = ""
    other_version: int = 0
    other_content: str = ""
    relation_evidence: tuple[EvidenceRef, ...] = ()
    other_evidence: tuple[EvidenceRef, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "relation_evidence", _as_tuple(self.relation_evidence))
        object.__setattr__(self, "other_evidence", _as_tuple(self.other_evidence))

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self)


@dataclass(frozen=True)
class MemoryHit:
    """统一记忆命中视图；admitted 由 status 对 ADMITTED_STATUSES 派生，不单独存储。"""

    node_id: str
    node_type: str
    title: str
    content: str
    status: str
    version: int = 1
    confidence: float = 0.0
    lineage_id: str = ""
    score: float = 0.0
    evidence: tuple[EvidenceRef, ...] = ()
    conflicts: tuple[ConflictRef, ...] = ()
    updated_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", _as_tuple(self.evidence))
        object.__setattr__(self, "conflicts", _as_tuple(self.conflicts))

    @property
    def admitted(self) -> bool:
        status = self.status.value if isinstance(self.status, Enum) else self.status
        return status in ADMITTED_STATUSES

    def to_dict(self) -> dict[str, Any]:
        out = _jsonable(self)
        out["admitted"] = self.admitted
        return out


@dataclass(frozen=True)
class MemoryQueryRequest:
    """统一查询请求；由 MemoryReadPort 解释，不包含任何写入意图。"""

    query: str
    top_k: int = 3
    include_history: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise TypeError("query 必须是 str")
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k < 1:
            raise ValueError("top_k 必须是 >=1 的整数")
        if not isinstance(self.include_history, bool):
            raise TypeError("include_history 必须是 bool")


@dataclass(frozen=True)
class MemoryQueryResult:
    """统一查询结果：决策、当前准入命中、历史诊断命中、证据引用与完整冲突。"""

    query: str
    decision: AnswerDecision
    reason: str = ""
    hits: tuple[MemoryHit, ...] = ()
    inactive_hits: tuple[MemoryHit, ...] = ()
    citations: tuple[EvidenceRef, ...] = ()
    conflicts: tuple[ConflictRef, ...] = ()
    evidence_complete: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.decision, AnswerDecision):
            raise TypeError("decision 必须是 AnswerDecision")
        object.__setattr__(self, "hits", _as_tuple(self.hits))
        object.__setattr__(self, "inactive_hits", _as_tuple(self.inactive_hits))
        object.__setattr__(self, "citations", _as_tuple(self.citations))
        object.__setattr__(self, "conflicts", _as_tuple(self.conflicts))

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self)


@dataclass(frozen=True)
class RevisionRecord:
    """修订历史记录；保留原始 snapshot 与证据 id 列表，不覆盖旧版本。"""

    revision_id: int
    node_id: str
    version: int
    change_type: str
    snapshot: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    evidence_ids: tuple[str, ...] = ()
    actor: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_ids", _as_tuple(self.evidence_ids))

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self)


@dataclass(frozen=True)
class LineageEntry:
    node_id: str
    status: str
    version: int
    title: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self)


@dataclass(frozen=True)
class NodeHistory:
    node: MemoryHit
    revisions: tuple[RevisionRecord, ...] = ()
    lineage: tuple[LineageEntry, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "revisions", _as_tuple(self.revisions))
        object.__setattr__(self, "lineage", _as_tuple(self.lineage))

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self)


class MemoryReadPort(Protocol):
    """唯一事实读取与判定入口。

    实现约束：
    - 只依赖 `Database(readonly=True)` + `Repository` 只读查询；
    - 查询不得写数据库、不得调用 `init_schema`/`reset`/`transaction` 写操作；
    - `lookup` 的 `hits` 只能包含 `ADMITTED_STATUSES` 中的当前节点；
    - `inactive_hits` 只能在 `request.include_history=True` 时出现，且永远 `admitted=False`；
    - 冲突必须覆盖所有返回命中相关的 ACTIVE `CONTRADICTS`，不得只检查首条命中；
    - 证据缺失必须通过 `EvidenceRef.missing=True` 表达，不能当作完整证据。
    """

    def lookup(self, request: MemoryQueryRequest) -> MemoryQueryResult:
        """执行只读检索并返回统一决策结果。"""
        ...

    def get_node(self, node_id: str) -> MemoryHit:
        """读取单个节点的统一视图；节点不存在时抛 KeyError。"""
        ...

    def revision_history(self, node_id: str) -> NodeHistory:
        """读取节点当前视图、历史修订快照与 lineage；不改写任何记录。"""
        ...

    def find_conflicts(self, node_id: str) -> tuple[ConflictRef, ...]:
        """返回节点相关的 ACTIVE CONTRADICTS 冲突引用（唯一冲突规则）。"""
        ...

    def get_evidence(self, evidence_ids: Sequence[str]) -> tuple[EvidenceRef, ...]:
        """按输入顺序解析证据 id；不存在者返回 missing=True 的 EvidenceRef。"""
        ...
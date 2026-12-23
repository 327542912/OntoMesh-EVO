"""领域类型（M0/M1）：知识节点、关系、证据、事件、校验报告、训练样本。

原则（计划 §6C）：
- 一切知识变更走「提议 → 校验 → 应用」，模型只提议，不得直接写库；
- 校验失败保留 CANDIDATE；置信度是准入信号，不是事实正确性。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class NodeType(str, Enum):
    FACT = "FACT"                 # 事实性知识
    CONCEPT = "CONCEPT"           # 概念/定义
    ENTITY = "ENTITY"             # 实体（人/物/组织/项目）
    HYPOTHESIS = "HYPOTHESIS"     # 假设
    EXPERIMENT = "EXPERIMENT"     # 实验记录/结论
    PREFERENCE = "PREFERENCE"     # 用户偏好
    SKILL = "SKILL"               # 可复用技能/流程
    RULE = "RULE"                 # 规则/约束


class NodeStatus(str, Enum):
    CANDIDATE = "CANDIDATE"                       # 新写入或校验未通过，未获准入
    VALIDATED = "VALIDATED"                       # 通过 V0.1 四类校验
    CONSOLIDATION_READY = "CONSOLIDATION_READY"   # 可进入参数内化队列
    CONSOLIDATED = "CONSOLIDATED"                 # 已内化进权重
    REVISED = "REVISED"                           # 被修订过，等待重新校验
    DEPRECATED = "DEPRECATED"                     # 已废弃（软删除，保留历史）


# 显式状态机：只允许这些迁移，其余一律抛 InvalidTransition
ALLOWED_TRANSITIONS: dict[NodeStatus, set[NodeStatus]] = {
    NodeStatus.CANDIDATE: {NodeStatus.VALIDATED, NodeStatus.DEPRECATED},
    NodeStatus.VALIDATED: {
        NodeStatus.CONSOLIDATION_READY,
        NodeStatus.REVISED,
        NodeStatus.CANDIDATE,        # 降级：复验失败或人工撤回准入
        NodeStatus.DEPRECATED,
    },
    NodeStatus.CONSOLIDATION_READY: {
        NodeStatus.CONSOLIDATED,
        NodeStatus.VALIDATED,
        NodeStatus.CANDIDATE,        # 降级：复验失败
        NodeStatus.DEPRECATED,
    },
    NodeStatus.CONSOLIDATED: {NodeStatus.REVISED, NodeStatus.DEPRECATED},
    NodeStatus.REVISED: {NodeStatus.VALIDATED, NodeStatus.DEPRECATED},
    NodeStatus.DEPRECATED: set(),
}


ADMITTED_STATUSES = frozenset({NodeStatus.VALIDATED.value, NodeStatus.CONSOLIDATION_READY.value,
                               NodeStatus.CONSOLIDATED.value})


class RelationStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"   # 端点失去准入（REVISED/DEPRECATED/CANDIDATE）时自动挂起，恢复准入后可还原
    RETIRED = "RETIRED"


class RelationType(str, Enum):
    IS_A = "IS_A"
    PART_OF = "PART_OF"
    CAUSES = "CAUSES"
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    DERIVED_FROM = "DERIVED_FROM"
    ALIAS_OF = "ALIAS_OF"
    ATTRIBUTE_OF = "ATTRIBUTE_OF"
    TEMPORAL_NEXT = "TEMPORAL_NEXT"
    RELATED_TO = "RELATED_TO"


class EvidenceType(str, Enum):
    EXPERIMENT_LOG = "EXPERIMENT_LOG"
    USER_FEEDBACK = "USER_FEEDBACK"
    USER_STATEMENT = "USER_STATEMENT"
    DOCUMENT = "DOCUMENT"
    PAPER = "PAPER"
    TEACHER_OUTPUT = "TEACHER_OUTPUT"
    URL = "URL"


class IssueSeverity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"


@dataclass
class Evidence:
    id: str
    source_type: str
    source_ref: str                 # 文件路径 / URL / 用户消息 id
    excerpt: str = ""
    license: str = ""
    content_hash: str = ""
    created_at: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class KnowledgeNode:
    id: str
    node_type: str
    title: str
    content: str
    confidence: float
    status: str = NodeStatus.CANDIDATE.value
    version: int = 1
    lineage_id: str = ""            # 修订链的根节点 id
    evidence_ids: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    content_hash: str = ""
    created_at: str = ""
    updated_at: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeRelation:
    id: str
    source_id: str
    target_id: str
    relation_type: str
    confidence: float = 1.0
    status: str = RelationStatus.CANDIDATE.value
    evidence_ids: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeEvent:
    id: str
    event_type: str
    actor: str
    target_type: str
    target_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""


@dataclass
class ValidationIssue:
    code: str
    message: str
    severity: str = IssueSeverity.ERROR.value
    field: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    """一次 validate_structure 的结论。passed = 没有任何 ERROR。"""
    target_type: str
    target_id: str = ""
    issues: list[ValidationIssue] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(i.severity == IssueSeverity.ERROR.value for i in self.issues)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == IssueSeverity.ERROR.value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_type": self.target_type,
            "target_id": self.target_id,
            "passed": self.passed,
            "error_count": self.error_count,
            "issues": [i.to_dict() for i in self.issues],
            "checks_run": list(self.checks_run),
        }


class SampleStatus(str, Enum):
    DRAFT = "DRAFT"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


ALLOWED_SAMPLE_TRANSITIONS: dict[str, set[str]] = {
    SampleStatus.DRAFT.value: {SampleStatus.PENDING_REVIEW.value, SampleStatus.REJECTED.value},
    SampleStatus.PENDING_REVIEW.value: {SampleStatus.APPROVED.value, SampleStatus.REJECTED.value},
    SampleStatus.APPROVED.value: {SampleStatus.REJECTED.value},   # 批准后可撤回
    SampleStatus.REJECTED.value: set(),
}


@dataclass
class TrainingSample:
    """训练样本：source_ids 必填 + 完整数据血缘（GPT 审阅第 2.3 条）。"""
    id: str
    sample_type: str                # fact_qa / concept_classify / relation_id / multi_step / correction / hypothesis_judge / experiment_analysis
    messages: list[dict[str, str]]  # 提示对话（不含答案）；训练时把 expected_answer 作为 assistant 轮拼接
    source_ids: list[str]           # 必填：KnowledgeNode.id / Evidence.id / KnowledgeRelation.id
    expected_answer: str = ""       # 明确预期答案或可执行验证规则（自动评估用）
    status: str = "DRAFT"           # DRAFT / PENDING_REVIEW / APPROVED / REJECTED
    license: str = ""
    created_by: str = ""
    created_at: str = ""
    # ---- 数据血缘 ----
    source_type: str = ""           # KNOWLEDGE_NODE / EXPERIMENT_RECORD / USER_INPUT / DOCUMENT / TEACHER_OUTPUT ...
    source_version: str = ""        # 生产时的 schema/知识库版本
    source_hash: str = ""           # 源内容指纹（sha256）
    transformation_version: str = ""  # 生成样本的程序版本
    verification_status: str = "UNVERIFIED"  # UNVERIFIED / FILTER_PASSED / HUMAN_APPROVED / REJECTED

    def __post_init__(self) -> None:
        if not self.source_ids:
            raise ValueError("TrainingSample.source_ids 必填：训练样本必须可溯源")
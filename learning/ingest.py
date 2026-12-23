"""实验知识自动沉淀（M1 收尾）：把一次实验的假设/配置/指标/结论转成知识对象入库。

设计：实验记录是结构化 JSON（见 scripts/import_experiment.py），
每一条都先落 evidence（可溯源到日志文件），再生成 HYPOTHESIS/EXPERIMENT 节点与关系。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from cognitive.service import OntoMeshMemory
from cognitive.structure_manager import content_fingerprint
from core.types import NodeStatus, RelationStatus

ACTIVE_STATUSES = {NodeStatus.VALIDATED.value, NodeStatus.CONSOLIDATION_READY.value,
                   NodeStatus.CONSOLIDATED.value}


@dataclass
class ExperimentRecord:
    experiment_id: str
    hypothesis_title: str
    hypothesis_content: str
    conclusion_title: str
    conclusion_content: str
    hypothesis_confidence: float = 0.7
    conclusion_confidence: float = 0.85
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence_ref: list[dict[str, str]] = field(default_factory=list)  # [{source_type, source_ref, excerpt, license}]
    relation: str = "SUPPORTS"        # SUPPORTS / CONTRADICTS / RELATED_TO
    outcome: str = ""                 # SUPPORTED / REFUTED / INCONCLUSIVE / FAILED_RUN（失败实验保留并标注）
    tags: list[str] = field(default_factory=list)


def _render_conclusion(rec: ExperimentRecord) -> str:
    parts = [rec.conclusion_content.strip()]
    if rec.config:
        parts.append("配置：" + json.dumps(rec.config, ensure_ascii=False, sort_keys=True))
    if rec.metrics:
        parts.append("指标：" + json.dumps(rec.metrics, ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def ingest_experiment(mem: OntoMeshMemory, rec: ExperimentRecord, actor: str = "user") -> dict[str, Any]:
    """返回 {evidence_ids, hypothesis_id, experiment_id, relation_id, statuses}。"""
    if not rec.evidence_ref:
        raise ValueError("实验记录必须带至少一条证据来源（日志文件/文档）")
    ev_ids: list[str] = []
    for ref in rec.evidence_ref:
        if not ref.get("source_ref"):
            raise ValueError("证据缺少 source_ref")
        existing_ev = mem.repo.find_evidence(ref.get("source_type", "EXPERIMENT_LOG"),
                                             ref.get("source_ref", ""), ref.get("excerpt", ""))
        if existing_ev is not None:
            ev_ids.append(existing_ev.id)
            continue
        ev = mem.nodes.add_evidence(
            source_type=ref.get("source_type", "EXPERIMENT_LOG"),
            source_ref=ref.get("source_ref", ""),
            excerpt=ref.get("excerpt", ""),
            license=ref.get("license", "internal"),
            meta={"experiment_id": rec.experiment_id},
        )
        ev_ids.append(ev.id)

    tags = ["experiment", rec.experiment_id, *([rec.outcome] if rec.outcome else []), *rec.tags]

    def find_or_create(node_type: str, title: str, content: str, confidence: float, meta: dict) -> tuple[str, str]:
        """同类型同标题同正文的节点已存在则复用（批量灌库时多条实验共享同一假设/结论不重复建）。"""
        fp = content_fingerprint(title, content)
        for n in mem.repo.find_nodes(node_type=node_type, title=title, content_hash=fp):
            if n.status != NodeStatus.DEPRECATED.value:
                return n.id, n.status
        # 修订后重跑：同类型+标题已有活跃节点则复用，避免把修订前文本建成重复节点
        for n in mem.repo.find_nodes(node_type=node_type, title=title):
            if n.status != NodeStatus.DEPRECATED.value:
                return n.id, n.status
        n = mem.nodes.create_node(node_type=node_type, title=title, content=content, confidence=confidence,
                                  evidence_ids=ev_ids, tags=tags, actor=actor, meta=meta)
        return n.id, n.status

    hyp_id, hyp_status = find_or_create("HYPOTHESIS", rec.hypothesis_title, rec.hypothesis_content,
                                        rec.hypothesis_confidence, {"role": "hypothesis"})
    exp_id, exp_status = find_or_create("EXPERIMENT", rec.conclusion_title, _render_conclusion(rec),
                                        rec.conclusion_confidence,
                                        {"experiment_id": rec.experiment_id, "role": "conclusion",
                                         "outcome": rec.outcome, "config": rec.config, "metrics": rec.metrics})
    # 同一三元组已存在（或此前以 CANDIDATE/SUSPENDED 存在）则复用，不重复建
    existing = [r for r in mem.repo.list_relations(source_id=exp_id, target_id=hyp_id, relation_type=rec.relation)
                if r.status != RelationStatus.RETIRED.value]
    if existing:
        rel = existing[0]
    else:
        rel = mem.relations.add_relation(exp_id, hyp_id, rec.relation, ev_ids,
                                         confidence=rec.conclusion_confidence, actor=actor)
    return {
        "evidence_ids": ev_ids,
        "hypothesis_id": hyp_id, "experiment_id": exp_id, "relation_id": rel.id,
        "statuses": {"hypothesis": hyp_status, "experiment": exp_status, "relation": rel.status},
        "relations_active": rel.status == RelationStatus.ACTIVE.value,
        "nodes_active": hyp_status in ACTIVE_STATUSES and exp_status in ACTIVE_STATUSES,
    }


def load_record(path: str) -> ExperimentRecord:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return ExperimentRecord(**d)
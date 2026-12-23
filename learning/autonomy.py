"""M4 自主学习与认知管理（CPU 可推进）：知识缺口发现 → 学习任务队列 → 只读审阅包 → 人工裁决。

硬边界（与计划 §6C / §6B 一致）：
- 缺口检测是确定性的规则扫描，不调用任何模型、不联网、不编造知识；
- 执行器只生成「审阅包」（节点/证据/关系/校验记录/数据集覆盖情况），标记 mutations_applied=False；
- 知识库、数据集、训练样本在任务流转过程中一律不被自动修改；任务结果只能由人 resolve 为 DONE/REJECTED；
- 没有 GPU 也完全可以运行：本模块只读写 SQLite。
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Any

from core.types import ADMITTED_STATUSES, RelationStatus
from learning.dataset_builder import TASK_RULES
from learning.task_store import TaskStore, TERMINAL
from memory.repository import utc_now

_HAS_EVIDENCE_REL = {"SUPPORTS", "CONTRADICTS"}


class GapDetector:
    """从当前知识库/数据集状态里确定性地找出待学习/待补齐的缺口。每条缺口都带可回溯目标 id。"""

    def __init__(self, memory):
        self.mem = memory
        self.repo = memory.repo

    def detect(self) -> list[dict[str, Any]]:
        gaps: list[dict[str, Any]] = []
        nodes = self.repo.find_nodes()
        for n in nodes:
            if n.status == "DEPRECATED":
                continue
            missing = [eid for eid in n.evidence_ids if self.repo.get_evidence(eid) is None]
            if not n.evidence_ids or missing:
                gaps.append({
                    "gap_type": "MISSING_EVIDENCE", "task_type": "ATTACH_EVIDENCE",
                    "target_type": "NODE", "target_ids": [n.id],
                    "title": f"补齐证据：{n.title[:40]}",
                    "description": (f"节点 {n.id}（{n.node_type}/{n.status}）没有证据引用"
                                    + (f"，且 {len(missing)} 个 evidence_id 在库中不存在" if missing else "")
                                    + "。请补充真实来源（实验日志/文档/数据），不得编造。"),
                    "priority": 100,
                    "payload": {"node_id": n.id, "missing_evidence_ids": missing, "node_type": n.node_type},
                })
            if n.status == "CANDIDATE":
                gaps.append({
                    "gap_type": "PENDING_VALIDATION", "task_type": "VALIDATE_NODE",
                    "target_type": "NODE", "target_ids": [n.id],
                    "title": f"待验证节点：{n.title[:40]}",
                    "description": f"节点 {n.id} 仍为 CANDIDATE（未准入），不会进入检索上下文与数据集。请核对证据后人工验证或驳回。",
                    "priority": 90,
                    "payload": {"node_id": n.id, "node_type": n.node_type, "confidence": n.confidence},
                })
            if n.node_type == "HYPOTHESIS" and n.status in ADMITTED_STATUSES:
                rels = (self.repo.list_relations(target_id=n.id, status=RelationStatus.ACTIVE.value)
                        + self.repo.list_relations(source_id=n.id, status=RelationStatus.ACTIVE.value))
                if not any(r.relation_type in _HAS_EVIDENCE_REL for r in rels):
                    gaps.append({
                        "gap_type": "HYPOTHESIS_WITHOUT_EVIDENCE_LINK", "task_type": "SEEK_EVIDENCE",
                        "target_type": "NODE", "target_ids": [n.id],
                        "title": f"寻找检验证据：{n.title[:40]}",
                        "description": f"假设 {n.id} 已入库，但没有任何 ACTIVE 的 SUPPORTS/CONTRADICTS 实验关系。需要真实实验来支持或反驳。",
                        "priority": 75,
                        "payload": {"node_id": n.id},
                    })
        for r in self.repo.list_relations(status=RelationStatus.CANDIDATE.value):
            gaps.append({
                "gap_type": "UNVERIFIED_RELATION", "task_type": "REVIEW_RELATION",
                "target_type": "RELATION", "target_ids": [r.id],
                "title": f"待审核关系：{r.relation_type} {r.source_id}→{r.target_id}",
                "description": f"关系 {r.id} 仍为 CANDIDATE（端点可能不存在/未准入或校验未过），请人工审核补证据或撤回。",
                "priority": 85,
                "payload": {"relation_id": r.id},
            })

        datasets = self.repo.list_datasets()
        if datasets:
            latest = datasets[-1]
            by_type = latest.get("stats", {}).get("by_type", {}) or {}
            for stype in TASK_RULES:
                if int(by_type.get(stype, 0)) > 0:
                    continue
                gaps.append({
                    "gap_type": "DATASET_TYPE_MISSING", "task_type": "ENRICH_CORPUS",
                    "target_type": "DATASET_TASK_TYPE", "target_ids": [f"sample_type:{stype}"],
                    "title": f"补充样本类型：{stype}",
                    "description": (f"最新数据集 {latest['name']}@{latest['version']} 中 {stype} 样本数为 0。"
                                    f"需要真实实验/概念/关系链数据，不得伪造样本凑数。"),
                    "priority": 40,
                    "payload": {"sample_type": stype, "dataset_id": latest["id"], "discriminator": stype},
                })
        return gaps


def _gap_recheck(memory, task: dict[str, Any]) -> dict[str, Any]:
    """重新扫描当前缺口：只读核对，不自动关闭任务。"""
    from learning.task_store import task_fingerprint
    cur = GapDetector(memory).detect()
    fp = task.get("fingerprint") or task_fingerprint(
        task["gap_type"], task["target_type"], task["target_ids"],
        str((task.get("payload") or {}).get("discriminator", "")))
    present = any(task_fingerprint(g["gap_type"], g["target_type"], g["target_ids"],
                                   str((g.get("payload") or {}).get("discriminator", ""))) == fp for g in cur)
    return {"present": present, "checked_at": utc_now(),
            "note": ("缺口仍存在，请按清单人工处理。" if present else
                     "缺口已不再被检测器报告（可能已由外部语料/数据集变更补齐）；建议人工核对后 resolve DONE，系统不自动关闭。")}


def build_review_packet(memory, task: dict[str, Any]) -> dict[str, Any]:
    """只读审阅包：把一个任务需要的上下文收齐给人看；不修改任何状态。"""
    repo = memory.repo
    base = {"task_id": task["id"], "packet_generated_at": utc_now(), "mutations_applied": False,
            "gap_recheck": _gap_recheck(memory, task),
            "safety": "只读审阅包：未修改知识库、数据集或训练样本；所有变更需人工另行执行。"}
    if task["target_type"] == "NODE":
        nid = task["target_ids"][0]
        node = repo.get_node(nid)
        if node is None:
            return {**base, "error": f"节点不存在: {nid}"}
        evidence = [asdict(e) for eid in node.evidence_ids if (e := repo.get_evidence(eid)) is not None]
        missing = [eid for eid in node.evidence_ids if repo.get_evidence(eid) is None]
        rels = repo.list_relations(source_id=nid) + repo.list_relations(target_id=nid)
        return {**base, "target_type": "NODE", "node": node.to_dict(),
                "evidence": evidence, "missing_evidence_ids": missing,
                "relations": [{"id": r.id, "source_id": r.source_id, "target_id": r.target_id,
                               "relation_type": r.relation_type, "status": r.status, "evidence_ids": r.evidence_ids}
                              for r in rels],
                "validations": repo.list_validations(nid),
                "revisions": repo.list_revisions(nid),
                "checklist": _checklist_for(task["task_type"])}
    if task["target_type"] == "RELATION":
        rid = task["target_ids"][0]
        rel = repo.get_relation(rid)
        if rel is None:
            return {**base, "error": f"关系不存在: {rid}"}
        return {**base, "target_type": "RELATION", "relation": rel.to_dict(),
                "endpoints": {"source": (repo.get_node(rel.source_id).to_dict() if repo.get_node(rel.source_id) else None),
                              "target": (repo.get_node(rel.target_id).to_dict() if repo.get_node(rel.target_id) else None)},
                "evidence": [asdict(e) for eid in rel.evidence_ids if (e := repo.get_evidence(eid)) is not None],
                "checklist": _checklist_for(task["task_type"])}
    if task["target_type"] == "DATASET_TASK_TYPE":
        stype = task["payload"].get("sample_type", "")
        rules = TASK_RULES.get(stype, {})
        datasets = repo.list_datasets()
        latest = datasets[-1] if datasets else None
        approved = repo.list_training_samples(status="APPROVED", sample_type=stype) if stype else []
        admitted = [n for n in repo.find_nodes() if n.status in ADMITTED_STATUSES]
        node_type_counts: dict[str, int] = {}
        for n in admitted:
            node_type_counts[n.node_type] = node_type_counts.get(n.node_type, 0) + 1
        return {**base, "target_type": "DATASET_TASK_TYPE", "sample_type": stype,
                "task_rule": {"node_types": sorted(rules.get("node_types", [])), "source_type": rules.get("source_type")},
                "latest_dataset": ({"name": latest["name"], "version": latest["version"], "stats": latest["stats"]}
                                   if latest else None),
                "approved_samples_of_type": len(approved),
                "admitted_node_type_counts": node_type_counts,
                "guidance": "缺该类型样本：检查是否缺少对应真实来源数据（如 CONCEPT 节点、两跳以上 ACTIVE 关系链），由人工补充后再重建数据集。",
                "checklist": _checklist_for(task["task_type"])}
    return {**base, "error": f"未知 target_type: {task['target_type']}"}


def _checklist_for(task_type: str) -> list[str]:
    return {
        "ATTACH_EVIDENCE": ["核对节点主张是否真实", "补充真实来源证据 id（禁止编造）", "重新 validate_structure"],
        "VALIDATE_NODE": ["核对证据是否支持主张", "确认置信度/字段/重复校验", "人工决定是否晋级 VALIDATED 或废弃"],
        "REVIEW_RELATION": ["确认两端节点存在且已准入", "补充关系证据", "人工审核通过或撤回关系"],
        "SEEK_EVIDENCE": ["设计真实实验或查阅已有实验记录", "记录 SUPPORTS/CONTRADICTS 关系与证据", "禁止把假设当事实写入"],
        "ENRICH_CORPUS": ["确认真实数据来源可用", "新增知识节点/关系（走提议→校验→应用）", "重新运行 DatasetBuilder 与审核，不自动批准"],
    }.get(task_type, [])


class AutonomyScheduler:
    """学习任务调度：scan（发现）→ claim/execute（只读审阅）→ resolve（人工裁决）。"""

    def __init__(self, memory):
        self.mem = memory
        self.store = TaskStore(memory.db)
        self.detector = GapDetector(memory)

    def scan(self) -> dict[str, Any]:
        gaps = self.detector.detect()
        from learning.task_store import task_fingerprint
        gap_fps = {task_fingerprint(g["gap_type"], g["target_type"], g["target_ids"],
                                    str((g.get("payload") or {}).get("discriminator", ""))) for g in gaps}
        created, reopened, existing, stale = [], [], [], []
        for gap in gaps:
            task, action = self.store.enqueue(**gap, actor="gap_detector")
            {"created": created, "reopened": reopened, "existing": existing}[action].append(task["id"])
        # 缺口已消失的活跃任务：只报告 stale，不自动关闭（需人工审阅后 resolve/cancel）
        for t in self.store.list_tasks():
            if t["status"] not in TERMINAL and t["fingerprint"] not in gap_fps:
                stale.append({"task_id": t["id"], "status": t["status"], "gap_type": t["gap_type"],
                              "target_ids": t["target_ids"], "title": t["title"]})
        return {"detected": len(gaps), "created": created, "reopened": reopened, "existing": existing,
                "stale": stale, "stale_count": len(stale), "summary": self.store.summary()}

    def claim_next(self, actor: str = "scheduler") -> dict[str, Any] | None:
        nxt = self.store.next_queued()
        if nxt is None:
            return None
        return self.store.claim(nxt["id"], actor=actor)

    def execute_next(self, actor: str = "executor") -> dict[str, Any] | None:
        """领取最高优先级任务并生成审阅包，转入 WAITING_HUMAN。不修改知识库/数据集。"""
        task = self.claim_next(actor=actor)
        if task is None:
            return None
        packet = build_review_packet(self.mem, task)
        summary = f"review_packet:{task['task_type']}:{','.join(task['target_ids'])}"
        updated = self.store.submit_result(task["id"], {**packet, "summary": summary}, actor=actor)
        return updated

    def resolve(self, task_id: str, decision: str, note: str = "", actor: str = "user") -> dict[str, Any]:
        return self.store.resolve(task_id, decision, note=note, actor=actor)

    def cancel(self, task_id: str, note: str = "", actor: str = "user") -> dict[str, Any]:
        return self.store.cancel(task_id, note=note, actor=actor)

    def retry(self, task_id: str, note: str = "", actor: str = "user") -> dict[str, Any]:
        return self.store.retry(task_id, note=note, actor=actor)

    def list_tasks(self, status: str | None = None) -> list[dict[str, Any]]:
        return self.store.list_tasks(status)

    def summary(self) -> dict[str, Any]:
        return self.store.summary()

    def events(self, task_id: str) -> list[dict[str, Any]]:
        return self.store.events(task_id)


def knowledge_digest(memory) -> str:
    """当前已准入知识的稳定摘要（测试用来证明任务流转未改动知识库）。"""
    fp = sorted(f"{n.id}:{n.version}:{n.status}:{n.content_hash}" for n in memory.repo.find_nodes())
    return hashlib.sha256("|".join(fp).encode()).hexdigest()[:16]
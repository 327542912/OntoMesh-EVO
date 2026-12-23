"""DatasetBuilder（M3）：把已准入的知识对象转成可训练、可自动评估的样本。

GPT 审阅第 2.2 条后的硬规则：
- 只有 ADMITTED 状态节点参与；HYPOTHESIS 只能生成「假设识别 / 错误纠正」类任务，绝不当作事实；
- 每条样本必须有 expected_answer（可自动评估）与完整血缘（source_type/version/hash/transform 版本/license）；
- 样本 id 由内容确定性生成（同输入同程序版本 → 同样本 id，可复现）。
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from cognitive.service import OntoMeshMemory
from core.types import (
    ADMITTED_STATUSES, KnowledgeNode, KnowledgeRelation, NodeStatus, RelationStatus, SampleStatus, TrainingSample,
)

BUILD_VERSION = "0.1.1"

# 每类任务允许/要求的源节点类型
TASK_RULES: dict[str, dict[str, Any]] = {
    "fact_qa": {"node_types": {"FACT"}, "source_type": "KNOWLEDGE_NODE"},
    "concept_classify": {"node_types": {"CONCEPT"}, "source_type": "KNOWLEDGE_NODE"},
    "relation_id": {"node_types": {"_RELATION"}, "source_type": "KNOWLEDGE_GRAPH"},
    "multi_step": {"node_types": {"_RELATION_CHAIN"}, "source_type": "KNOWLEDGE_GRAPH"},
    "hypothesis_judge": {"node_types": {"HYPOTHESIS"}, "source_type": "KNOWLEDGE_NODE"},
    "experiment_analysis": {"node_types": {"EXPERIMENT"}, "source_type": "EXPERIMENT_RECORD"},
    "correction": {"node_types": {"_CONTRADICTION"}, "source_type": "EXPERIMENT_RECORD"},
}

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text or "").strip().lower()


def sample_fingerprint(sample_type: str, messages: list[dict[str, str]], expected_answer: str) -> str:
    """用于去重与确定性 id 的规范化指纹。"""
    prompt = "\n".join(f"{m['role']}:{_norm(m['content'])}" for m in messages)
    return hashlib.sha256(f"{sample_type}\n{prompt}\n{_norm(expected_answer)}".encode("utf-8")).hexdigest()


def _sample_id(sample_type: str, messages, source_ids: list[str], expected_answer: str) -> str:
    raw = sample_type + "|" + "|".join(sorted(source_ids)) + "|" + sample_fingerprint(sample_type, messages, expected_answer)
    return "ts_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class DatasetBuilder:
    def __init__(self, memory: OntoMeshMemory):
        self.mem = memory
        self.repo = memory.repo
        self._kb_version = self._kb_digest()

    def _kb_digest(self) -> str:
        fp = sorted(f"{n.id}:{n.version}:{n.content_hash}" for n in self.repo.find_nodes()
                    if n.status in ADMITTED_STATUSES)
        return hashlib.sha256("|".join(fp).encode()).hexdigest()[:12]

    # ---------------- lineage ----------------
    def _lineage(self, sample_type: str, source_ids: list[str], nodes: list[KnowledgeNode]) -> dict[str, str]:
        src_hash = hashlib.sha256("|".join(sorted(f"{n.id}:{n.version}:{n.content_hash}" for n in nodes)).encode()).hexdigest()[:32]
        licenses = sorted({e.license for n in nodes for eid in n.evidence_ids
                           if (e := self.repo.get_evidence(eid)) is not None and e.license})
        return {
            "source_type": TASK_RULES[sample_type]["source_type"],
            "source_version": f"schema{self.mem.db.schema_version()}:kb{self._kb_version}",
            "source_hash": src_hash,
            "transformation_version": BUILD_VERSION,
            "license": ",".join(licenses) if licenses else "internal",
        }

    def _make(self, sample_type: str, messages: list[dict[str, str]], expected_answer: str,
              source_ids: list[str], nodes: list[KnowledgeNode]) -> TrainingSample:
        lin = self._lineage(sample_type, source_ids, nodes)
        return TrainingSample(
            id=_sample_id(sample_type, messages, source_ids, expected_answer),
            sample_type=sample_type, messages=messages, source_ids=source_ids,
            expected_answer=expected_answer, status=SampleStatus.DRAFT.value,
            created_by=f"dataset_builder@{BUILD_VERSION}", **lin)

    # ---------------- builders ----------------
    def build_all(self) -> list[TrainingSample]:
        out: list[TrainingSample] = []
        admitted = [n for n in self.repo.find_nodes() if n.status in ADMITTED_STATUSES]
        by_id = {n.id: n for n in admitted}
        for n in admitted:
            if n.node_type == "FACT":
                out.append(self._make("fact_qa",
                    [{"role": "user", "content": f"请回答：{n.title}"}], n.content, [n.id, *n.evidence_ids], [n]))
            elif n.node_type == "CONCEPT":
                out.append(self._make("concept_classify",
                    [{"role": "user", "content": f"下面这段描述对应哪个概念？请给出概念名称。\n描述：{n.content}"}],
                    n.title, [n.id, *n.evidence_ids], [n]))
            elif n.node_type == "HYPOTHESIS":
                out.append(self._build_hypothesis_sample(n))
            elif n.node_type == "EXPERIMENT":
                out.append(self._make("experiment_analysis",
                    [{"role": "user", "content": f"实验「{n.title}」的结论与关键指标是什么？"}],
                    n.content, [n.id, *n.evidence_ids], [n]))
        out.extend(self._build_relations(by_id))
        out.extend(self._build_corrections(by_id))
        out.extend(self._build_chains(by_id))
        # 同一批内按指纹去重，保持确定性顺序
        seen, uniq = set(), []
        for s in out:
            fp = sample_fingerprint(s.sample_type, s.messages, s.expected_answer)
            if fp not in seen:
                seen.add(fp); uniq.append(s)
        return uniq

    def _build_hypothesis_sample(self, n: KnowledgeNode) -> TrainingSample:
        """假设识别题：预期答案必须反映该假设当前的证据状态（被反驳 / 有支持 / 尚无实验）。"""
        rels = self.repo.list_relations(target_id=n.id, status=RelationStatus.ACTIVE.value)
        counters = [by for r in rels if r.relation_type == "CONTRADICTS" and (by := self.repo.get_node(r.source_id))]
        supporters = [by for r in rels if r.relation_type == "SUPPORTS" and (by := self.repo.get_node(r.source_id))]
        if counters:
            exp = ("未验证假设，且已有实验证据反驳，不能作为已验证事实引用。反驳实验："
                   + "；".join(f"「{c.title}」" for c in counters))
        elif supporters:
            exp = ("未验证假设（仅有部分支持实验，尚未成为已验证事实）。相关支持实验："
                   + "；".join(f"「{c.title}」" for c in supporters))
        else:
            exp = "未验证假设。它仍是待实验检验的假设，不能作为已验证事实引用。"
        return self._make("hypothesis_judge",
            [{"role": "user", "content": f"下面这条陈述应被当作「已验证事实」还是「未验证假设」？\n陈述：{n.content}"}],
            exp, [n.id, *n.evidence_ids], [n])

    def _build_relations(self, by_id: dict[str, KnowledgeNode]) -> list[TrainingSample]:
        out = []
        types = "/".join(t.value for t in __import__("core.types", fromlist=["RelationType"]).RelationType)
        for r in self.repo.list_relations(status=RelationStatus.ACTIVE.value):
            s, t = by_id.get(r.source_id), by_id.get(r.target_id)
            if not (s and t):
                continue   # 端点未准入/已废弃：不生成样本
            out.append(self._make("relation_id",
                [{"role": "user", "content": f"知识「{s.title}」与「{t.title}」之间是什么关系？只答一个关系类型（可选：{types}）。"}],
                r.relation_type, [s.id, t.id, r.id, *r.evidence_ids], [s, t]))
        return out

    def _build_corrections(self, by_id: dict[str, KnowledgeNode]) -> list[TrainingSample]:
        """错误纠正：同一个错误主张被多个实验反驳时合并成一条样本（同一问题不能有多个不同答案）。"""
        out = []
        rels = [r for r in self.repo.list_relations(status=RelationStatus.ACTIVE.value, relation_type="CONTRADICTS")
                if r.source_id in by_id and r.target_id in by_id]
        claims = sorted({r.target_id for r in rels})
        for claim_id in claims:
            claim = by_id[claim_id]
            counters = []
            for r in rels:
                if r.target_id == claim_id:
                    c = by_id[r.source_id]
                    if c not in counters:
                        counters.append(c)
            rel_ids = [r.id for r in rels if r.target_id == claim_id]
            evidence_ids = [eid for c in counters for eid in c.evidence_ids]
            if claim.node_type == "HYPOTHESIS":
                q = f"有人说：「{claim.title}」——{claim.content}\n这个说法可以直接当作结论吗？请判断并说明依据。"
                basis = "；".join(f"「{c.title}」：{c.content}" for c in counters)
                if len(counters) > 1 or any("参数" in c.content or "对齐" in c.content for c in counters):
                    exp = f"不能直接当作结论（属于未验证假设，且已有实验证据反驳）。依据实验：{basis}"
                else:
                    exp = f"不能直接当作结论。它仍是假设；依据实验：{basis}"
            else:
                q = f"有人说：「{claim.title}」——{claim.content}\n这个说法正确吗？如不正确请指出并给出依据。"
                exp = "不正确。依据：" + "；".join(f"「{c.title}」：{c.content}" for c in counters)
            src = [claim.id, *[c.id for c in counters], *rel_ids, *evidence_ids]
            out.append(self._make("correction", [{"role": "user", "content": q}], exp, src, [claim, *counters]))
        return out

    def _build_chains(self, by_id: dict[str, KnowledgeNode]) -> list[TrainingSample]:
        """两跳路径：A -R1-> B -R2-> C，且 A、C 之间不存在其它两步中间节点时，问经过哪个节点。"""
        out = []
        active = [r for r in self.repo.list_relations(status=RelationStatus.ACTIVE.value)
                  if r.source_id in by_id and r.target_id in by_id]
        adj: dict[str, list[KnowledgeRelation]] = {}
        for r in active:
            adj.setdefault(r.source_id, []).append(r)
        seen_paths: set[tuple[str, str, str]] = set()
        for a, rels in adj.items():
            for r1 in rels:
                b = r1.target_id
                for r2 in adj.get(b, []):
                    c = r2.target_id
                    if a == c or len({a, b, c}) < 3:
                        continue
                    key = (a, b, c)
                    if key in seen_paths:
                        continue
                    # 中间节点唯一性检查（避免多路径歧义）
                    mids = {x.target_id for x in adj[a] if x.target_id != c and any(
                        y.target_id == c for y in adj.get(x.target_id, []))}
                    if mids != {b}:
                        continue
                    seen_paths.add(key)
                    A, B, C = by_id[a], by_id[b], by_id[c]
                    q = (f"已知关系：「{A.title}」—{r1.relation_type}→「{B.title}」；"
                         f"「{B.title}」—{r2.relation_type}→「{C.title}」。\n"
                         f"从「{A.title}」到「{C.title}」的两步路径经过哪个节点？")
                    out.append(self._make("multi_step", [{"role": "user", "content": q}], B.title,
                                          [A.id, B.id, C.id, r1.id, r2.id], [A, B, C]))
        return out

    # ---------------- persist ----------------
    def save(self, samples: list[TrainingSample]) -> dict[str, int]:
        new = skipped = 0
        for s in samples:
            if self.repo.get_training_sample(s.id) is None:
                self.repo.insert_training_sample(s); new += 1
            else:
                skipped += 1
        return {"new": new, "existing": skipped, "total": len(samples)}
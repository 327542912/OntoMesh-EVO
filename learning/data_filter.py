"""DataFilter（M3）：来源/类型/重复/血缘校验 + 准入状态机（DRAFT → PENDING_REVIEW → APPROVED/REJECTED）。

铁律：
- 过滤通过只代表可进人工审核队列（PENDING_REVIEW），绝不自动 APPROVED；
- APPROVED 只能由人（reviewer 不是 auto/teacher/model）显式批准；
- Teacher/模型产出的样本（created_by 以 teacher:/model: 开头）永远不能自动批准；
- 每条样本查重按规范化指纹（大小写/空白无关）。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from cognitive.service import OntoMeshMemory
from core.types import (
    ADMITTED_STATUSES, ALLOWED_SAMPLE_TRANSITIONS, RelationStatus, SampleStatus, TrainingSample,
)
from learning.dataset_builder import TASK_RULES, sample_fingerprint

_WS = re.compile(r"\s+")
_NON_HUMAN_REVIEWERS = {"auto", "system", "teacher", "model", ""}


def _norm(text: str) -> str:
    return _WS.sub(" ", text or "").strip().lower()


def dedupe_hash(sample: TrainingSample) -> str:
    return sample_fingerprint(sample.sample_type, sample.messages, sample.expected_answer)


@dataclass
class FilterResult:
    sample_id: str
    passed: bool
    issues: list[str] = field(default_factory=list)


class DataFilter:
    def __init__(self, memory: OntoMeshMemory):
        self.mem = memory
        self.repo = memory.repo

    # ---------------- 单条校验 ----------------
    def check(self, sample: TrainingSample, seen_hashes: set[str] | None = None) -> list[str]:
        issues: list[str] = []
        # 1. 预期答案
        if not (sample.expected_answer or "").strip():
            issues.append("missing_expected_answer")
        # 2. 血缘字段齐全
        for f in ("source_type", "source_version", "source_hash", "transformation_version"):
            if not getattr(sample, f):
                issues.append(f"missing_lineage:{f}")
        if not (sample.license or "").strip():
            issues.append("missing_license")
        # 3. 来源存在性 + 准入状态
        rule = TASK_RULES.get(sample.sample_type)
        if rule is None:
            issues.append("unknown_sample_type")
            return issues
        nodes, rels, missing, teacher_items = [], [], [], []
        from learning.teacher_review import TeacherReviewStore
        trs = TeacherReviewStore(self.mem.db)
        for sid in sample.source_ids:
            node = self.repo.get_node(sid)
            rel = self.repo.get_relation(sid)
            if node is not None:
                nodes.append(node)
            elif rel is not None:
                rels.append(rel)
            elif self.repo.get_evidence(sid) is not None:
                continue
            elif sid.startswith("tr_") and trs.get(sid) is not None:
                ok, reasons = trs.is_importable(sid)
                if not ok:
                    issues.append("teacher_review_not_importable:" + sid + ":" + ",".join(reasons))
                teacher_items.append(sid)
            else:
                missing.append(sid)
        if missing:
            issues.append("unknown_source:" + ",".join(missing))
        if not nodes and not teacher_items:
            issues.append("no_knowledge_node_source")
        for n in nodes:
            if n.status not in ADMITTED_STATUSES:
                issues.append(f"source_not_admitted:{n.id}:{n.status}")
        # 4. 类型一致性：假设不得当事实、实验不得当事实
        allowed = rule["node_types"]
        if allowed != {"_RELATION"} and allowed != {"_RELATION_CHAIN"} and allowed != {"_CONTRADICTION"}:
            for n in nodes:
                if n.node_type not in allowed:
                    issues.append(f"type_source_mismatch:{n.id}:{n.node_type}")
        if allowed in ({"_RELATION"}, {"_RELATION_CHAIN"}, {"_CONTRADICTION"}):
            active = [r for r in rels if r.status == RelationStatus.ACTIVE.value]
            if allowed == {"_RELATION"} and not active:
                issues.append("missing_active_relation_source")
            if allowed == {"_RELATION_CHAIN"} and len(active) < 2:
                issues.append("missing_active_relation_chain")
            if allowed == {"_CONTRADICTION"} and not any(
                    r.relation_type == "CONTRADICTS" and r.status == RelationStatus.ACTIVE.value for r in rels):
                issues.append("missing_contradiction_relation")
        # 5. 血缘新鲜度：源节点被修订后（version/content_hash 变化）旧样本失效，必须重建
        #    仅对「只引用节点（+证据）」的样本直接比对 source_hash；含关系来源的样本跳过此快速检查
        has_relation_source = any(self.repo.get_relation(x) is not None for x in sample.source_ids)
        if nodes and not has_relation_source and sample.source_hash:
            expect = hashlib.sha256("|".join(f"{n.id}:{n.version}:{n.content_hash}" for n in nodes).encode()).hexdigest()[:32]
            if expect != sample.source_hash:
                issues.append("stale_source_hash")
        # 6. 重复检测
        h = dedupe_hash(sample)
        if seen_hashes is not None and h in seen_hashes:
            issues.append("duplicate_sample")
        return issues

    # ---------------- 批量过滤并落库 ----------------
    def run(self, samples: list[TrainingSample], persist: bool = True) -> dict[str, object]:
        seen: set[str] = set()
        pending = rejected = 0
        results: list[FilterResult] = []
        for s in samples:
            issues = self.check(s, seen)
            seen.add(dedupe_hash(s))
            if issues:
                rejected += 1
                s.status, s.verification_status = SampleStatus.REJECTED.value, "REJECTED"
            else:
                pending += 1
                s.status, s.verification_status = SampleStatus.PENDING_REVIEW.value, "FILTER_PASSED"
            results.append(FilterResult(s.id, not issues, issues))
            if persist:
                if self.repo.get_training_sample(s.id) is None:
                    self.repo.insert_training_sample(s)
                else:
                    self.repo.update_sample_review(s.id, s.status, s.verification_status)
        return {"total": len(samples), "pending_review": pending, "rejected": rejected, "results": results}

    # ---------------- 人工审核 ----------------
    def review(self, sample_id: str, approve: bool, reviewer: str = "user") -> TrainingSample:
        s = self.repo.get_training_sample(sample_id)
        if s is None:
            raise KeyError(f"样本不存在: {sample_id}")
        if reviewer.strip().lower() in _NON_HUMAN_REVIEWERS:
            raise PermissionError("样本准入必须由人工审核：reviewer 不能是 auto/system/teacher/model")
        prov = (s.created_by or "").lower()
        model_origin = prov.startswith("teacher") or prov.startswith("model")
        if approve and model_origin:
            # Teacher/模型样本：禁止自我证明。必须已有独立证据/程序验证通过记录，再由人批准。
            verifs = [v for v in self.repo.list_verifications(sample_id)
                      if v["passed"] and v["verification_type"] in ("EVIDENCE_CHECK", "PROGRAM_TEST")
                      and v.get("claim", "").strip() and v.get("basis", "").strip()]
            if not verifs:
                raise PermissionError(
                    "Teacher/模型产出的样本需先通过独立验证（EVIDENCE_CHECK / PROGRAM_TEST）才能提交人工批准")
        target = SampleStatus.APPROVED.value if approve else SampleStatus.REJECTED.value
        if target not in ALLOWED_SAMPLE_TRANSITIONS.get(s.status, set()):
            raise ValueError(f"非法样本状态迁移: {s.status} → {target}")
        ver = "HUMAN_APPROVED" if approve else "REJECTED"
        self.repo.update_sample_review(sample_id, target, ver)
        return self.repo.get_training_sample(sample_id) or s

    # ---------------- 独立验证记录（Teacher/模型样本入训练集的前置条件） ----------------
    VERIFICATION_TYPES = {"EVIDENCE_CHECK", "PROGRAM_TEST", "HUMAN_REVIEW"}

    def add_verification(self, sample_id: str, verification_type: str, verifier: str,
                         passed: bool, claim: str, basis: str, detail: str = "") -> None:
        """记录一次针对「具体主张」的独立验证（GPT：不能只给整条样本打通过标签）。

        - claim：被验证的具体主张文本（从样本答案中摘出的可核验陈述）
        - basis：依据（证据 id / 测试用例 / 规则），必须非空
        - verifier 不能是产出该样本的模型本身（禁止自我证明）
        """
        s = self.repo.get_training_sample(sample_id)
        if s is None:
            raise KeyError(f"样本不存在: {sample_id}")
        if verification_type not in self.VERIFICATION_TYPES:
            raise ValueError(f"verification_type 必须是 {sorted(self.VERIFICATION_TYPES)} 之一")
        if not verifier.strip():
            raise ValueError("verifier 必填")
        if not (claim or "").strip() or not (basis or "").strip():
            raise ValueError("必须写明验证的是哪条主张（claim）与依据（basis）")
        prov = (s.created_by or "").lower()
        if prov.startswith(("teacher", "model")) and verifier.strip().lower() == prov:
            raise PermissionError("禁止样本产出者自我验证")
        self.repo.add_verification(sample_id, verification_type, verifier, passed, claim.strip(), basis.strip(), detail)
        if passed and verification_type in ("EVIDENCE_CHECK", "PROGRAM_TEST") \
                and s.verification_status in ("FILTER_PASSED", "UNVERIFIED"):
            self.repo.update_sample_review(sample_id, s.status, "EVIDENCE_VERIFIED")
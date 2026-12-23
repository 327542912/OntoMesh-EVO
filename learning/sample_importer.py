"""M4.0.4-A：已批准 Teacher 审核条目 → 正式 TrainingSample 导入（CPU，不加载模型）。

约束：
- 每次导入都重新调用 TeacherReviewStore.is_importable（不信任历史 APPROVED；撤销后立即拒绝）；
- 幂等：同一审核条目+转换版本生成确定性 sample_id，重复导入返回原样本不新建；
- 原始回答原样写入 expected_answer，不做清洗/格式化改写；
- source_ids 绑定审核条目 id，source_hash 绑定原始 prompt+response，记录 transformation_version；可双向反查。
"""
from __future__ import annotations

import hashlib
import json

from cognitive.service import OntoMeshMemory
from core.types import TrainingSample
from learning.data_filter import DataFilter
from learning.dataset_builder import TASK_RULES
from learning.teacher_review import TeacherReviewStore

IMPORT_VERSION = "m4.0.4-A-v0.1"


def import_teacher_item(memory: OntoMeshMemory, item_id: str, transformation_version: str = IMPORT_VERSION) -> dict:
    trs = TeacherReviewStore(memory.db)
    ok, reasons = trs.is_importable(item_id)
    if not ok:
        raise PermissionError(f"审核条目 {item_id} 未满足导入准入: {reasons}")
    item = trs.get(item_id)
    if item["sample_type"] not in TASK_RULES:
        raise ValueError(f"未知 sample_type: {item['sample_type']!r}")
    raw_hash = hashlib.sha256(f"{item['prompt']}\n{item['raw_response']}".encode()).hexdigest()
    sid = "ts_tr_" + hashlib.sha256(f"{item_id}\n{transformation_version}\n{raw_hash}".encode()).hexdigest()[:12]
    existing = memory.repo.get_training_sample(sid)
    if existing is not None:
        if existing.expected_answer != item["raw_response"]:
            raise ValueError("既有样本原始回答与审核条目不一致，禁止覆盖")
        return {"sample": existing, "created": False, "review_item_id": item_id, "trace": trace_item(memory, item_id)}
    sample = TrainingSample(
        id=sid, sample_type=item["sample_type"], messages=[{"role": "user", "content": item["prompt"]}],
        source_ids=[item_id], expected_answer=item["raw_response"], status="DRAFT",
        license=item["license"], created_by=f"teacher_review_import:{transformation_version}",
        source_type="TEACHER_OUTPUT", source_version=item["model_revision"] or "unknown",
        source_hash=raw_hash, transformation_version=transformation_version, verification_status="UNVERIFIED")
    flt = DataFilter(memory)
    res = flt.run([sample])
    if res["rejected"]:
        issues = [r.issues for r in res["results"] if not r.passed]
        raise ValueError(f"DataFilter 拒绝导入样本: {issues}")
    # 把审核条目的独立验证记录落到 sample_verifications，供 DataFilter.review 检查
    ver = next(r for r in item["verification_records"] if r.get("passed"))
    flt.add_verification(sid, "EVIDENCE_CHECK", ver["verifier"], True,
                         claim=f"Teacher 输出与已批准审核条目 {item_id} 一致",
                         basis=json.dumps(ver.get("checks", {}), ensure_ascii=False)[:500],
                         detail="imported from TeacherReviewStore")
    saved = memory.repo.get_training_sample(sid)
    return {"sample": saved, "created": True, "review_item_id": item_id, "trace": trace_item(memory, item_id)}


def trace_item(memory: OntoMeshMemory, item_id: str) -> dict:
    samples = [s.id for s in memory.repo.list_training_samples() if item_id in s.source_ids]
    datasets = []
    for d in memory.repo.list_datasets():
        ids = {sid for sid, _, _ in memory.repo.list_dataset_items(d["id"])}
        hit = sorted(ids & set(samples))
        if hit:
            datasets.append({"dataset_id": d["id"], "name": d["name"], "version": d["version"], "samples": hit})
    return {"review_item_id": item_id, "sample_ids": sorted(samples), "datasets": datasets}

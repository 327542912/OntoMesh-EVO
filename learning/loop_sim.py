"""M4.0.4-B：CPU 自主学习治理闭环模拟（不加载模型、不启动真实训练，临时库合成条目）。"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from cognitive.service import OntoMeshMemory
from core.config import Config
from learning.autonomy import AutonomyScheduler
from learning.data_filter import DataFilter
from learning.dataset_registry import DatasetRegistry
from learning.job_queue import TrainingJobQueue
from learning.sample_importer import import_teacher_item
from learning.teacher_review import TeacherReviewStore
from learning.task_store import task_fingerprint
from memory.database import Database
from training.registry import ModelRegistry, evaluate_gate


def run_closed_loop(db_path: Path | None = None, *, eval_passes: bool = True,
                    authorize_promotion: bool = True, simulate_resource_block: bool = True,
                    self_promote_attempt: bool = False) -> dict:
    """在独立临时库（或指定路径）运行一次完整闭环；返回可追溯 trace。"""
    if db_path is None:
        db_path = Path(tempfile.mkdtemp(prefix="ontomesh_loop_")) / "sim.db"
    cfg = Config(db_path=Path(db_path), confidence_threshold=0.60)
    mem = OntoMeshMemory(cfg)
    db = mem.db
    trace: dict = {"db_path": str(db_path), "steps": []}

    # 1) 知识缺口发现 + 学习任务提议
    ev = mem.nodes.add_evidence("EXPERIMENT_LOG", "sim/synthetic.md", excerpt="合成闭环测试证据", license="internal")
    hyp = mem.nodes.create_node("HYPOTHESIS", "合成待检验假设", "仅用于闭环模拟，不进入真实研究库", 0.8, [ev.id])
    sched = AutonomyScheduler(mem)
    scan = sched.scan()
    task = sched.execute_next()
    if task is None:
        raise RuntimeError("模拟失败：缺口未生成学习任务")
    trace["gap_task_id"] = task["id"]
    trace["steps"].append({"step": "gap_discovered", "gap_type": task["gap_type"], "task_id": task["id"],
                           "status": task["status"], "gap_present": task["result"].get("gap_recheck", {}).get("present")})
    sched.resolve(task["id"], "DONE", note="合成闭环：学习任务已生成数据", actor="user_sim")

    # 2) Teacher 数据审核 → 独立验证 → 人工批准 → 导入样本 → DataFilter → 人工审批
    trs, flt = TeacherReviewStore(db), DataFilter(mem)
    items = []
    for i in range(3):
        it = trs.create_item(
            prompt=f"合成问题 {i}：请说明闭环治理规则。",
            raw_response=f"合成原始回答 {i}：未验证输出不得进入训练集。",
            producer="teacher_sim:mock", model_repo="Qwen/Qwen3-0.6B",
            model_revision="sim-revision", source_ref=f"sim://teacher/run/{i}",
            license="apache-2.0", sample_type="fact_qa")
        trs.record_verification(it["id"], verifier="verifier_sim", checks={"grounded": True, "license_ok": True}, passed=True)
        trs.submit_for_review(it["id"], actor="verifier_sim")
        trs.approve(it["id"], reviewer="user_sim", note="合成审核通过")
        items.append(it["id"])
    trace["teacher_review_item_ids"] = items
    trace["steps"].append({"step": "teacher_review_approved", "count": len(items)})

    sample_ids = []
    for iid in items:
        imp = import_teacher_item(mem, iid)
        flt.review(imp["sample"].id, True, reviewer="user_sim")
        sample_ids.append(imp["sample"].id)
    trace["sample_ids"] = sample_ids
    trace["steps"].append({"step": "samples_imported_approved", "count": len(sample_ids)})

    # 3) 数据集构建与来源组隔离
    reg = DatasetRegistry(mem)
    ds = reg.create("sim-teacher-corpus", "v0.1", sample_ids, seed=7, note="M4 v0.4 合成闭环，不进入真实研究库")
    verify = reg.verify(ds["id"])
    trace["dataset"] = {"id": ds["id"], "version": ds["version"], "stats": ds["stats"], "verify": verify}
    trace["steps"].append({"step": "dataset_built", "dataset_id": ds["id"], "verify_ok": not verify, "stats": ds["stats"]})

    # 4) 模型登记、训练任务入队、资源检查、模拟执行
    mr = ModelRegistry(db)
    mr.register(model_id="sim_student", name="Qwen3-0.6B-sim", role="STUDENT",
                base_model="Qwen/Qwen3-0.6B", path="", license="apache-2.0", actor="user_sim")
    q = TrainingJobQueue(db)
    enq = q.enqueue(model_version_id="sim_student", config={"dataset": ds["id"], "method": "simulation-only"},
                    authorized_by="user_sim", requested_by=task["id"], idempotency_key=f"{task['id']}:{ds['id']}",
                    timeout_seconds=3600, blocked_reason="BLOCKED_GPU_SIM" if simulate_resource_block else "")
    job = enq["job"]
    job_id = job["id"]
    trace["job_id"] = job_id
    trace["steps"].append({"step": "job_enqueued", "job_id": job_id, "status": job["status"]})
    if simulate_resource_block:
        q.release(job_id, actor="resource_scheduler")
        trace["steps"].append({"step": "resource_checked_released", "job_id": job_id})
    q.start(job_id, actor="trainer_sim")
    q.finish(job_id, status="SUCCEEDED", metrics={"simulated": True}, actor="trainer_sim")
    trace["steps"].append({"step": "job_simulated_finished", "job_id": job_id, "status": q.get(job_id)["status"]})

    # 5) 评估登记 + 晋级提议 + 授权
    metrics = ({"val_exact_match": 0.5, "test_exact_match": 0.5, "val_non_empty_rate": 1.0, "test_non_empty_rate": 1.0}
               if eval_passes else
               {"val_exact_match": 0.0, "test_exact_match": 0.0, "val_non_empty_rate": 1.0, "test_non_empty_rate": 1.0})
    ev_hold = mr.record_evaluation("sim_student", "m41_holdout", metrics, actor="evaluator_sim")
    ev_reg = mr.record_evaluation("sim_student", "m41_regression", {"passed": True}, actor="evaluator_sim")
    gate_ok, gate_fails = evaluate_gate(metrics)
    trace["evaluation"] = {"holdout_passed": ev_hold["passed"], "regression_passed": ev_reg["passed"],
                           "gate_ok": gate_ok, "gate_failures": gate_fails}
    trace["steps"].append({"step": "evaluation_recorded", "gate_ok": gate_ok})

    promotion = {"attempted": False, "approved": False, "reason": "eval_gate_not_passed"}
    if gate_ok:
        if self_promote_attempt:
            try:
                mr.promote("sim_student", actor="model:self")
            except ValueError as e:
                promotion = {"attempted": True, "approved": False, "reason": f"self_promotion_rejected:{e}"}
                trace["steps"].append({"step": "self_promotion_rejected", "reason": str(e)})
        if authorize_promotion:
            promoted = mr.promote("sim_student", actor="user_sim", note="合成闭环授权")
            promotion = {"attempted": True, "approved": True, "reason": "authorized", "status": promoted["status"]}
        elif not self_promote_attempt:
            promotion = {"attempted": True, "approved": False, "reason": "authorization_denied"}
    trace["promotion"] = promotion
    trace["model_status"] = mr.get("sim_student")["status"]
    trace["steps"].append({"step": "promotion_decided", **promotion, "model_status": trace["model_status"]})
    trace["job_events"] = [e["event_type"] for e in q.events(job_id)]
    trace["success"] = (trace["model_status"] == "ACTIVE") if (gate_ok and authorize_promotion) else (trace["model_status"] == "REGISTERED")
    trace["training_authorized"] = False  # 始终不触发真实训练
    trace["simulation_only"] = True
    return trace


if __name__ == "__main__":
    print(json.dumps(run_closed_loop(), ensure_ascii=False, indent=2))

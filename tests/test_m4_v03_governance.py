"""M4 v0.3：Teacher 数据审核包 + 训练任务队列治理（CPU 元数据层，不训练）。"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from learning.job_queue import JobQueueError, TrainingJobQueue
from learning.teacher_review import TeacherReviewError, TeacherReviewStore
from memory.database import Database
from training.registry import ModelRegistry

ROOT = Path(__file__).resolve().parent.parent


def _db(tmp_path):
    db = Database(tmp_path / "gov.db")
    db.init_schema()
    return db


def _create(st):
    return st.create_item(prompt="bits/char 是什么？", raw_response="每字符比特数，用于跨词表比较。",
                          producer="teacher:Qwen3-0.6B@c1899de", model_repo="Qwen/Qwen3-0.6B",
                          model_revision="c1899de289a04d12100db370d81485cdf75e47ca",
                          source_ref="teacher-run-001", license="apache-2.0", sample_type="fact_qa")


def test_teacher_review_requires_verification_and_human_approval(tmp_path):
    st = TeacherReviewStore(_db(tmp_path))
    item = _create(st)
    assert item["status"] == "RECEIVED"
    assert st.approved_training_candidates() == []
    pkt = st.review_packet(item["id"])
    assert pkt["mutations_applied"] is False and pkt["eligible_for_training"] is False
    assert pkt["raw_response"] and pkt["source"]["license"] == "apache-2.0"
    # 未验证不能提交审批
    with pytest.raises(TeacherReviewError):
        st.submit_for_review(item["id"])
    # 生产者/teacher/model 不能自验证
    with pytest.raises(TeacherReviewError):
        st.record_verification(item["id"], verifier=item["producer"], checks={"grounded": True}, passed=True)
    with pytest.raises(TeacherReviewError):
        st.record_verification(item["id"], verifier="model:auditor", checks={"grounded": True}, passed=True)
    # 独立验证通过 → 仍不能直接进训练候选，必须人工批准
    v = st.record_verification(item["id"], verifier="verifier_1", checks={"grounded": True, "source_ok": True}, passed=True)
    assert v["status"] == "VERIFIED" and v["verification_records"][0]["verifier"] == "verifier_1"
    assert st.approved_training_candidates() == []
    s = st.submit_for_review(item["id"])
    assert s["status"] == "WAITING_HUMAN"
    # 角色分离：验证器/模型不能批准
    with pytest.raises(TeacherReviewError):
        st.approve(item["id"], reviewer="verifier_1")
    with pytest.raises(TeacherReviewError):
        st.approve(item["id"], reviewer="model:self")
    a = st.approve(item["id"], reviewer="user", note="核对来源与答案")
    assert a["status"] == "APPROVED" and a["approved_by"] == "user"
    out = st.approved_training_candidates()
    assert len(out) == 1 and out[0]["id"] == item["id"]
    assert out[0]["verification_records"][0]["checks"]["grounded"] is True
    assert [e["event_type"] for e in st.events(item["id"])] == ["CREATED", "VERIFIED", "SUBMITTED", "APPROVED"]


def test_teacher_review_failed_verification_and_reject(tmp_path):
    st = TeacherReviewStore(_db(tmp_path))
    item = _create(st)
    v = st.record_verification(item["id"], verifier="verifier_1", checks={"grounded": False},
                               passed=False, failure_reason="回答与证据不符")
    assert v["status"] == "VERIFY_FAILED" and "回答与证据不符" in v["failure_reasons"]
    with pytest.raises(TeacherReviewError):
        st.submit_for_review(item["id"])
    with pytest.raises(TeacherReviewError):
        st.approve(item["id"], reviewer="user")
    r = st.reject(item["id"], reviewer="user", note="验证失败")
    assert r["status"] == "REJECTED" and st.approved_training_candidates() == []


def test_job_queue_states_idempotency_cancel_retry_timeout_audit(tmp_path):
    db = _db(tmp_path)
    reg = ModelRegistry(db)
    reg.register(model_id="m_base", name="Qwen3-0.6B", role="STUDENT", license="apache-2.0")
    q = TrainingJobQueue(db)
    # 模型/Teacher 不能给自己授权训练
    with pytest.raises(JobQueueError):
        q.enqueue(model_version_id="m_base", config={"lr": 1e-4}, authorized_by="model:self")
    with pytest.raises(JobQueueError):
        q.enqueue(model_version_id="m_base", config={"lr": 1e-4}, authorized_by="teacher:x")
    r1 = q.enqueue(model_version_id="m_base", config={"lr": 1e-4}, authorized_by="user",
                   idempotency_key="lora-run-1", priority=80, timeout_seconds=60)
    assert r1["action"] == "created" and r1["job"]["status"] == "QUEUED"
    r2 = q.enqueue(model_version_id="m_base", config={"lr": 1e-4}, authorized_by="user", idempotency_key="lora-run-1")
    assert r2["action"] == "existing" and r2["job"]["id"] == r1["job"]["id"]
    with pytest.raises(JobQueueError):
        q.enqueue(model_version_id="m_base", config={"lr": 9e-4}, authorized_by="user", idempotency_key="lora-run-1")
    job = r1["job"]["id"]
    with pytest.raises(JobQueueError):
        q.start(job, actor="model:self")
    started = q.start(job, actor="trainer")
    assert started["status"] == "RUNNING" and started["attempts"] == 1
    # 超时检查（不启动真实训练）
    future = (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat()
    timed = q.check_timeouts(now_iso=future)
    assert len(timed) == 1 and timed[0]["status"] == "TIMED_OUT"
    retried = q.retry(job, actor="user", note="超时重试")
    assert retried["status"] == "QUEUED" and retried["attempts"] == 1
    started2 = q.start(job, actor="trainer")
    assert started2["attempts"] == 2
    cancelled = q.cancel(job, actor="user", note="手动取消")
    assert cancelled["status"] == "CANCELLED" and cancelled["cancelled_at"]
    with pytest.raises(JobQueueError):
        q.cancel(job, actor="user")
    # blocked resource + release
    r3 = q.enqueue(model_version_id="m_base", config={"lr": 2e-4}, authorized_by="user", blocked_reason="BLOCKED_GPU")
    blocked = r3["job"]
    assert blocked["status"] == "BLOCKED_RESOURCE"
    with pytest.raises(JobQueueError):
        q.start(blocked["id"], actor="trainer")
    released = q.release(blocked["id"], actor="scheduler")
    assert released["status"] == "QUEUED"
    s = q.start(blocked["id"], actor="trainer")
    fin = q.finish(blocked["id"], status="SUCCEEDED", metrics={"val_exact_match": 0.25}, actor="trainer")
    assert fin["status"] == "SUCCEEDED" and fin["metrics"]["val_exact_match"] == 0.25
    # 训练完成不等于晋级：模型仍 REGISTERED，且仍需独立评估与人工授权
    assert reg.get("m_base")["status"] == "REGISTERED"
    with pytest.raises(ValueError):
        reg.promote("m_base", actor="model:self")
    assert [e["event_type"] for e in q.events(job)] == ["CREATED", "STARTED", "TIMED_OUT", "RETRIED", "STARTED", "CANCELLED"]
    assert [e["event_type"] for e in q.events(blocked["id"])] == ["CREATED", "BLOCKED", "RELEASED", "STARTED", "FINISHED"]


def test_cli_help_and_queue_summary(tmp_path):
    import subprocess, sys
    env = {"ONTOMESH_EVO_DB": str(tmp_path / "q.db"), "PATH": "/usr/bin:/bin"}
    for script, word in (("scripts/teacher_review_cli.py", "approve"), ("scripts/job_queue_cli.py", "enqueue")):
        cp = subprocess.run([sys.executable, script, "--help"], cwd=ROOT, capture_output=True, text=True, timeout=60, env=env)
        assert cp.returncode == 0 and word in cp.stdout

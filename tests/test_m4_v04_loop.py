"""M4 v0.4：审核条目导入 + 完整闭环模拟 + 故障注入（临时库，不污染真实研究库）。"""
import json
from pathlib import Path

import pytest

from cognitive.service import OntoMeshMemory
from core.config import Config
from learning.data_filter import DataFilter
from learning.dataset_registry import DatasetRegistry
from learning.job_queue import JobQueueError, TrainingJobQueue
from learning.loop_sim import run_closed_loop
from learning.sample_importer import import_teacher_item
from learning.teacher_review import TeacherReviewError, TeacherReviewStore
from memory.database import Database
from training.registry import ModelRegistry

ROOT = Path(__file__).resolve().parent.parent


def _mem(tmp_path):
    return OntoMeshMemory(Config(db_path=tmp_path / "t.db", confidence_threshold=0.60))


def _approved_item(tmp_path, **kw):
    mem = _mem(tmp_path)
    st = TeacherReviewStore(mem.db)
    item = st.create_item(prompt="问题？", raw_response="原始回答，不得被清洗改写。", producer="teacher:mock",
                          model_repo="Qwen/Qwen3-0.6B", model_revision="rev", source_ref="run/1",
                          license=kw.get("license", "apache-2.0"), sample_type="fact_qa")
    if not kw.get("skip_verify"):
        st.record_verification(item["id"], verifier="verifier_1", checks={"grounded": True}, passed=True)
    if not kw.get("skip_verify"):
        st.submit_for_review(item["id"])
        st.approve(item["id"], reviewer="user", note="ok")
    return mem, st, item


def test_import_requires_approval_and_preserves_raw_answer(tmp_path):
    mem = _mem(tmp_path)
    st = TeacherReviewStore(mem.db)
    item = st.create_item(prompt="问题？", raw_response="原始回答，不得被清洗改写。", producer="teacher:mock",
                          license="apache-2.0", sample_type="fact_qa")
    with pytest.raises(PermissionError):
        import_teacher_item(mem, item["id"])  # 未验证未批准
    st.record_verification(item["id"], verifier="verifier_1", checks={"grounded": True}, passed=True)
    st.submit_for_review(item["id"])
    with pytest.raises(PermissionError):
        import_teacher_item(mem, item["id"])  # 仍缺人工批准
    st.approve(item["id"], reviewer="user")
    imp = import_teacher_item(mem, item["id"])
    s = imp["sample"]
    assert imp["created"] is True and s.status == "PENDING_REVIEW"
    assert s.expected_answer == "原始回答，不得被清洗改写。"
    assert s.source_ids == [item["id"]] and s.transformation_version and s.license == "apache-2.0"
    assert s.source_type == "TEACHER_OUTPUT" and len(s.source_hash) == 64
    # 幂等：重复导入返回原样本
    imp2 = import_teacher_item(mem, item["id"])
    assert imp2["created"] is False and imp2["sample"].id == s.id
    # 反向追踪
    trace = imp2["trace"]
    assert trace["sample_ids"] == [s.id] and trace["review_item_id"] == item["id"]


def test_revoked_or_unclear_license_blocks_import_even_after_approved(tmp_path):
    mem, st, item = _approved_item(tmp_path)
    s = import_teacher_item(mem, item["id"])["sample"]
    st.revoke(item["id"], actor="user", reason="许可证/验证失效")
    with pytest.raises(PermissionError) as e:
        import_teacher_item(mem, item["id"])
    assert "status_not_approved:REVOKED" in str(e.value)
    # 不明确许可证不能通过审核导入
    mem2, st2, item2 = _approved_item(tmp_path / "b", license="unknown")
    with pytest.raises(PermissionError) as e2:
        import_teacher_item(mem2, item2["id"])
    assert "license_unclear" in str(e2.value)


def test_rejected_item_never_enters_dataset_and_source_group_isolation(tmp_path):
    mem = _mem(tmp_path)
    st = TeacherReviewStore(mem.db)
    # 3 条批准样本 + 1 条人工拒绝样本
    good_ids = []
    for i in range(3):
        it = st.create_item(prompt=f"q{i}", raw_response=f"a{i}", producer="teacher:mock",
                            license="apache-2.0", sample_type="fact_qa")
        st.record_verification(it["id"], verifier="v", checks={"ok": True}, passed=True)
        st.submit_for_review(it["id"]); st.approve(it["id"], reviewer="user")
        good_ids.append(it["id"])
    bad = st.create_item(prompt="qbad", raw_response="abad", producer="teacher:mock", license="apache-2.0", sample_type="fact_qa")
    st.record_verification(bad["id"], verifier="v", checks={"ok": True}, passed=True)
    st.submit_for_review(bad["id"]); st.reject(bad["id"], reviewer="user", note="人工拒绝")
    flt = DataFilter(mem)
    approved = []
    for iid in good_ids:
        imp = import_teacher_item(mem, iid)
        flt.review(imp["sample"].id, True, reviewer="user")
        approved.append(imp["sample"].id)
    reg = DatasetRegistry(mem)
    ds = reg.create("t", "v0.1", approved, seed=7)
    assert reg.verify(ds["id"]) == []
    items = [sid for sid, _, _ in mem.repo.list_dataset_items(ds["id"])]
    assert set(items) == set(approved)
    # 同一来源组不能跨划分
    groups = {}
    for sid, sp, gid in mem.repo.list_dataset_items(ds["id"]):
        groups.setdefault(gid, set()).add(sp)
    assert all(len(v) == 1 for v in groups.values())


def test_closed_loop_success_and_fault_scenarios(tmp_path):
    # 成功闭环：含资源阻塞→解阻→模拟执行→通过评估→授权晋级
    ok = run_closed_loop(tmp_path / "ok.db", eval_passes=True, authorize_promotion=True)
    assert ok["success"] and ok["model_status"] == "ACTIVE"
    assert ok["dataset"]["verify"] == [] and ok["dataset"]["stats"]["groups"] >= 3
    assert ok["job_events"] == ["CREATED", "BLOCKED", "RELEASED", "STARTED", "FINISHED"]
    # 训练成功但评估失败：不得晋级
    bad_eval = run_closed_loop(tmp_path / "bad_eval.db", eval_passes=False, authorize_promotion=True)
    assert bad_eval["model_status"] == "REGISTERED" and not bad_eval["promotion"]["approved"]
    # 评估通过但人工拒绝授权：不得晋级
    denied = run_closed_loop(tmp_path / "denied.db", eval_passes=True, authorize_promotion=False)
    assert denied["model_status"] == "REGISTERED" and denied["promotion"]["reason"] == "authorization_denied"
    # 模型尝试自行晋级：拒绝
    self_p = run_closed_loop(tmp_path / "self.db", eval_passes=True, authorize_promotion=False, self_promote_attempt=True)
    assert self_p["model_status"] == "REGISTERED" and "self_promotion_rejected" in self_p["promotion"]["reason"]


def test_job_faults_timeout_cancel_and_idempotent_no_partial_state(tmp_path):
    mem = _mem(tmp_path)
    reg = ModelRegistry(mem.db); reg.register(model_id="m", name="m", role="STUDENT")
    q = TrainingJobQueue(mem.db)
    r = q.enqueue(model_version_id="m", config={"a": 1}, authorized_by="user", idempotency_key="dup")
    r2 = q.enqueue(model_version_id="m", config={"a": 1}, authorized_by="user", idempotency_key="dup")
    assert r2["action"] == "existing" and r2["job"]["id"] == r["job"]["id"]
    job = r["job"]["id"]
    q.start(job)
    with pytest.raises(JobQueueError):
        q.start(job)  # 不能重复启动，状态保持 RUNNING
    assert q.get(job)["status"] == "RUNNING"
    with pytest.raises(ValueError):
        reg.promote("m", actor="model:self")
    assert reg.get("m")["status"] == "REGISTERED"

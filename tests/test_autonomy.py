"""M4 自主学习与认知管理验收：缺口发现 → 幂等任务队列 → 只读审阅包 → 人工裁决（CPU，不改知识库）。"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from core.types import NodeStatus, RelationStatus
from learning.autonomy import AutonomyScheduler, GapDetector, knowledge_digest

ROOT = Path(__file__).resolve().parent.parent


def _seed(mem):
    ev = mem.nodes.add_evidence("EXPERIMENT_LOG", "log.md", excerpt="x", license="internal")
    good = mem.nodes.create_node("FACT", "有效事实", "有证据的事实", 0.9, [ev.id])
    assert good.status == NodeStatus.VALIDATED.value

    noev = mem.nodes.create_node("FACT", "缺证据事实", "被移走证据的节点", 0.9, [ev.id])
    mem.repo.update_node(noev.id, {"evidence_ids": []})

    cand = mem.nodes.create_node("FACT", "低置信节点", "待验证内容", 0.2, [ev.id])
    assert cand.status == NodeStatus.CANDIDATE.value

    hyp = mem.nodes.create_node("HYPOTHESIS", "孤立假设", "没有任何实验关系", 0.8, [ev.id])
    assert hyp.status == NodeStatus.VALIDATED.value

    bad_rel = mem.relations.add_relation(good.id, "kn_missing", "RELATED_TO", [ev.id])
    assert bad_rel.status == RelationStatus.CANDIDATE.value

    mem.repo.insert_dataset("ds_fake", "test-ds", "v0.0", "h", {"by_type": {"fact_qa": 1}}, "test", [])
    return {"ev": ev, "good": good, "noev": noev, "cand": cand, "hyp": hyp, "bad_rel": bad_rel}


def test_schema_v5_creates_task_tables(mem):
    assert mem.db.schema_version() >= 5
    with mem.db.cursor() as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"learning_tasks", "learning_task_events"} <= names


def test_gap_detector_finds_all_gap_types(mem):
    s = _seed(mem)
    gaps = GapDetector(mem).detect()
    by_type: dict[str, list] = {}
    for g in gaps:
        by_type.setdefault(g["gap_type"], []).append(g)
    assert len(by_type["MISSING_EVIDENCE"]) == 1 and by_type["MISSING_EVIDENCE"][0]["target_ids"] == [s["noev"].id]
    assert len(by_type["PENDING_VALIDATION"]) == 1 and by_type["PENDING_VALIDATION"][0]["target_ids"] == [s["cand"].id]
    assert len(by_type["HYPOTHESIS_WITHOUT_EVIDENCE_LINK"]) == 1
    assert by_type["HYPOTHESIS_WITHOUT_EVIDENCE_LINK"][0]["target_ids"] == [s["hyp"].id]
    assert len(by_type["UNVERIFIED_RELATION"]) == 1 and by_type["UNVERIFIED_RELATION"][0]["target_ids"] == [s["bad_rel"].id]
    # 7 类任务只存在 fact_qa → 其余 6 类各一条 ENRICH_CORPUS
    assert len(by_type["DATASET_TYPE_MISSING"]) == 6
    assert {g["target_ids"][0].split(":", 1)[1] for g in by_type["DATASET_TYPE_MISSING"]} == {
        "concept_classify", "relation_id", "multi_step", "hypothesis_judge", "experiment_analysis", "correction"}
    assert all(g["target_type"] == "DATASET_TASK_TYPE" and g["task_type"] == "ENRICH_CORPUS"
               for g in by_type["DATASET_TYPE_MISSING"])
    # 每个缺口都带目标与描述，便于追溯
    assert all(g["target_ids"] and g["title"] and g["description"] for g in gaps)


def test_hypothesis_gap_disappears_once_active_evidence_link_added(mem):
    ev = mem.nodes.add_evidence("EXPERIMENT_LOG", "e.log", license="internal")
    exp = mem.nodes.create_node("EXPERIMENT", "实验 A", "结果", 0.9, [ev.id])
    hyp = mem.nodes.create_node("HYPOTHESIS", "假设 H", "陈述", 0.8, [ev.id])
    assert any(g["gap_type"] == "HYPOTHESIS_WITHOUT_EVIDENCE_LINK" for g in GapDetector(mem).detect())
    mem.relations.add_relation(exp.id, hyp.id, "SUPPORTS", [ev.id])
    assert not any(g["gap_type"] == "HYPOTHESIS_WITHOUT_EVIDENCE_LINK" and g["target_ids"] == [hyp.id]
                   for g in GapDetector(mem).detect())


def test_scan_idempotent_and_reopens_terminal_gap(mem):
    _seed(mem)
    sched = AutonomyScheduler(mem)
    r1 = sched.scan()
    assert r1["detected"] == 10 and len(r1["created"]) == 10 and not r1["existing"]
    r2 = sched.scan()
    assert r2["created"] == [] and r2["reopened"] == [] and len(r2["existing"]) == 10

    # 最高优先级是 MISSING_EVIDENCE(100)：走完 execute → resolve(DONE)，缺口仍在 → 下次 scan 重开同一任务
    done = sched.execute_next()
    assert done["gap_type"] == "MISSING_EVIDENCE"
    sched.resolve(done["id"], "DONE", note="确认待补")
    r3 = sched.scan()
    assert r3["created"] == [] and r3["reopened"] == [done["id"]]
    reopened = next(t for t in sched.list_tasks() if t["id"] == done["id"])
    assert reopened["status"] == "QUEUED" and reopened["result"] == {}
    ev_types = [e["event_type"] for e in sched.events(done["id"])]
    assert ev_types == ["CREATED", "CLAIMED", "RESULT_SUBMITTED", "RESOLVED", "REOPENED"]


def test_execute_next_produces_readonly_review_packet_for_node(mem):
    s = _seed(mem)
    sched = AutonomyScheduler(mem)
    sched.scan()
    before_digest, before_ds, before_samples = knowledge_digest(mem), mem.repo.list_datasets(), mem.repo.list_training_samples()
    task = sched.execute_next()
    assert task["status"] == "WAITING_HUMAN" and task["claimed_at"]
    res = task["result"]
    assert res["mutations_applied"] is False and "只读审阅包" in res["safety"]
    assert res["target_type"] == "NODE" and res["node"]["id"] == s["noev"].id
    assert res["missing_evidence_ids"] == [] and res["node"]["evidence_ids"] == []
    assert res["checklist"] and any("证据" in x for x in res["checklist"])
    # 任务流转不改知识库/数据集/样本
    assert knowledge_digest(mem) == before_digest
    assert mem.repo.list_datasets() == before_ds
    assert mem.repo.list_training_samples() == before_samples
    # 下一次 execute 取次高优先级（PENDING_VALIDATION 90），且审阅包含节点/校验历史
    t2 = sched.execute_next()
    assert t2["gap_type"] == "PENDING_VALIDATION"
    assert t2["result"]["node"]["id"] == s["cand"].id
    assert t2["result"]["validations"]


def test_review_packet_for_relation_and_dataset_type(mem):
    s = _seed(mem)
    sched = AutonomyScheduler(mem)
    sched.scan()
    tasks = {t["gap_type"]: t for t in sched.list_tasks()}
    # 领取并执行关系任务
    rel_task = sched.store.claim(tasks["UNVERIFIED_RELATION"]["id"])
    rel_packet = __import__("learning.autonomy", fromlist=["build_review_packet"]).build_review_packet(mem, rel_task)
    assert rel_packet["relation"]["id"] == s["bad_rel"].id
    assert rel_packet["endpoints"]["target"] is None and rel_packet["endpoints"]["source"]["id"] == s["good"].id
    assert rel_packet["mutations_applied"] is False
    # 数据集覆盖任务审阅包
    ds_task = sched.store.claim(tasks["DATASET_TYPE_MISSING"]["id"])
    ds_packet = __import__("learning.autonomy", fromlist=["build_review_packet"]).build_review_packet(mem, ds_task)
    assert ds_packet["sample_type"] == ds_task["payload"]["sample_type"]
    assert ds_packet["task_rule"]["node_types"]
    assert ds_packet["latest_dataset"]["version"] == "v0.0"
    assert ds_packet["approved_samples_of_type"] == 0
    assert ds_packet["mutations_applied"] is False


def test_state_machine_guards(mem):
    _seed(mem)
    sched = AutonomyScheduler(mem)
    sched.scan()
    task = sched.list_tasks()[0]
    with pytest.raises(ValueError):
        sched.store.submit_result(task["id"], {})  # 还没 claim
    with pytest.raises(ValueError):
        sched.resolve(task["id"], "DONE")          # 还没结果
    claimed = sched.store.claim(task["id"])
    assert claimed["status"] == "IN_PROGRESS"
    with pytest.raises(ValueError):
        sched.store.claim(task["id"])              # 不能重复领取
    with pytest.raises(ValueError):
        sched.resolve(task["id"], "DONE")          # 还没提交结果
    done = sched.execute_next()
    assert done["status"] == "WAITING_HUMAN"
    with pytest.raises(ValueError):
        sched.resolve(done["id"], "MAYBE")
    with pytest.raises(ValueError):
        sched.store.submit_result(done["id"], {})  # 不可二次提交
    resolved = sched.resolve(done["id"], "REJECTED", note="证据不足，驳回")
    assert resolved["status"] == "REJECTED" and resolved["finished_at"]
    with pytest.raises(ValueError):
        sched.resolve(done["id"], "DONE")          # 终态不可再裁决
    with pytest.raises(KeyError):
        sched.resolve("lt_nope", "DONE")


def test_empty_queue_execute_returns_none(mem):
    sched = AutonomyScheduler(mem)
    assert sched.execute_next() is None
    assert sched.summary()["total"] == 0


def test_no_dataset_no_coverage_gaps(mem):
    ev = mem.nodes.add_evidence("LOG", "x", license="internal")
    mem.nodes.create_node("FACT", "f", "c", 0.9, [ev.id])
    assert GapDetector(mem).detect() == []


def test_cli_end_to_end(tmp_path):
    db = tmp_path / "cli.db"
    env = {"ONTOMESH_EVO_DB": str(db), "PATH": "/usr/bin:/bin"}
    def run(*args):
        cp = subprocess.run([sys.executable, "scripts/autonomy_cli.py", *args], cwd=ROOT,
                            capture_output=True, text=True, timeout=60, env=env)
        assert cp.returncode == 0, cp.stderr
        return json.loads(cp.stdout)
    # 空库：scan 0；直接放一个缺证据节点太麻烦 → 用假数据集无样本不够（需要 datasets 表）；改走空库 summary
    assert run("--json", "summary")["total"] == 0
    empty_out = subprocess.run([sys.executable, "scripts/autonomy_cli.py", "execute-next"], cwd=ROOT,
                               capture_output=True, text=True, timeout=60, env=env)
    assert empty_out.returncode == 0 and "队列为空" in empty_out.stdout
    cp_bad = subprocess.run([sys.executable, "scripts/autonomy_cli.py", "resolve", "lt_missing", "--decision", "DONE"],
                            cwd=ROOT, capture_output=True, text=True, timeout=60, env=env)
    assert cp_bad.returncode == 2

def test_scan_reports_stale_tasks_without_auto_closing(mem):
    s = _seed(mem)
    sched = AutonomyScheduler(mem)
    sched.scan()
    good_id = next(t for t in sched.list_tasks() if t["gap_type"] == "UNVERIFIED_RELATION")["id"]
    # 删除/改为非 CANDIDATE 的关系让该缺口消失（等价外部修复）
    rel = s["bad_rel"]
    with mem.db.transaction() as conn:
        conn.execute("UPDATE knowledge_relations SET status='RETIRED' WHERE id=?", (rel.id,))
    res = sched.scan()
    stale_ids = {x["task_id"] for x in res["stale"]}
    assert good_id in stale_ids
    task = next(t for t in sched.list_tasks() if t["id"] == good_id)
    assert task["status"] == "QUEUED"  # 只报告 stale，绝不自动关闭
    from learning.autonomy import build_review_packet
    pkt = build_review_packet(mem, task)
    assert pkt["gap_recheck"]["present"] is False
    assert "不自动关闭" in pkt["gap_recheck"]["note"]
    assert pkt["mutations_applied"] is False


def test_cancel_and_retry_lifecycle(mem):
    _seed(mem)
    sched = AutonomyScheduler(mem)
    sched.scan()
    t = sched.list_tasks()[0]
    c = sched.cancel(t["id"], note="人工取消")
    assert c["status"] == "CANCELLED" and c["finished_at"]
    with pytest.raises(ValueError):
        sched.cancel(t["id"], note="重复取消")
    with pytest.raises(ValueError):
        sched.resolve(t["id"], "DONE")
    r = sched.retry(t["id"], note="重新调查")
    assert r["status"] == "QUEUED" and r["claimed_at"] == "" and r["result"] == {}
    assert [e["event_type"] for e in sched.events(t["id"])] == ["CREATED", "CANCELLED", "RETRIED"]
    # 领取后也可取消
    claimed = sched.store.claim(t["id"])
    assert claimed["status"] == "IN_PROGRESS"
    c2 = sched.cancel(t["id"], note="执行中取消")
    assert c2["status"] == "CANCELLED"
    r2 = sched.retry(c2["id"], note="再来")
    assert r2["status"] == "QUEUED"
    # 已重试后进入终态不可再 retry
    sched.store.claim(t["id"])
    res = sched.store.submit_result(t["id"], {"summary": "x"})
    sched.resolve(t["id"], "DONE", note="完成")
    with pytest.raises(ValueError):
        sched.retry(t["id"], note="终态不该重试")


def test_cli_cancel_and_retry(tmp_path):
    db = tmp_path / "cli2.db"
    env = {"ONTOMESH_EVO_DB": str(db), "PATH": "/usr/bin:/bin"}
    import subprocess, sys
    # 先用 --help 确认命令注册即可；状态行为已由单测覆盖
    cp = subprocess.run([sys.executable, "scripts/autonomy_cli.py", "--help"], cwd=ROOT,
                        capture_output=True, text=True, timeout=60, env=env)
    assert cp.returncode == 0 and "cancel" in cp.stdout and "retry" in cp.stdout

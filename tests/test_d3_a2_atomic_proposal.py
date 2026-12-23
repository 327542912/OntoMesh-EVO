"""D3-A2：原子化提议审批 API、裁决元数据、数据库幂等约束与真实并发/故障注入。

覆盖：
- schema v7 -> v8 迁移与 knowledge_proposals 非空 idempotency_key 部分唯一索引；
- PROPOSAL_CREATED / APPLIED / REJECTED / APPLY_FAILED 事件与实体、终态同事务；
- apply_proposal_once 的幂等重放、请求指纹冲突、跨提议 key 冲突、终态拒绝；
- REVISE_NODE 基线版本冲突与重放不重复修订；
- 真实 SQLite 独立连接并发（不同 key / 同 key）、busy_timeout 锁竞争与同 key 重试；
- 多写入点故障注入完整回滚 + failure_audit 边界；
- 旧 apply_structure 统一引擎兼容、旧形状与失败快照兼容；
- 历史无 PROPOSAL_CREATED / 无裁决元数据提议兼容；条件终态更新 rowcount 契约；
- 真实库只读哈希由报告阶段单独核对，本文件只操作 tmp_path 临时库。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from cognitive.service import OntoMeshMemory
from cognitive.structure_manager import (
    ApproverNotAuthorized, IdempotencyKeyConflict, IdempotencyRequestMismatch,
    ProposalAlreadyDecided, ProposalError, ProposalVersionConflict,
    proposal_payload_hash, proposal_request_fingerprint,
)
from core.config import Config
from core.types import Evidence
from memory.database import SCHEMA_VERSION, Database
from memory.repository import ProposalStateConflict, utc_now

GOOD = dict(node_type="FACT", title="D3-A2 原子事实", content="用于原子审批测试的事实内容", confidence=0.85)
GOOD2 = dict(node_type="CONCEPT", title="D3-A2 第二节点", content="用于关系审批测试的第二节点", confidence=0.85)

SNAPSHOT_TABLES = (
    "evidence", "knowledge_nodes", "knowledge_node_revisions", "knowledge_relations",
    "knowledge_events", "knowledge_proposals", "validation_records", "training_samples",
    "datasets", "dataset_items", "sample_verifications",
)
BUSINESS_TABLES = tuple(t for t in SNAPSHOT_TABLES if t != "knowledge_events")


def _snapshot(db: Database, tables=SNAPSHOT_TABLES) -> dict[str, list[tuple]]:
    with db.cursor() as conn:
        return {
            t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()]
            for t in tables
        }


def _count(db: Database, table: str) -> int:
    with db.cursor() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _events(mem, pid: str) -> list:
    return mem.repo.list_events(target_id=pid)


def _trigger(db: Database, name: str, ddl: str) -> None:
    with db.transaction() as conn:
        conn.execute(f"CREATE TRIGGER {name} {ddl}")


def _drop_trigger(db: Database, name: str) -> None:
    with db.transaction() as conn:
        conn.execute(f"DROP TRIGGER IF EXISTS {name}")


def _make_proposal(mem, kind: str, payload: dict, proposed_by: str = "model:evo-test") -> str:
    return mem.structure.propose_structure(kind, payload, proposed_by)


def _make_two_nodes(mem, ev) -> tuple:
    n1 = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    n2 = mem.nodes.create_node(**GOOD2, evidence_ids=[ev.id])
    return n1, n2


# ---------------- 1. schema v8 迁移与数据库唯一约束 ----------------
def test_schema_v8_migrates_v7_and_enforces_nonempty_key_unique_index(tmp_path):
    path = tmp_path / "old_v7.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE knowledge_proposals (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL,
                proposed_by TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO knowledge_proposals VALUES
                ('old_pending','CREATE_NODE','{}','model:old','PENDING','2026-01-01T00:00:00+00:00'),
                ('old_applied','CREATE_NODE','{}','model:old','APPLIED','2026-01-02T00:00:00+00:00');
            PRAGMA user_version = 7;
            """
        )
    db = Database(path)
    assert db.schema_version() == 7
    db.init_schema()
    assert db.schema_version() == SCHEMA_VERSION and SCHEMA_VERSION >= 8  # A2 的 v8 迁移在后续 v9 仍成立

    with db.cursor() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(knowledge_proposals)")}
        assert {"decision", "decided_by", "decided_at", "execution_id",
                "idempotency_key", "request_fingerprint", "result_json"} <= cols
        idx = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' "
            "AND name='uq_knowledge_proposals_idempotency_key'"
        ).fetchone()
        assert idx is not None and "WHERE idempotency_key <> ''" in idx["sql"]
        old_rows = conn.execute(
            "SELECT id, decision, decided_by, decided_at, execution_id, idempotency_key, "
            "request_fingerprint, result_json FROM knowledge_proposals ORDER BY id"
        ).fetchall()
    assert [r["id"] for r in old_rows] == ["old_applied", "old_pending"]
    for r in old_rows:
        assert r["decision"] == "" and r["decided_by"] == "" and r["idempotency_key"] == ""
        assert r["result_json"] == "{}"

    # 两行旧空 key 可共存；直接 SQL 写入重复非空 key 必须被数据库索引拒绝（不只是 Python 预检）。
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction() as conn:
            conn.execute("UPDATE knowledge_proposals SET idempotency_key='dup_key' WHERE id='old_pending'")
            conn.execute("UPDATE knowledge_proposals SET idempotency_key='dup_key' WHERE id='old_applied'")
    with db.cursor() as conn:
        keys = [r[0] for r in conn.execute(
            "SELECT idempotency_key FROM knowledge_proposals ORDER BY id").fetchall()]
    assert keys == ["", ""]

    # 旧 PENDING 提议也能走新 API 处理（历史无 PROPOSAL_CREATED 不补造）。
    ev = Evidence(id="ev_mig", source_type="DOCUMENT", source_ref="doc://mig", created_at=utc_now())
    mem = OntoMeshMemory(Config(db_path=path))
    mem.repo.add_evidence(ev)
    pid = mem.structure.propose_structure("CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "model:m")
    res = mem.structure.apply_proposal_once(pid, "user:alice", "mig-key")
    assert res["status"] == "APPLIED" and res["node_status"] == "VALIDATED"


# ---------------- 2. PROPOSAL_CREATED 原子性 ----------------
def test_propose_creates_event_in_same_transaction_and_rolls_back_together(mem, ev):
    pid = mem.structure.propose_structure(
        "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "model:evo-test")
    p = mem.repo.get_proposal(pid)
    events = _events(mem, pid)
    assert [e.event_type for e in events] == ["PROPOSAL_CREATED"]
    e = events[0]
    assert e.actor == "model:evo-test" and e.target_type == "proposal" and e.target_id == pid
    assert e.payload["proposal_id"] == pid and e.payload["kind"] == "CREATE_NODE"
    assert e.payload["proposed_by"] == "model:evo-test"
    assert e.payload["payload_hash"] == proposal_payload_hash(p["payload"])
    assert e.created_at == e.payload["created_at"]

    pid2 = _make_proposal(mem, "CREATE_NODE", {**GOOD, "title": "另一标题", "evidence_ids": [ev.id]})
    before = _snapshot(mem.db)
    _trigger(mem.db, "trg_block_created",
             "BEFORE INSERT ON knowledge_events WHEN NEW.event_type='PROPOSAL_CREATED' "
             "BEGIN SELECT RAISE(ABORT, 'injected created event failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        mem.structure.propose_structure(
            "CREATE_NODE", {**GOOD, "title": "将回滚", "evidence_ids": [ev.id]}, "model:evo-test")
    assert _snapshot(mem.db) == before
    _drop_trigger(mem.db, "trg_block_created")
    assert _count(mem.db, "knowledge_proposals") == 2  # pid + pid2；失败提议未留下


# ---------------- 3. 三种 kind 正常原子 APPLY / REJECT ----------------
def test_apply_all_three_kinds_with_terminal_metadata_and_events(mem, ev):
    p1 = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    r1 = mem.structure.apply_proposal_once(p1, "user:alice", "key-create")
    assert r1["status"] == "APPLIED" and r1["decision"] == "APPROVED"
    assert r1["replayed"] is False and r1["legacy"] is False
    assert r1["node_status"] == "VALIDATED" and r1["version"] == 1
    assert r1["validation_passed"] is True
    node_id = r1["node_id"]

    p2 = _make_proposal(mem, "REVISE_NODE", {
        "node_id": node_id, "changes": {"confidence": 0.91}, "reason": "补充证据后调高置信度"})
    assert mem.repo.get_proposal(p2)["payload"]["base_version"] == 1
    r2 = mem.structure.apply_proposal_once(p2, "user:alice", "key-revise")
    assert r2["status"] == "APPLIED" and r2["node_status"] == "REVISED" and r2["version"] == 2
    assert mem.repo.get_node(node_id).version == 2
    assert len(mem.repo.list_revisions(node_id)) == 1

    n2 = mem.nodes.create_node(**GOOD2, evidence_ids=[ev.id])
    n3 = mem.nodes.create_node(
        node_type="CONCEPT", title="D3-A2 第三节点", content="用于合法 ACTIVE 关系审批的第三节点",
        confidence=0.85, evidence_ids=[ev.id])
    p3 = _make_proposal(mem, "CREATE_RELATION", {
        "source_id": n2.id, "target_id": n3.id, "relation_type": "RELATED_TO",
        "confidence": 0.9, "evidence_ids": [ev.id]})
    r3 = mem.structure.apply_proposal_once(p3, "user:alice", "key-rel")
    assert r3["status"] == "APPLIED" and r3["relation_status"] == "ACTIVE"
    rel_id = r3["relation_id"]

    for pid, result, kind in ((p1, r1, "CREATE_NODE"), (p2, r2, "REVISE_NODE"), (p3, r3, "CREATE_RELATION")):
        prop = mem.repo.get_proposal(pid)
        assert prop["status"] == "APPLIED" and prop["decision"] == "APPROVED"
        assert prop["decided_by"] == "user:alice" and prop["decided_at"] == result["decided_at"]
        assert prop["execution_id"] == result["execution_id"]
        assert prop["idempotency_key"] == result["idempotency_key"]
        assert prop["request_fingerprint"] == result["request_fingerprint"]
        stored = json.loads(prop["result_json"])
        assert stored["status"] == "APPLIED" and "replayed" not in stored
        events = _events(mem, pid)
        assert [e.event_type for e in events] == ["PROPOSAL_CREATED", "PROPOSAL_APPLIED"]
        e = events[1]
        assert e.actor == "user:alice" and e.target_type == "proposal" and e.target_id == pid
        assert e.created_at == result["decided_at"]
        pl = e.payload
        assert pl["attempt_id"] == result["attempt_id"]
        assert pl["execution_id"] == result["execution_id"]
        assert pl["idempotency_key"] == result["idempotency_key"]
        assert pl["decision"] == "APPROVED" and pl["action"] == "APPROVE"
        assert pl["approver"] == "user:alice" and pl["decided_at"] == result["decided_at"]
        assert pl["kind"] == kind and pl["validation_passed"] is True
        assert pl["entity_effect"] == "COMMITTED"
        assert pl["result"]["status"] == "APPLIED"
        outcome = mem.structure.get_proposal_outcome(pid)
        assert outcome["status"] == "APPLIED" and outcome["decided_by"] == "user:alice"
        assert [x["event_type"] for x in outcome["events"]] == ["PROPOSAL_CREATED", "PROPOSAL_APPLIED"]

    with mem.db.cursor() as conn:
        rel = conn.execute("SELECT status FROM knowledge_relations WHERE id=?", (rel_id,)).fetchone()
        assert rel["status"] == "ACTIVE"
        val = conn.execute("SELECT passed FROM validation_records WHERE target_id=?", (node_id,)).fetchall()
        assert len(val) == 2 and all(r["passed"] == 1 for r in val)


def test_manual_reject_writes_rejected_event_and_no_entity(mem, ev):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    before_business = _snapshot(mem.db, BUSINESS_TABLES)
    res = mem.structure.apply_proposal_once(
        pid, "user:alice", "key-reject", decision="REJECT", reason="人工判断证据不足")
    assert res["status"] == "REJECTED" and res["decision"] == "REJECTED"
    assert res["reason"] == "人工判断证据不足"
    # 除提议终态列外，实体/校验/修订/关系均无新增。
    assert _count(mem.db, "knowledge_nodes") == 0
    assert _count(mem.db, "validation_records") == 0
    prop = mem.repo.get_proposal(pid)
    assert prop["status"] == "REJECTED" and prop["decision"] == "REJECTED"
    assert prop["decided_by"] == "user:alice" and prop["idempotency_key"] == "key-reject"
    events = _events(mem, pid)
    assert [e.event_type for e in events] == ["PROPOSAL_CREATED", "PROPOSAL_REJECTED"]
    pl = events[1].payload
    assert pl["decision"] == "REJECT" and pl["action"] == "REJECT"
    assert pl["approver"] == "user:alice" and pl["entity_effect"] == "NONE"
    assert pl["reason"] == "人工判断证据不足" and pl["kind"] == "CREATE_NODE"
    assert res["validation"]["passed"] is True
    # 只有 proposals/events 变化；业务实体表 unchanged
    after_business = _snapshot(mem.db, BUSINESS_TABLES)
    for t in BUSINESS_TABLES:
        if t != "knowledge_proposals":
            assert after_business[t] == before_business[t]


def test_validation_failure_semantics_and_rejected_event(mem, ev):
    bad = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": ["ev_fabricated"]})
    r = mem.structure.apply_proposal_once(bad, "user:alice", "bad-node")
    assert r["status"] == "APPLIED" and r["node_status"] == "CANDIDATE"
    assert r["validation_passed"] is False
    assert "unknown_evidence" in [i["code"] for i in r["validation"]["issues"]]
    pl = _events(mem, bad)[-1].payload
    assert pl["decision"] == "APPROVED" and pl["entity_effect"] == "COMMITTED"
    assert pl["validation_passed"] is False

    n = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    bad_rev = _make_proposal(mem, "REVISE_NODE", {
        "node_id": n.id, "changes": {"title": ""}, "reason": "清空标题"})
    r2 = mem.structure.apply_proposal_once(bad_rev, "user:alice", "bad-rev")
    assert r2["status"] == "REJECTED" and r2["decision"] == "REJECTED"
    assert r2["reason"] == "validation_failed"
    assert mem.repo.get_node(n.id).version == 1 and mem.repo.get_node(n.id).title == GOOD["title"]
    evt = _events(mem, bad_rev)[-1]
    assert evt.event_type == "PROPOSAL_REJECTED"
    assert evt.payload["decision"] == "REJECT" and evt.payload["entity_effect"] == "NONE"
    assert evt.payload["reason"] == "validation_failed"
    val = [v for v in mem.repo.list_validations(target_id=bad_rev) if v["passed"] is False]
    assert len(val) == 1


# ---------------- 4. 审批者授权与请求指纹 ----------------
def test_approver_boundaries_reject_without_writes(mem, ev):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    snapshot = _snapshot(mem.db)
    for bad in ("", "   ", "system", "assistant", "model:qwen", "user:", "user:a b", 123):
        with pytest.raises(ApproverNotAuthorized) as ei:
            mem.structure.apply_proposal_once(pid, bad, "attempt-key")
        assert ei.value.code == "APPROVER_NOT_AUTHORIZED"
        assert _snapshot(mem.db) == snapshot
        assert mem.repo.get_proposal(pid)["status"] == "PENDING"
    with pytest.raises(ValueError):
        mem.structure.apply_proposal_once(pid, "user:alice", "   ")
    with pytest.raises(ValueError):
        mem.structure.apply_proposal_once(pid, "user:alice", "k", decision="MAYBE")
    assert _snapshot(mem.db) == snapshot
    # 无效尝试没有占用 key；随后合法 user:alice 用同一 key 可以执行。
    res = mem.structure.apply_proposal_once(pid, "user:alice", "attempt-key")
    assert res["status"] == "APPLIED" and res["decided_by"] == "user:alice"


def test_request_fingerprint_covers_all_material_fields():
    base = dict(proposal_id="p1", action="APPROVE", approver="user:alice",
                kind="CREATE_NODE", payload={**GOOD, "evidence_ids": ["ev1"]},
                reason="ok", expected_version=1)
    fp = proposal_request_fingerprint(**base)
    assert fp == proposal_request_fingerprint(**base)
    mutations = [
        {"proposal_id": "p2"},
        {"action": "REJECT"},
        {"approver": "user:bob"},
        {"payload": {**base["payload"], "title": "改标题"}},
        {"payload": {**base["payload"], "evidence_ids": ["ev2"]}},
        {"reason": "changed"},
        {"expected_version": 2},
    ]
    for change in mutations:
        assert proposal_request_fingerprint(**{**base, **change}) != fp


def test_same_key_same_request_replays_zero_writes_including_after_reopen(mem, ev):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    first = mem.structure.apply_proposal_once(pid, "user:alice", "idem-1")
    assert first["replayed"] is False
    before = _snapshot(mem.db)
    second = mem.structure.apply_proposal_once(pid, "user:alice", "idem-1")
    assert second["replayed"] is True
    for k in ("proposal_id", "status", "decision", "node_id", "node_status", "version",
              "execution_id", "attempt_id", "idempotency_key", "decided_by", "decided_at"):
        assert second[k] == first[k]
    assert _snapshot(mem.db) == before
    assert len(_events(mem, pid)) == 2
    assert _count(mem.db, "knowledge_nodes") == 1

    # 模拟提交成功但响应丢失后，新进程/新 Database 实例用同 key 重试。
    reopened = OntoMeshMemory(Config(db_path=mem.db.path))
    before_reopen_call = _snapshot(reopened.db)
    third = reopened.structure.apply_proposal_once(pid, "user:alice", "idem-1")
    assert third["replayed"] is True and third["node_id"] == first["node_id"]
    assert third["execution_id"] == first["execution_id"]
    assert _snapshot(reopened.db) == before_reopen_call


def test_same_key_different_request_is_rejected_as_mismatch(mem, ev):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    first = mem.structure.apply_proposal_once(pid, "user:alice", "idem-1", reason="ok")
    before = _snapshot(mem.db)
    cases = [
        dict(approver="user:bob", idempotency_key="idem-1"),
        dict(approver="user:alice", idempotency_key="idem-1", decision="REJECT"),
        dict(approver="user:alice", idempotency_key="idem-1", reason="changed"),
        dict(approver="user:alice", idempotency_key="idem-1", expected_version=1),
    ]
    for kwargs in cases:
        with pytest.raises(IdempotencyRequestMismatch) as ei:
            mem.structure.apply_proposal_once(pid, **kwargs)
        assert ei.value.code == "IDEMPOTENCY_KEY_MISMATCH"
        assert _snapshot(mem.db) == before
    # 篡改已存 payload 也导致指纹不符（实际变更参数纳入指纹）。
    with mem.db.transaction() as conn:
        p = json.loads(conn.execute("SELECT payload FROM knowledge_proposals WHERE id=?", (pid,)).fetchone()[0])
        p["title"] = "tampered"
        conn.execute("UPDATE knowledge_proposals SET payload=? WHERE id=?", (json.dumps(p), pid))
    before_tampered = _snapshot(mem.db)
    with pytest.raises(IdempotencyRequestMismatch):
        mem.structure.apply_proposal_once(pid, "user:alice", "idem-1", reason="ok")
    assert _snapshot(mem.db) == before_tampered
    assert mem.repo.get_proposal(pid)["execution_id"] == first["execution_id"]
    assert len(_events(mem, pid)) == 2


def test_idempotency_key_unique_across_proposals_and_terminal_different_key(mem, ev):
    p1 = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    p2 = _make_proposal(mem, "CREATE_NODE", {
        **GOOD, "title": "第二个原子事实", "evidence_ids": [ev.id]})
    first = mem.structure.apply_proposal_once(p1, "user:alice", "shared-key")
    before = _snapshot(mem.db)

    with pytest.raises(IdempotencyKeyConflict) as ei:
        mem.structure.apply_proposal_once(p2, "user:alice", "shared-key")
    assert ei.value.code == "IDEMPOTENCY_KEY_CONFLICT"
    assert _snapshot(mem.db) == before
    assert mem.repo.get_proposal(p2)["status"] == "PENDING"

    with pytest.raises(ProposalAlreadyDecided) as ei2:
        mem.structure.apply_proposal_once(p1, "user:alice", "another-key")
    assert ei2.value.status == "APPLIED" and ei2.value.decision == "APPROVED"
    assert ei2.value.decided_by == "user:alice" and ei2.value.decided_at == first["decided_at"]
    assert _snapshot(mem.db) == before

    # 先占用 key 的提议被 REJECT 后同样不能把 key 复用于另一个提议。
    p3 = _make_proposal(mem, "CREATE_NODE", {
        **GOOD, "title": "第三个原子事实", "evidence_ids": [ev.id]})
    mem.structure.apply_proposal_once(p3, "user:alice", "reject-shared", decision="REJECT")
    before2 = _snapshot(mem.db)
    with pytest.raises(IdempotencyKeyConflict):
        mem.structure.apply_proposal_once(p2, "user:alice", "reject-shared")
    assert _snapshot(mem.db) == before2
    with pytest.raises(ProposalAlreadyDecided) as ei3:
        mem.structure.apply_proposal_once(p3, "user:alice", "fresh-key")
    assert ei3.value.status == "REJECTED" and ei3.value.decision == "REJECTED"
    assert _snapshot(mem.db) == before2


# ---------------- 5. REVISE_NODE 基线版本 ----------------
def test_revise_version_conflict_zero_writes_and_replay_does_not_reapply(mem, ev):
    n = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    p = _make_proposal(mem, "REVISE_NODE", {
        "node_id": n.id, "changes": {"confidence": 0.91}, "reason": "更新置信度"})
    assert mem.repo.get_proposal(p)["payload"]["base_version"] == 1
    # 另一路径先修订到 v2，旧提议 base_version=1 必须冲突且零写入。
    mem.nodes.revise(n.id, {"confidence": 0.93}, "并发人工修订", actor="user:bob")
    assert mem.repo.get_node(n.id).version == 2
    before = _snapshot(mem.db)
    with pytest.raises(ProposalVersionConflict) as ei:
        mem.structure.apply_proposal_once(p, "user:alice", "rev-conflict")
    assert ei.value.expected_version == 1 and ei.value.current_version == 2
    assert _snapshot(mem.db) == before
    assert mem.repo.get_proposal(p)["status"] == "PENDING"
    with pytest.raises(ProposalVersionConflict):
        mem.structure.apply_proposal_once(p, "user:alice", "rev-conflict", expected_version=1)
    assert _snapshot(mem.db) == before

    # 新提议基线为当前 v2，正常执行后重放不会再次修订。
    p2 = _make_proposal(mem, "REVISE_NODE", {
        "node_id": n.id, "changes": {"confidence": 0.95}, "reason": "第二次更新"})
    assert mem.repo.get_proposal(p2)["payload"]["base_version"] == 2
    r = mem.structure.apply_proposal_once(p2, "user:alice", "rev-ok")
    assert r["version"] == 3 and mem.repo.get_node(n.id).version == 3
    revs = len(mem.repo.list_revisions(n.id))
    after_first = _snapshot(mem.db)
    r2 = mem.structure.apply_proposal_once(p2, "user:alice", "rev-ok")
    assert r2["replayed"] is True and r2["version"] == 3
    assert mem.repo.get_node(n.id).version == 3 and len(mem.repo.list_revisions(n.id)) == revs
    assert _snapshot(mem.db) == after_first
    # 显式 expected_version 与当前一致时也可通过（对新 pending 提议）。
    p3 = _make_proposal(mem, "REVISE_NODE", {
        "node_id": n.id, "changes": {"confidence": 0.96}, "reason": "显式版本"})
    r3 = mem.structure.apply_proposal_once(p3, "user:alice", "rev-expected", expected_version=3)
    assert r3["status"] == "APPLIED" and r3["version"] == 4
    # 显式 expected_version 与 payload 不同但等于当前版本时按显式优先。
    p4 = _make_proposal(mem, "REVISE_NODE", {
        "node_id": n.id, "changes": {"confidence": 0.97}, "reason": "显式覆盖"})
    r4 = mem.structure.apply_proposal_once(p4, "user:alice", "rev-exp-ok", expected_version=4)
    assert r4["status"] == "APPLIED" and r4["version"] == 5


# ---------------- 6. 故障注入完整回滚 ----------------
@pytest.mark.parametrize("case_id", [
    "create_node_entity", "create_node_validation", "create_node_event",
    "create_node_terminal", "revise_node_entity", "create_relation_entity",
])
def test_failure_injection_at_write_points_rolls_back_and_same_key_retry_succeeds(mem, ev, case_id):
    if case_id.startswith("create_node"):
        pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
        kind = "CREATE_NODE"
        if case_id == "create_node_entity":
            ddl = ("BEFORE INSERT ON knowledge_nodes BEGIN "
                   "SELECT RAISE(ABORT, 'injected node insert'); END")
            expected_stage = "entity_write"
        elif case_id == "create_node_validation":
            ddl = ("BEFORE INSERT ON validation_records BEGIN "
                   "SELECT RAISE(ABORT, 'injected validation insert'); END")
            expected_stage = "entity_write"
        elif case_id == "create_node_event":
            ddl = ("BEFORE INSERT ON knowledge_events WHEN NEW.event_type='PROPOSAL_APPLIED' "
                   "BEGIN SELECT RAISE(ABORT, 'injected applied event'); END")
            expected_stage = "proposal_event"
        else:
            ddl = ("BEFORE UPDATE ON knowledge_proposals WHEN NEW.status <> OLD.status "
                   "BEGIN SELECT RAISE(ABORT, 'injected terminal update'); END")
            expected_stage = "proposal_terminal_update"
    elif case_id == "revise_node_entity":
        n = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
        pid = _make_proposal(mem, "REVISE_NODE", {
            "node_id": n.id, "changes": {"confidence": 0.91}, "reason": "故障测试"})
        kind = "REVISE_NODE"
        ddl = ("BEFORE INSERT ON knowledge_node_revisions BEGIN "
               "SELECT RAISE(ABORT, 'injected revision insert'); END")
        expected_stage = "entity_write"
    else:
        n1, n2 = _make_two_nodes(mem, ev)
        pid = _make_proposal(mem, "CREATE_RELATION", {
            "source_id": n1.id, "target_id": n2.id, "relation_type": "RELATED_TO",
            "confidence": 0.9, "evidence_ids": [ev.id]})
        kind = "CREATE_RELATION"
        ddl = ("BEFORE INSERT ON knowledge_relations BEGIN "
               "SELECT RAISE(ABORT, 'injected relation insert'); END")
        expected_stage = "entity_write"

    before_business = _snapshot(mem.db, BUSINESS_TABLES)
    before_event_count = _count(mem.db, "knowledge_events")
    _trigger(mem.db, "trg_inject", ddl)
    res = mem.structure.apply_proposal_once(pid, "user:alice", "retry-key")
    assert res["status"] == "FAILED" and res["outcome"] == "APPLY_FAILED_NO_CHANGE"
    assert res["state_unchanged"] is True and res["failure_stage"] == expected_stage
    assert res["error_code"] == "SQLITE_INTEGRITY_ERROR"
    assert res["failure_audit"] == "RECORDED" and res["replayed"] is False
    assert _snapshot(mem.db, BUSINESS_TABLES) == before_business
    prop = mem.repo.get_proposal(pid)
    assert prop["status"] == "PENDING" and prop["decision"] == ""
    assert prop["idempotency_key"] == "" and prop["execution_id"] == ""
    assert prop["request_fingerprint"] == "" and prop["result_json"] == "{}"
    events = _events(mem, pid)
    assert [e.event_type for e in events] == ["PROPOSAL_CREATED", "PROPOSAL_APPLY_FAILED"]
    assert _count(mem.db, "knowledge_events") == before_event_count + 1
    fail_evt = events[-1]
    assert fail_evt.actor == "user:alice" and fail_evt.target_type == "proposal"
    assert fail_evt.payload["attempt_id"] == res["attempt_id"]
    assert fail_evt.payload["failure_stage"] == expected_stage
    assert fail_evt.payload["error_code"] == "SQLITE_INTEGRITY_ERROR"
    assert fail_evt.payload["state_unchanged"] is True
    assert fail_evt.payload["proposal_id"] == pid
    assert fail_evt.payload["idempotency_key"] == "retry-key"
    assert fail_evt.created_at == fail_evt.payload["created_at"]

    _drop_trigger(mem.db, "trg_inject")
    retry = mem.structure.apply_proposal_once(pid, "user:alice", "retry-key")
    assert retry["status"] == "APPLIED"
    assert retry["replayed"] is False and retry["idempotency_key"] == "retry-key"
    assert retry["attempt_id"] != res["attempt_id"] and retry["execution_id"] != res["execution_id"]
    assert _events(mem, pid)[-1].event_type == "PROPOSAL_APPLIED"
    assert mem.repo.get_proposal(pid)["status"] == "APPLIED"


def test_failure_audit_not_recorded_is_explicit_and_state_unchanged(mem, ev):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    before = _snapshot(mem.db)
    _trigger(mem.db, "trg_fail_entity",
             "BEFORE INSERT ON knowledge_nodes BEGIN SELECT RAISE(ABORT, 'injected'); END")
    _trigger(mem.db, "trg_fail_audit",
             "BEFORE INSERT ON knowledge_events WHEN NEW.event_type='PROPOSAL_APPLY_FAILED' "
             "BEGIN SELECT RAISE(ABORT, 'injected fail audit'); END")
    res = mem.structure.apply_proposal_once(pid, "user:alice", "audit-key")
    assert res["status"] == "FAILED" and res["state_unchanged"] is True
    assert res["failure_audit"] == "NOT_RECORDED"
    assert res["failure_stage"] == "entity_write"
    assert _snapshot(mem.db) == before  # 主事务回滚 + 失败审计也写失败
    assert [e.event_type for e in _events(mem, pid)] == ["PROPOSAL_CREATED"]
    _drop_trigger(mem.db, "trg_fail_entity")
    _drop_trigger(mem.db, "trg_fail_audit")
    ok = mem.structure.apply_proposal_once(pid, "user:alice", "audit-key")
    assert ok["status"] == "APPLIED" and ok["replayed"] is False


# ---------------- 7. 真实 SQLite 并发与锁竞争 ----------------
def test_concurrent_two_connections_different_keys_only_one_wins(mem, ev, monkeypatch):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    barrier = threading.Barrier(2)
    original_write_unit = mem.db.write_unit
    write_conns: list[tuple[int, int]] = []
    original_connect = mem.db._connect_raw

    def traced_connect(isolation_level=""):
        conn = original_connect(isolation_level)
        if isolation_level is None:
            write_conns.append((threading.get_ident(), id(conn)))
        return conn

    @contextmanager
    def barrier_write_unit():
        barrier.wait(timeout=10)  # 两边都已完成只读快路径、准备进入写事务
        with original_write_unit() as unit:
            yield unit

    monkeypatch.setattr(mem.db, "_connect_raw", traced_connect)
    monkeypatch.setattr(mem.db, "write_unit", barrier_write_unit)

    def call(key: str):
        try:
            return ("ok", mem.structure.apply_proposal_once(pid, "user:alice", key))
        except Exception as exc:  # noqa: BLE001
            return ("err", type(exc).__name__, str(exc), getattr(exc, "status", None))

    with ThreadPoolExecutor(max_workers=2) as ex:
        out = list(ex.map(call, ["conc-key-1", "conc-key-2"]))

    oks = [x for x in out if x[0] == "ok"]
    errs = [x for x in out if x[0] == "err"]
    assert len(oks) == 1 and len(errs) == 1
    assert errs[0][1] == "ProposalAlreadyDecided" and errs[0][3] == "APPLIED"
    winner = oks[0][1]
    assert winner["replayed"] is False and winner["status"] == "APPLIED"
    assert len({tid for tid, _ in write_conns}) == 2
    assert len({cid for _, cid in write_conns}) >= 2
    assert _count(mem.db, "knowledge_nodes") == 1
    events = _events(mem, pid)
    assert [e.event_type for e in events].count("PROPOSAL_APPLIED") == 1
    assert [e.event_type for e in events].count("PROPOSAL_CREATED") == 1
    prop = mem.repo.get_proposal(pid)
    assert prop["status"] == "APPLIED" and prop["idempotency_key"] == winner["idempotency_key"]
    assert prop["idempotency_key"] in {"conc-key-1", "conc-key-2"}


def test_concurrent_same_key_same_request_one_executes_one_replays(mem, ev, monkeypatch):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    barrier = threading.Barrier(2)
    original_write_unit = mem.db.write_unit

    @contextmanager
    def barrier_write_unit():
        barrier.wait(timeout=10)
        with original_write_unit() as unit:
            yield unit

    monkeypatch.setattr(mem.db, "write_unit", barrier_write_unit)

    def call(_):
        return mem.structure.apply_proposal_once(pid, "user:alice", "same-conc-key")

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(call, [0, 1]))

    assert all(r["status"] == "APPLIED" for r in results)
    assert len({r["execution_id"] for r in results}) == 1
    assert len({r["node_id"] for r in results}) == 1
    assert sorted(r["replayed"] for r in results) == [False, True]
    assert _count(mem.db, "knowledge_nodes") == 1
    events = _events(mem, pid)
    assert [e.event_type for e in events].count("PROPOSAL_APPLIED") == 1
    assert [e.event_type for e in events].count("PROPOSAL_CREATED") == 1


def test_database_busy_lock_returns_retryable_failure_and_same_key_retry_succeeds(mem, ev, monkeypatch):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    raw = sqlite3.connect(str(mem.db.path), isolation_level=None)
    raw.execute("BEGIN IMMEDIATE")
    try:
        original_connect = mem.db._connect_raw

        def short_timeout(isolation_level=""):
            conn = original_connect(isolation_level)
            conn.execute("PRAGMA busy_timeout = 50")
            return conn

        monkeypatch.setattr(mem.db, "_connect_raw", short_timeout)
        res = mem.structure.apply_proposal_once(pid, "user:alice", "busy-key")
        assert res["status"] == "FAILED" and res["outcome"] == "APPLY_FAILED_NO_CHANGE"
        assert res["error_code"] == "DATABASE_BUSY" and res["retryable"] is True
        assert res["state_unchanged"] is True
        assert res["failure_stage"] == "begin_transaction"
        assert res["failure_audit"] == "NOT_RECORDED"  # 锁仍被占用，失败审计也写不进去
        prop = mem.repo.get_proposal(pid)
        assert prop["status"] == "PENDING" and prop["idempotency_key"] == ""
        assert _count(mem.db, "knowledge_nodes") == 0
        assert [e.event_type for e in _events(mem, pid)] == ["PROPOSAL_CREATED"]
    finally:
        raw.execute("ROLLBACK")
        raw.close()

    retry = mem.structure.apply_proposal_once(pid, "user:alice", "busy-key")
    assert retry["status"] == "APPLIED" and retry["replayed"] is False
    assert retry["idempotency_key"] == "busy-key"


# ---------------- 8. SQLite trace 单事务审计 ----------------
def test_apply_single_begin_immediate_and_commit_without_ddl_or_pragma(mem, ev, monkeypatch):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    trace: list[str] = []
    original = mem.db._connect_raw

    def traced(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(mem.db, "_connect_raw", traced)
    res = mem.structure.apply_proposal_once(pid, "user:alice", "trace-key")
    assert res["status"] == "APPLIED"
    upper = [s.strip().upper() for s in trace]
    assert sum(s.startswith("BEGIN IMMEDIATE") for s in upper) == 1
    assert sum(s.startswith("BEGIN") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 1
    assert sum(s.startswith("ROLLBACK") for s in upper) == 0
    assert not any("EXECUTESCRIPT" in s or "CREATE TABLE" in s or "ALTER TABLE" in s
                   or "PRAGMA" in s for s in upper)
    begin_i = next(i for i, s in enumerate(upper) if s.startswith("BEGIN IMMEDIATE"))
    commit_i = next(i for i, s in enumerate(upper) if s.startswith("COMMIT"))
    insert_node_i = next(i for i, s in enumerate(upper) if "INSERT INTO KNOWLEDGE_NODES" in s)
    insert_event_i = next(i for i, s in enumerate(upper) if "PROPOSAL_APPLIED" in s)
    update_prop_i = next(i for i, s in enumerate(upper) if s.startswith("UPDATE KNOWLEDGE_PROPOSALS"))
    assert begin_i < insert_node_i < insert_event_i < update_prop_i < commit_i


# ---------------- 9. 旧 apply_structure 兼容与统一引擎 ----------------
def test_legacy_apply_preserves_old_shapes_uses_unified_engine_and_rejects_second_call(mem, ev):
    n1, n2 = _make_two_nodes(mem, ev)
    p_node = _make_proposal(mem, "CREATE_NODE", {
        **GOOD, "title": "旧入口创建", "content": "旧入口创建的内容", "evidence_ids": [ev.id]})
    r_node = mem.structure.apply_structure(p_node, actor="system")
    assert set(r_node) == {"proposal_id", "status", "node_id", "node_status", "validation"}
    assert r_node["status"] == "APPLIED" and r_node["node_status"] == "VALIDATED"
    prop = mem.repo.get_proposal(p_node)
    assert prop["decision"] == "APPROVED" and prop["decided_by"] == "system"
    assert prop["idempotency_key"] == f"legacy:{p_node}"
    assert prop["execution_id"] == f"legacy:{p_node}"
    assert prop["request_fingerprint"] != "" and json.loads(prop["result_json"])["legacy"] is True
    evt = _events(mem, p_node)[-1]
    assert evt.event_type == "PROPOSAL_APPLIED" and evt.actor == "system"
    assert evt.payload["legacy"] is True and evt.payload["action"] == "APPROVE"
    assert evt.payload["decision"] == "APPROVED" and evt.payload["entity_effect"] == "COMMITTED"

    before = _snapshot(mem.db)
    with pytest.raises(ProposalError):
        mem.structure.apply_structure(p_node, actor="system")
    assert _snapshot(mem.db) == before  # 第二次调用零写入
    with pytest.raises(ProposalAlreadyDecided):
        mem.structure.apply_proposal_once(p_node, "user:alice", "new-key-after-legacy")
    assert _snapshot(mem.db) == before  # 新入口不能绕过旧终态

    p_rev = _make_proposal(mem, "REVISE_NODE", {
        "node_id": n1.id, "changes": {"title": ""}, "reason": "旧入口校验拒绝"})
    r_rev = mem.structure.apply_structure(p_rev, actor="system")
    assert set(r_rev) == {"proposal_id", "status", "node_id", "validation"}
    assert r_rev["status"] == "REJECTED"
    rev_evt = _events(mem, p_rev)[-1]
    assert rev_evt.event_type == "PROPOSAL_REJECTED"
    assert rev_evt.payload["legacy"] is True and rev_evt.payload["decision"] == "REJECT"
    assert rev_evt.payload["entity_effect"] == "NONE"
    assert mem.repo.get_proposal(p_rev)["decision"] == "REJECTED"

    p_rel = _make_proposal(mem, "CREATE_RELATION", {
        "source_id": n1.id, "target_id": n2.id, "relation_type": "RELATED_TO",
        "confidence": 0.9, "evidence_ids": [ev.id]})
    r_rel = mem.structure.apply_structure(p_rel, actor="system")
    assert set(r_rel) == {"proposal_id", "status", "relation_id", "relation_status", "validation"}
    assert r_rel["status"] == "APPLIED" and r_rel["relation_status"] == "ACTIVE"


def test_legacy_failure_rolls_back_without_failure_event_and_can_retry(mem, ev):
    pid = _make_proposal(mem, "CREATE_NODE", {
        **GOOD, "title": "旧入口失败", "content": "旧入口失败内容", "evidence_ids": [ev.id]})
    before = _snapshot(mem.db)
    _trigger(mem.db, "trg_legacy_fail",
             "BEFORE INSERT ON knowledge_nodes BEGIN SELECT RAISE(ABORT, 'injected legacy'); END")
    with pytest.raises(sqlite3.IntegrityError):
        mem.structure.apply_structure(pid)
    # 旧入口失败保持原异常传播，且不追加 PROPOSAL_APPLY_FAILED，全表快照完全一致。
    assert _snapshot(mem.db) == before
    _drop_trigger(mem.db, "trg_legacy_fail")
    res = mem.structure.apply_structure(pid)
    assert res["status"] == "APPLIED"
    assert [e.event_type for e in _events(mem, pid)] == ["PROPOSAL_CREATED", "PROPOSAL_APPLIED"]


# ---------------- 10. 历史提议兼容与条件更新 ----------------
def test_historical_pending_and_applied_proposals_compat(mem, ev):
    n = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id])
    # 历史旧 PENDING：无 PROPOSAL_CREATED、无 base_version；新原子路径可处理。
    mem.repo.insert_proposal("prop_hist_pending", "REVISE_NODE", {
        "node_id": n.id, "changes": {"confidence": 0.91}, "reason": "历史待处理"},
        "model:old", "PENDING")
    res = mem.structure.apply_proposal_once("prop_hist_pending", "user:alice", "hist-key")
    assert res["status"] == "APPLIED" and res["version"] == 2
    events = _events(mem, "prop_hist_pending")
    assert [e.event_type for e in events] == ["PROPOSAL_APPLIED"]  # 不补造 CREATED
    assert not events[0].payload.get("legacy")

    # 历史旧 APPLIED：无裁决字段、无 APPLIED 事件；新/旧入口都不能重执行或补事件。
    mem.repo.insert_proposal("prop_hist_applied", "CREATE_NODE", {
        **GOOD, "title": "历史已处理", "content": "历史已处理内容", "evidence_ids": [ev.id]},
        "model:old", "PENDING")
    mem.repo.set_proposal_status("prop_hist_applied", "APPLIED")
    snapshot = _snapshot(mem.db)
    with pytest.raises(ProposalAlreadyDecided) as ei:
        mem.structure.apply_proposal_once("prop_hist_applied", "user:alice", "hist-new-key")
    assert ei.value.status == "APPLIED"
    assert _snapshot(mem.db) == snapshot
    with pytest.raises(ProposalError):
        mem.structure.apply_structure("prop_hist_applied")
    assert _snapshot(mem.db) == snapshot
    assert _events(mem, "prop_hist_applied") == []


def test_conditional_proposal_terminal_update_enforces_rowcount_one(mem, ev):
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    mem.repo.set_proposal_status(pid, "APPLIED")
    before = _snapshot(mem.db)
    with pytest.raises(ProposalStateConflict):
        mem.repo.set_proposal_status(pid, "REJECTED")
    assert _snapshot(mem.db) == before
    with pytest.raises(ProposalStateConflict):
        with mem.db.write_unit() as unit:
            mem.repo.mark_proposal_terminal(
                unit.conn, pid, expected_status="PENDING", status="REJECTED",
                decision="REJECTED", decided_by="user:alice", decided_at=utc_now(),
                execution_id="exec_x", idempotency_key="x",
                request_fingerprint="fp", result_json="{}",
            )
    assert _snapshot(mem.db) == before
    # 正常条件更新（PENDING -> APPLIED）仍可成功。
    pid2 = _make_proposal(mem, "CREATE_NODE", {
        **GOOD, "title": "条件更新成功", "content": "条件更新成功内容", "evidence_ids": [ev.id]})
    with mem.db.write_unit() as unit:
        mem.repo.mark_proposal_terminal(
            unit.conn, pid2, expected_status="PENDING", status="APPLIED",
            decision="APPROVED", decided_by="user:alice", decided_at=utc_now(),
            execution_id="exec_ok", idempotency_key="k-cond",
            request_fingerprint="fp-cond", result_json='{"status":"APPLIED"}',
        )
    p2 = mem.repo.get_proposal(pid2)
    assert p2["status"] == "APPLIED" and p2["idempotency_key"] == "k-cond"
    assert p2["result_json"] == '{"status":"APPLIED"}'
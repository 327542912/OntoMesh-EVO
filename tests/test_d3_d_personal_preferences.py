"""M6-D3 第三批 D2-D：个人偏好审批、查询与冲突（D1–D10；仅临时库）。"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from audit.audit_port import AuditSource, parse_event_id
from cognitive.audit_query_adapter import AuditQueryAdapter
from cognitive.preference_service import (
    PreferenceError, PreferenceReadOnlyError, PreferenceService, PreferenceValidationError,
)
from cognitive.service import OntoMeshMemory
from cognitive.structure_manager import (
    ApproverNotAuthorized, IdempotencyKeyConflict, ProposalAlreadyDecided,
)
from core.config import Config
from memory.database import SCHEMA_VERSION, Database
from memory.repository import utc_now
from tests.d3_b_helpers import REAL_DB, REAL_DB_SHA256, sha256_file

SNAPSHOT_TABLES = (
    "evidence", "knowledge_nodes", "knowledge_node_revisions", "knowledge_relations",
    "knowledge_events", "knowledge_proposals", "validation_records",
)


def _snapshot(db: Database) -> dict[str, list[tuple]]:
    with db.cursor() as conn:
        return {
            t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()]
            for t in SNAPSHOT_TABLES
        }


def _count(db: Database, table: str) -> int:
    with db.cursor() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _evidence(mem: OntoMeshMemory, text: str = "我偏好深色主题", ref: str = "msg:1") -> str:
    ev = mem.nodes.add_evidence("USER_STATEMENT", ref, excerpt=text, license="owner-provided")
    return ev.id


def _add_pref(
    mem: OntoMeshMemory,
    ev_id: str,
    *,
    key: str = "ui.theme",
    value="dark",
    priority: int = 50,
    confidence: float = 0.8,
    proposed_by: str = "user:alice",
    approve: bool = True,
    idem: str | None = None,
    approver: str = "user:alice",
) -> tuple[str, dict | None]:
    pid = mem.preferences.propose_preference(
        key, value, [ev_id], proposed_by=proposed_by, priority=priority, confidence=confidence,
    )
    if not approve:
        return pid, None
    res = mem.preferences.approve_preference_proposal(
        pid, approver, idem or f"approve-{pid}",
    )
    return pid, res


@pytest.fixture
def mem(tmp_path):
    m = OntoMeshMemory(Config(db_path=tmp_path / "pref.db"))
    yield m


# ---------------- D1 提议阶段不可见 ----------------
def test_d1_pending_preference_proposal_not_visible_and_no_node_created(mem):
    ev_id = _evidence(mem)
    before_nodes = _count(mem.db, "knowledge_nodes")
    pid = mem.preferences.propose_preference(
        "ui.theme", {"mode": "dark", "contrast": "high"}, [ev_id], proposed_by="user:alice", priority=80,
    )
    assert _count(mem.db, "knowledge_nodes") == before_nodes
    prop = mem.repo.get_proposal(pid)
    assert prop["status"] == "PENDING" and prop["kind"] == "CREATE_NODE"
    payload = prop["payload"]
    assert payload["node_type"] == "PREFERENCE"
    assert payload["meta"]["preference"] == {
        "key": "ui.theme", "value": {"mode": "dark", "contrast": "high"},
        "scope": "global", "priority": 80, "schema_version": 1,
    }
    res = mem.preferences.get_current_preference("ui.theme")
    assert res.state == "NOT_ADMITTED" and res.value is None and not res.resolved
    assert res.reason == "pending_proposal" and res.pending_proposal_ids == (pid,)
    assert res.candidates == ()
    assert mem.preferences.list_preferences() == []
    pending = mem.preferences.list_preference_proposals()
    assert [p.proposal_id for p in pending] == [pid]
    assert pending[0].key == "ui.theme" and pending[0].value == {"mode": "dark", "contrast": "high"}
    events = [e.event_type for e in mem.repo.list_events(target_id=pid)]
    assert events == ["PROPOSAL_CREATED"]


# ---------------- D2 显式审批后生效 ----------------
def test_d2_human_approval_makes_preference_current_with_evidence_and_audit(mem):
    ev_id = _evidence(mem, "我喜欢的主题是深色")
    pid, res = _add_pref(mem, ev_id, key="ui.theme", value="dark", priority=70)
    assert res["status"] == "APPLIED" and res["node_status"] == "VALIDATED"
    assert res["admitted"] is True and res["validation_passed"] is True
    assert res["preference_key"] == "ui.theme" and res["preference_value"] == "dark"
    node_id = res["node_id"]
    cur = mem.preferences.get_current_preference("ui.theme")
    assert cur.state == "RESOLVED" and cur.resolved is True
    assert cur.value == "dark" and cur.node_id == node_id and cur.version == 1
    assert cur.priority == 70
    assert len(cur.evidence) == 1 and cur.evidence[0].evidence_id == ev_id
    assert cur.evidence[0].source_type == "USER_STATEMENT" and cur.evidence[0].missing is False
    assert cur.duplicate_node_ids == ()
    view = mem.preferences.list_preferences()
    assert len(view) == 1 and view[0].key == "ui.theme" and view[0].value == "dark"
    node = mem.repo.get_node(node_id)
    assert node.node_type == "PREFERENCE" and node.status == "VALIDATED"
    assert node.meta["preference"]["key"] == "ui.theme"
    assert node.meta["proposal_id"] == pid
    events = {e.event_type: e for e in mem.repo.list_events(target_id=pid)}
    assert {"PROPOSAL_CREATED", "PROPOSAL_APPLIED"} <= set(events)
    applied = events["PROPOSAL_APPLIED"].payload
    assert applied["approver"] == "user:alice" and applied["decided_at"]
    assert applied["decision"] == "APPROVED" and applied["validation_passed"] is True
    assert applied["result"]["node_id"] == node_id and applied["result"]["node_status"] == "VALIDATED"


# ---------------- D3 无证据/低置信/校验失败不晋级 ----------------
def test_d3_low_confidence_stays_candidate_and_invalid_inputs_zero_write(mem):
    ev_id = _evidence(mem)
    # 低置信：可形成提议并审批，但只保留 CANDIDATE，不可作为当前偏好。
    pid, res = _add_pref(mem, ev_id, key="ui.theme", value="dark", confidence=0.2)
    assert res["status"] == "APPLIED" and res["node_status"] == "CANDIDATE"
    assert res["admitted"] is False and res["validation_passed"] is False
    reasons = {i["code"] for i in res["validation"]["issues"]}
    assert "confidence_below_threshold" in reasons
    cur = mem.preferences.get_current_preference("ui.theme")
    assert cur.state == "NOT_ADMITTED" and cur.value is None
    assert cur.candidates and cur.candidates[0].status == "CANDIDATE"
    assert mem.preferences.list_preferences() == []

    before = _snapshot(mem.db)
    bad_cases = [
        # (kwargs, expected_reason)
        (dict(key="ui.theme", value="light", evidence_ids=[]), "empty_evidence"),
        (dict(key="ui.theme", value="light", evidence_ids=["ev_missing"]), "unknown_evidence"),
        (dict(key="Ui.Theme", value="light", evidence_ids=[ev_id]), "invalid_key"),
        (dict(key="ui..theme", value="light", evidence_ids=[ev_id]), "invalid_key"),
        (dict(key="system.theme", value="light", evidence_ids=[ev_id]), "invalid_key"),
        (dict(key="a" * 65, value="light", evidence_ids=[ev_id]), "invalid_key"),
        (dict(key="ui.theme", value=float("nan"), evidence_ids=[ev_id]), "invalid_value"),
        (dict(key="ui.theme", value=float("inf"), evidence_ids=[ev_id]), "invalid_value"),
        (dict(key="ui.theme", value=None, evidence_ids=[ev_id]), "invalid_value"),
        (dict(key="ui.theme", value=(1, 2), evidence_ids=[ev_id]), "invalid_value"),
        (dict(key="ui.theme", value="light", evidence_ids=[ev_id], priority=101), "invalid_priority"),
        (dict(key="ui.theme", value="light", evidence_ids=[ev_id], priority=True), "invalid_priority"),
        (dict(key="ui.theme", value="light", evidence_ids=[ev_id], scope="device"), "invalid_scope"),
    ]
    for kwargs, reason in bad_cases:
        kwargs = dict(kwargs)
        ev_ids = kwargs.pop("evidence_ids")
        key = kwargs.pop("key"); value = kwargs.pop("value")
        with pytest.raises(PreferenceValidationError) as ei:
            mem.preferences.propose_preference(key, value, ev_ids, proposed_by="user:alice", **kwargs)
        assert ei.value.code == "PREFERENCE_VALIDATION_ERROR"
        assert ei.value.reason == reason
    assert _snapshot(mem.db) == before  # 所有非法输入零写入


# ---------------- D4 修订与历史 ----------------
def test_d4_revision_history_revalidation_and_idempotent_replay(mem):
    ev1 = _evidence(mem, "喜欢深色", "msg:1")
    ev2 = _evidence(mem, "改成浅色", "msg:2")
    _pid, res = _add_pref(mem, ev1, key="ui.theme", value="dark")
    node_id = res["node_id"]
    rev_pid = mem.preferences.propose_preference_revision(
        "ui.theme", "light", [ev2], proposed_by="model:evo-test", reason="用户改口",
    )
    rp = mem.repo.get_proposal(rev_pid)
    assert rp["kind"] == "REVISE_NODE" and rp["payload"]["node_id"] == node_id
    assert rp["payload"]["base_version"] == 1
    assert mem.preferences.get_current_preference("ui.theme").value == "dark"  # 审批前旧值仍当前

    approved = mem.preferences.approve_preference_proposal(rev_pid, "user:alice", "rev-1")
    assert approved["status"] == "APPLIED" and approved["version"] == 2
    assert approved["node_status"] == "REVISED" and approved["admitted"] is False
    # v1 与 v2 都不在当前准入里；v1 只能由 revision history 追溯
    cur = mem.preferences.get_current_preference("ui.theme")
    assert cur.state == "NOT_ADMITTED" and cur.value is None
    assert mem.preferences.list_preferences() == []
    hist = mem.preferences.list_preferences(include_history=True)
    assert len(hist) == 1 and hist[0].value == "light" and hist[0].status == "REVISED"
    revs = mem.repo.list_revisions(node_id)
    assert len(revs) == 1 and revs[0]["version"] == 1
    assert revs[0]["snapshot"]["meta"]["preference"]["value"] == "dark"
    assert revs[0]["snapshot"]["content"] == "ui.theme = \"dark\""

    # 未重新校验前不能再次修订（不是准入状态）
    with pytest.raises(PreferenceError) as ei:
        mem.preferences.propose_preference_revision("ui.theme", "blue", [ev2], "user:alice", "再次修订")
    assert ei.value.code == "PREFERENCE_NOT_ADMITTED"

    report = mem.preferences.validate_preference(node_id, actor="user:alice")
    assert report.passed is True
    after = mem.preferences.get_current_preference("ui.theme")
    assert after.state == "RESOLVED" and after.value == "light" and after.version == 2
    assert {e.evidence_id for e in after.evidence} == {ev1, ev2}

    # 同值修订拒绝；审批重放零重复修订
    with pytest.raises(PreferenceValidationError) as ei:
        mem.preferences.propose_preference_revision("ui.theme", "light", [ev2], "user:alice", "无变化")
    assert ei.value.reason == "preference_no_change"
    revs_before = len(mem.repo.list_revisions(node_id))
    node_count = _count(mem.db, "knowledge_nodes")
    replay = mem.preferences.approve_preference_proposal(rev_pid, "user:alice", "rev-1")
    assert replay["replayed"] is True and replay["version"] == 2
    assert len(mem.repo.list_revisions(node_id)) == revs_before
    assert _count(mem.db, "knowledge_nodes") == node_count


# ---------------- D5 同 key 冲突 ----------------
def test_d5_same_key_different_values_conflict_priority_does_not_arbitrate(mem):
    ev_id = _evidence(mem)
    p_hi, r_hi = _add_pref(mem, ev_id, key="ui.theme", value="dark", priority=95, idem="k-dark")
    p_lo, r_lo = _add_pref(mem, ev_id, key="ui.theme", value="light", priority=5, idem="k-light")
    assert r_hi["node_status"] == r_lo["node_status"] == "VALIDATED"
    before_hash = _snapshot(mem.db)
    cur = mem.preferences.get_current_preference("ui.theme")
    assert cur.state == "CONFLICT" and cur.resolved is False and cur.value is None
    assert cur.reason == "different_values"
    assert {c.value for c in cur.candidates} == {"dark", "light"}
    assert {c.version for c in cur.candidates} == {1}
    assert all(c.evidence and c.evidence[0].evidence_id == ev_id for c in cur.candidates)
    # priority 只在列表中展示排序；绝不裁决冲突
    listed = mem.preferences.list_preferences()
    assert [v.priority for v in listed] == [95, 5]
    assert cur.state == "CONFLICT"
    assert _snapshot(mem.db) == before_hash  # 查询零写入（不调用模型也不写事件）

    # 显式 CONTRADICTS 关系（另一对节点）：双端准入且 ACTIVE → CONFLICT；撤回关系后恢复
    ev2 = _evidence(mem, "其他说明", "msg:2")
    _pid2, r2 = _add_pref(mem, ev2, key="ui.density", value="compact", idem="k-density")
    fact = mem.nodes.create_node(
        node_type="FACT", title="界面密度事实", content="界面密度可选紧凑或宽松",
        confidence=0.85, evidence_ids=[ev2], actor="user:alice",
    )
    rel = mem.relations.add_relation(r2["node_id"], fact.id, "CONTRADICTS", [ev2], actor="user:alice")
    assert rel.status == "ACTIVE"
    conflict_rel = mem.preferences.get_current_preference("ui.density")
    assert conflict_rel.state == "CONFLICT" and conflict_rel.reason == "explicit_contradiction"
    assert conflict_rel.conflicts and conflict_rel.conflicts[0]["relation_id"] == rel.id
    assert conflict_rel.conflicts[0]["other_node_id"] == fact.id
    mem.relations.retract_relation(rel.id, "解除冲突", actor="user:alice")
    restored = mem.preferences.get_current_preference("ui.density")
    assert restored.state == "RESOLVED" and restored.value == "compact"

    # 同 key 冲突解除：废弃其中一个当前节点后恢复单一 RESOLVED
    dep = mem.preferences.deprecate_preference(r_lo["node_id"], "user:alice", "选择深色")
    assert dep["status"] == "DEPRECATED"
    after_dep = mem.preferences.get_current_preference("ui.theme")
    assert after_dep.state == "RESOLVED" and after_dep.value == "dark"


# ---------------- D6 重复值与非法输入 ----------------
def test_d6_duplicate_same_value_rejected_and_legacy_duplicate_marked(mem):
    ev_id = _evidence(mem)
    _pid, _res = _add_pref(mem, ev_id, key="ui.theme", value="dark")
    before = _snapshot(mem.db)
    with pytest.raises(PreferenceValidationError) as ei:
        mem.preferences.propose_preference("ui.theme", "dark", [ev_id], proposed_by="user:alice")
    assert ei.value.reason == "duplicate_preference"
    assert _snapshot(mem.db) == before

    # 同 key 异值可提出（治理冲突），PENDING 不改变当前值
    p2 = mem.preferences.propose_preference("ui.theme", "light", [ev_id], proposed_by="user:alice")
    assert mem.preferences.get_current_preference("ui.theme").state == "RESOLVED"
    assert mem.repo.get_proposal(p2)["status"] == "PENDING"

    # 历史遗留同值双活跃：查询明确返回 duplicate_node_ids，不静默当成唯一真相
    node = mem.repo.find_nodes(node_type="PREFERENCE", status="VALIDATED")[0]
    with mem.db.transaction() as conn:
        meta = dict(node.meta)
        dup_id = "kn_legacydup001"
        conn.execute(
            """INSERT INTO knowledge_nodes (id,node_type,title,content,confidence,status,version,
               lineage_id,evidence_ids,tags,content_hash,meta,created_at,updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (dup_id, node.node_type, node.title, node.content, node.confidence, "VALIDATED", 1,
             dup_id, json.dumps(node.evidence_ids), json.dumps(node.tags), "legacy_dup_hash",
             json.dumps(meta), utc_now(), utc_now()),
        )
    cur = mem.preferences.get_current_preference("ui.theme")
    assert cur.state == "RESOLVED" and cur.value == "dark"
    assert cur.node_id == min(node.id, dup_id)
    assert set(cur.duplicate_node_ids) | {cur.node_id} == {node.id, dup_id}
    # 规范 JSON 键排序后相同值视为同值重复（不同键顺序不产生第二条活跃记录）
    p_norm = mem.preferences.propose_preference("ui.layout", {"b": 1, "a": 2}, [ev_id], "user:alice")
    res_norm = mem.preferences.approve_preference_proposal(p_norm, "user:alice", "norm-1")
    assert res_norm["node_status"] == "VALIDATED"
    with pytest.raises(PreferenceValidationError) as ei:
        mem.preferences.propose_preference("ui.layout", {"a": 2, "b": 1}, [ev_id], "user:alice")
    assert ei.value.reason == "duplicate_preference"
    norm_cur = mem.preferences.get_current_preference("ui.layout")
    assert norm_cur.state == "RESOLVED"
    assert norm_cur.canonical_value == '{"a":2,"b":1}' and norm_cur.value == {"b": 1, "a": 2}


# ---------------- D7 权限边界 ----------------
@pytest.mark.parametrize("bad_approver", ["model:evo-test", "system", "assistant", "user:", "user:a b"])
def test_d7_non_human_approvers_rejected_and_model_can_only_propose(mem, bad_approver):
    ev_id = _evidence(mem)
    pid = mem.preferences.propose_preference(
        "ui.theme", "dark", [ev_id], proposed_by="model:evo-test",
    )
    assert mem.repo.get_proposal(pid)["status"] == "PENDING"
    assert mem.repo.get_proposal(pid)["proposed_by"] == "model:evo-test"
    before = _snapshot(mem.db)
    with pytest.raises(ApproverNotAuthorized):
        mem.preferences.approve_preference_proposal(pid, bad_approver, "bad-k")
    assert _snapshot(mem.db) == before
    assert mem.repo.get_proposal(pid)["status"] == "PENDING"
    assert mem.preferences.get_current_preference("ui.theme").state == "NOT_ADMITTED"


def test_d7_readonly_service_queries_only_and_real_db_untouched(tmp_path, mem):
    ev_id = _evidence(mem)
    _pid, _res = _add_pref(mem, ev_id, key="ui.theme", value="dark")
    path = mem.db.path
    ro_db = Database(path, readonly=True)
    ro = PreferenceService(db=ro_db)
    assert ro.readonly is True
    assert ro.get_current_preference("ui.theme").value == "dark"
    assert len(ro.list_preferences()) == 1
    assert len(ro.list_preference_proposals("APPLIED")) == 1
    before = path.read_bytes()
    with pytest.raises(PreferenceReadOnlyError) as ei:
        ro.propose_preference("ui.theme", "light", [ev_id], "user:alice")
    assert isinstance(ei.value, PermissionError)
    assert ei.value.code == "PREFERENCE_READONLY"
    with pytest.raises(PreferenceReadOnlyError):
        ro.approve_preference_proposal("x", "user:alice", "k")
    with pytest.raises(PreferenceReadOnlyError):
        ro.reject_preference_proposal("x", "user:alice", "no", "k")
    with pytest.raises(PreferenceReadOnlyError):
        ro.propose_preference_revision("ui.theme", "light", [ev_id], "user:alice", "r")
    with pytest.raises(PreferenceReadOnlyError):
        ro.validate_preference("kn_x", "user:alice")
    with pytest.raises(PreferenceReadOnlyError):
        ro.deprecate_preference("kn_x", "user:alice", "r")
    assert path.read_bytes() == before

    # 真实研究库只读查询零写入、哈希不变、schema 仍 v7
    real_before = sha256_file(REAL_DB)
    assert real_before == REAL_DB_SHA256
    real_db = Database(REAL_DB, readonly=True)
    real_ro = PreferenceService(db=real_db)
    assert real_ro.get_current_preference("ui.theme").state in {"NOT_FOUND", "NOT_ADMITTED", "CONFLICT", "RESOLVED"}
    real_ro.list_preferences()
    real_ro.list_preference_proposals(None)
    assert real_db.schema_version() == 7
    assert sha256_file(REAL_DB) == REAL_DB_SHA256
    assert not REAL_DB.with_name(REAL_DB.name + "-wal").exists()
    assert not REAL_DB.with_name(REAL_DB.name + "-shm").exists()


# ---------------- D8 审计可追溯 ----------------
def test_d8_audit_query_shows_proposal_and_node_trail(mem):
    ev_id = _evidence(mem)
    pid, res = _add_pref(mem, ev_id, key="ui.theme", value="dark", idem="audit-1")
    node_id = res["node_id"]
    aq = AuditQueryAdapter(mem.db)
    prop_res = aq.list_by_target("proposal", pid)
    prop_types = [e.event_type for e in prop_res.events]
    assert "PROPOSAL_CREATED" in prop_types and "PROPOSAL_APPLIED" in prop_types
    applied = [e for e in prop_res.events if e.event_type == "PROPOSAL_APPLIED"][0]
    assert applied.source == AuditSource.KNOWLEDGE and applied.actor == "user:alice"
    assert applied.details["approver"] == "user:alice"
    assert applied.details["decided_at"]
    assert applied.details["decision"] == "APPROVED" and applied.details["validation_passed"] is True
    node_res = aq.list_by_target("node", node_id)
    assert "NODE_CREATED" in [e.event_type for e in node_res.events]

    # 拒绝路径：PROPOSAL_REJECTED 含 approver/time/reason，零节点变更
    ev2 = _evidence(mem, "另一个偏好", "msg:2")
    pid2 = mem.preferences.propose_preference("work.week_start", "monday", [ev2], "user:alice")
    nodes_before = _count(mem.db, "knowledge_nodes")
    rej = mem.preferences.reject_preference_proposal(pid2, "user:alice", "暂不需要", "reject-1")
    assert rej["status"] == "REJECTED" and rej["decision"] == "REJECTED"
    assert _count(mem.db, "knowledge_nodes") == nodes_before
    events = [e for e in aq.list_by_target("proposal", pid2).events if e.event_type == "PROPOSAL_REJECTED"]
    assert len(events) == 1
    assert events[0].actor == "user:alice" and events[0].details["reason"] == "暂不需要"
    assert events[0].details["approver"] == "user:alice" and events[0].details["decided_at"]
    assert events[0].details["decision"] == "REJECT"
    assert mem.preferences.get_current_preference("work.week_start").state in {"NOT_FOUND", "NOT_ADMITTED"}
    # 不新增 A4 来源：所有生成事件均可解析为 KNOWLEDGE
    all_events = aq.list_events(__import__("audit.audit_port", fromlist=["AuditQueryRequest"]).AuditQueryRequest(limit=200))
    assert all(parse_event_id(e.event_id)[0] == AuditSource.KNOWLEDGE for e in all_events.events if e.event_id)


# ---------------- D9 故障注入与提交后一致可查 ----------------
@pytest.mark.parametrize("case_id,expected_stage", [
    ("entity", "entity_write"),
    ("validation", "entity_write"),
    ("event", "proposal_event"),
    ("terminal", "proposal_terminal_update"),
])
def test_d9_failure_injection_rolls_back_and_retry_succeeds(mem, case_id, expected_stage):
    ev_id = _evidence(mem)
    pid = mem.preferences.propose_preference("ui.theme", "dark", [ev_id], "user:alice")
    if case_id == "entity":
        ddl = "BEFORE INSERT ON knowledge_nodes BEGIN SELECT RAISE(ABORT, 'injected node'); END"
    elif case_id == "validation":
        ddl = "BEFORE INSERT ON validation_records BEGIN SELECT RAISE(ABORT, 'injected validation'); END"
    elif case_id == "event":
        ddl = ("BEFORE INSERT ON knowledge_events WHEN NEW.event_type='PROPOSAL_APPLIED' "
               "BEGIN SELECT RAISE(ABORT, 'injected event'); END")
    else:
        ddl = ("BEFORE UPDATE ON knowledge_proposals WHEN NEW.status <> OLD.status "
               "BEGIN SELECT RAISE(ABORT, 'injected terminal'); END")
    before = _snapshot(mem.db)
    with mem.db.transaction() as conn:
        conn.execute(f"CREATE TRIGGER trg_inject_pref {ddl}")
    res = mem.preferences.approve_preference_proposal(pid, "user:alice", "retry-pref")
    assert res["status"] == "FAILED" and res["state_unchanged"] is True
    assert res["failure_stage"] == expected_stage and res["replayed"] is False
    assert res["failure_audit"] == "RECORDED"
    business_before = {k: v for k, v in before.items() if k != "knowledge_events"}
    after = _snapshot(mem.db)
    assert {k: v for k, v in after.items() if k != "knowledge_events"} == business_before
    assert mem.repo.get_proposal(pid)["status"] == "PENDING"
    cur = mem.preferences.get_current_preference("ui.theme")
    assert cur.state == "NOT_ADMITTED" and cur.value is None
    assert [e.event_type for e in mem.repo.list_events(target_id=pid)] == [
        "PROPOSAL_CREATED", "PROPOSAL_APPLY_FAILED"]
    with mem.db.transaction() as conn:
        conn.execute("DROP TRIGGER trg_inject_pref")
    retry = mem.preferences.approve_preference_proposal(pid, "user:alice", "retry-pref")
    assert retry["status"] == "APPLIED" and retry["replayed"] is False
    assert mem.preferences.get_current_preference("ui.theme").value == "dark"


def test_d9_revision_fault_rollback_and_post_commit_reopen_consistent(tmp_path):
    path = tmp_path / "pref_crash.db"
    mem = OntoMeshMemory(Config(db_path=path))
    ev1 = _evidence(mem, "深色", "msg:1")
    ev2 = _evidence(mem, "浅色", "msg:2")
    _p, r = _add_pref(mem, ev1, value="dark")
    node_id = r["node_id"]
    rev_pid = mem.preferences.propose_preference_revision("ui.theme", "light", [ev2], "user:alice", "改浅色")
    before = _snapshot(mem.db)
    with mem.db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER trg_inject_rev BEFORE INSERT ON knowledge_node_revisions "
            "BEGIN SELECT RAISE(ABORT, 'injected revision'); END"
        )
    failed = mem.preferences.approve_preference_proposal(rev_pid, "user:alice", "rev-fail")
    assert failed["status"] == "FAILED" and failed["state_unchanged"] is True
    assert {k: v for k, v in _snapshot(mem.db).items() if k != "knowledge_events"} == \
        {k: v for k, v in before.items() if k != "knowledge_events"}
    # 旧 v1 仍为当前（修订事务全回滚）
    cur = mem.preferences.get_current_preference("ui.theme")
    assert cur.state == "RESOLVED" and cur.value == "dark" and cur.version == 1
    with mem.db.transaction() as conn:
        conn.execute("DROP TRIGGER trg_inject_rev")
    ok = mem.preferences.approve_preference_proposal(rev_pid, "user:alice", "rev-ok")
    assert ok["status"] == "APPLIED" and ok["version"] == 2

    # 提交后模拟进程崩溃退出：新进程/新实例读回一致状态
    script = f"""
import os, sys
sys.path.insert(0, {str(Path.cwd())!r})
from cognitive.service import OntoMeshMemory
from core.config import Config
m = OntoMeshMemory(Config(db_path={str(path)!r}))
assert m.preferences.get_current_preference("ui.theme").state == "NOT_ADMITTED"
os._exit(0)
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    reopened = OntoMeshMemory(Config(db_path=path))
    cur2 = reopened.preferences.get_current_preference("ui.theme")
    assert cur2.state == "NOT_ADMITTED" and cur2.value is None
    assert reopened.repo.get_node(node_id).version == 2
    assert len(reopened.repo.list_revisions(node_id)) == 1
    assert reopened.repo.get_proposal(rev_pid)["status"] == "APPLIED"


# ---------------- D10 重复与并发 ----------------
def test_d10_idempotent_replay_terminal_reject_and_key_conflicts(mem):
    ev_id = _evidence(mem)
    pid = mem.preferences.propose_preference("ui.theme", "dark", [ev_id], "user:alice")
    first = mem.preferences.approve_preference_proposal(pid, "user:alice", "idem-1")
    nodes = _count(mem.db, "knowledge_nodes")
    events = _count(mem.db, "knowledge_events")
    snapshot = _snapshot(mem.db)
    replay = mem.preferences.approve_preference_proposal(pid, "user:alice", "idem-1")
    assert replay["replayed"] is True and replay["node_id"] == first["node_id"]
    assert _snapshot(mem.db) == snapshot and _count(mem.db, "knowledge_nodes") == nodes
    with pytest.raises(ProposalAlreadyDecided):
        mem.preferences.approve_preference_proposal(pid, "user:alice", "idem-2")
    assert _count(mem.db, "knowledge_nodes") == nodes and _count(mem.db, "knowledge_events") == events
    # 同一幂等 key 复用于另一偏好提议（不同 proposal id）被拒绝
    pid2 = mem.preferences.propose_preference("ui.density", "compact", [ev_id], "user:alice")
    with pytest.raises(IdempotencyKeyConflict):
        mem.preferences.approve_preference_proposal(pid2, "user:alice", "idem-1")
    assert mem.repo.get_proposal(pid2)["status"] == "PENDING"


def test_d10_concurrent_same_proposal_only_one_applies_and_conflicts_remain_conflict(tmp_path):
    path = tmp_path / "pref_conc.db"
    setup = OntoMeshMemory(Config(db_path=path))
    ev_id = _evidence(setup)
    pid = setup.preferences.propose_preference("ui.theme", "dark", [ev_id], "user:alice")
    barrier = threading.Barrier(2)

    def approve_once(key: str):
        m = OntoMeshMemory(Config(db_path=path), init_schema=False)
        barrier.wait(timeout=5)
        try:
            return ("ok", m.preferences.approve_preference_proposal(pid, "user:alice", key))
        except Exception as exc:  # noqa: BLE001
            return ("err", exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(approve_once, ["conc-a", "conc-b"]))
    oks = [r for tag, r in results if tag == "ok"]
    errs = [r for tag, r in results if tag == "err"]
    assert len(oks) == 1 and oks[0]["status"] == "APPLIED"
    assert len(errs) == 1 and isinstance(errs[0], ProposalAlreadyDecided)
    assert _count(setup.db, "knowledge_nodes") == 1
    assert setup.repo.get_proposal(pid)["status"] == "APPLIED"

    # 并发批准同 key 异值两个提议：两个都成功但绝不产生“单一当前值”，查询必为 CONFLICT
    p_dark = setup.preferences.propose_preference("work.week_start", "monday", [ev_id], "user:alice", priority=90)
    p_sun = setup.preferences.propose_preference("work.week_start", "sunday", [ev_id], "user:alice", priority=10)
    barrier2 = threading.Barrier(2)

    def approve_pair(item):
        p, key = item
        m = OntoMeshMemory(Config(db_path=path), init_schema=False)
        barrier2.wait(timeout=5)
        return m.preferences.approve_preference_proposal(p, "user:alice", key)

    with ThreadPoolExecutor(max_workers=2) as pool:
        pair_res = list(pool.map(approve_pair, [(p_dark, "week-dark"), (p_sun, "week-sun")]))
    assert all(r["status"] == "APPLIED" for r in pair_res)
    cur = setup.preferences.get_current_preference("work.week_start")
    assert cur.state == "CONFLICT" and cur.value is None
    assert {c.value for c in cur.candidates} == {"monday", "sunday"}
    assert {c.priority for c in cur.candidates} == {90, 10}
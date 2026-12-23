"""M6-D3-F1：只读 RecoveryInspector 测试（F1-T01–T15）。

每个测试都只操作 tmp_path 临时数据库；T14 另含真实研究库只读回归（不改写）。
重点验证：
- SQL trace 只包含只读语句 + BEGIN/ROLLBACK；
- 检查前后数据库业务行/文件哈希不变（外部并发写单独归因）；
- 错配/孤立证据不被判成功，不可观测历史不被降级为 CLEAN；
- raw_evidence_refs 可定位原始行与字段哈希；
- 同一快照、同一参数报告确定性；建议全部 automatic=false/executed_by_inspector=false。
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cognitive.recovery_inspector import (
    RecoveryInspector,
    RecoveryTargetNotFoundError,
    RecoveryValidationError,
    UnsupportedRecoveryScopeError,
)
from cognitive.service import OntoMeshMemory
from cognitive.tool_execution import AuthorizedToolExecutor
from cognitive.tool_authorization import ToolAuthorizationManager
from cognitive.structure_manager import StructureManager
from cognitive.node_manager import NodeManager
from core.config import Config
from memory.database import Database

ROOT = Path(__file__).resolve().parent.parent
REAL_DB = ROOT / "data" / "ontomesh_evo.db"
NOW = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
T0 = NOW - timedelta(seconds=30)
GOOD = dict(node_type="FACT", title="F1 测试事实", content="用于 F1 RecoveryInspector 测试的事实内容", confidence=0.82)
GOOD2 = dict(node_type="CONCEPT", title="F1 测试概念", content="用于关系测试的第二个合法节点内容", confidence=0.82)
SECRET_REASON = "SECRET_REASON_F1_不得到处泄露"
SECRET_REJECT = "SECRET_REJECT_REASON_F1"


def _new_mem(path: Path) -> OntoMeshMemory:
    return OntoMeshMemory(Config(db_path=path, confidence_threshold=0.60))


def _snapshot_db(db: Database) -> dict[str, list[tuple]]:
    with sqlite3.connect(db.path) as conn:
        conn.row_factory = sqlite3.Row
        tables = [r["name"] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()]
        return {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()]
                for t in tables}


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trace_inspect(inspector: RecoveryInspector, monkeypatch, *, scope="all", now=NOW):
    trace: list[str] = []
    checks: list[bool] = []
    original = inspector._read_db._connect_raw

    def traced(isolation_level=""):
        checks.append(inspector._read_db.readonly is True)
        conn = original(isolation_level)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(inspector._read_db, "_connect_raw", traced)
    report = inspector.inspect(scope=scope, now=now)
    return report, trace, checks


def _assert_readonly_trace(trace: list[str]) -> None:
    assert trace, "只读检查应留下 SQL trace"
    forbidden = re.compile(r"\b(INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|ATTACH|DETACH|REPLACE|VACUUM|REINDEX|COMMIT)\b")
    allowed_pragmas = ("PRAGMA DATA_VERSION", "PRAGMA USER_VERSION", "PRAGMA TABLE_INFO")
    assert any("BEGIN" in line.upper() for line in trace)
    assert any("ROLLBACK" in line.upper() for line in trace)
    for line in trace:
        upper = line.strip().upper()
        assert not forbidden.search(upper), f"只读检查出现写语句 trace: {line!r}"
        if upper.startswith("PRAGMA"):
            assert any(upper.startswith(p) for p in allowed_pragmas), f"非允许 PRAGMA: {line!r}"


def _setup_evidence(mem: OntoMeshMemory):
    return mem.nodes.add_evidence("EXPERIMENT_LOG", "f1/log.txt", excerpt="证据摘录", license="internal")


def _setup_node(mem: OntoMeshMemory, *, title="F1 待检查节点"):
    ev = _setup_evidence(mem)
    node = mem.nodes.create_node("FACT", title, "节点正文", 0.8, [ev.id], actor="user:alice")
    return ev, node


def _make_proposal(mem: OntoMeshMemory, kind: str, payload: dict, by="model:evo-f1"):
    return mem.structure.propose_structure(kind, payload, by)


def _issue(mem: OntoMeshMemory, node, *, reason=SECRET_REASON, issued_by="user:alice",
           now=T0, ttl_seconds=300):
    return mem.tool_execution.issue_authorization(
        tool_name="deprecate_node", args={"node_id": node.id, "reason": reason},
        issued_by=issued_by, ttl_seconds=ttl_seconds, now=now,
    )


def _exec(mem: OntoMeshMemory, nonce: str, node, *, reason=SECRET_REASON,
          execution_id="exec-f1-1", executor="assistant", now=T0 + timedelta(seconds=1)):
    return mem.tool_execution.execute_authorized(
        nonce, tool_name="deprecate_node", args={"node_id": node.id, "reason": reason},
        execution_id=execution_id, executor=executor, now=now,
    )


def _trigger(db: Database, name: str, ddl: str) -> None:
    with db.transaction() as conn:
        conn.execute(f"CREATE TRIGGER {name} {ddl}")


def _drop_trigger(db: Database, name: str) -> None:
    with db.transaction() as conn:
        conn.execute(f"DROP TRIGGER IF EXISTS {name}")


def _findings(report, domain=None, classification=None):
    out = list(report.findings)
    if domain is not None:
        out = [f for f in out if f.domain == domain]
    if classification is not None:
        out = [f for f in out if f.classification == classification]
    return out


def _lim_codes(report) -> set[str]:
    return {l.code for l in report.limitations}


# ---------------- T01 ----------------
def test_f1_t01_readonly_trace_connection_and_state_plus_external_concurrency(tmp_path, monkeypatch):
    mem = _new_mem(tmp_path / "t01.db")
    _, node = _setup_node(mem)
    before_rows = _snapshot_db(mem.db)
    before_sha = _file_sha(mem.db.path)
    inspector = RecoveryInspector(mem.db)
    report, trace, checks = _trace_inspect(inspector, monkeypatch, scope="all")
    assert checks and all(checks), "检查必须使用 readonly=True 的 Database"
    assert report.read_only is True
    _assert_readonly_trace(trace)
    assert _snapshot_db(mem.db) == before_rows
    assert _file_sha(mem.db.path) == before_sha
    assert report.source_observation["hash_change_attribution"] == "NO_CHANGE"
    assert report.source_observation["concurrent_write_observed"] is False
    assert report.snapshot_digest and len(report.snapshot_digest) == 64

    # 外部并发写：使用 WAL，让另一独立连接在只读快照期间提交；不得归因为检查器写污染。
    mem2 = _new_mem(tmp_path / "t01_concurrent.db")
    with sqlite3.connect(mem2.db.path) as c:
        c.execute("PRAGMA journal_mode=WAL")
    _, node2 = _setup_node(mem2)
    root_before = _snapshot_db(mem2.db)
    original_digest = RecoveryInspector._compute_snapshot_digest

    def digest_then_external_write(snapshot):
        digest = original_digest(snapshot)
        ext = sqlite3.connect(str(mem2.db.path))
        try:
            ext.execute(
                "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                ("evt_external_f1", "EXTERNAL_MARKER", "user:external", "node", node2.id, "{}", NOW.isoformat()),
            )
            ext.commit()
        finally:
            ext.close()
        return digest

    monkeypatch.setattr(
        RecoveryInspector, "_compute_snapshot_digest", staticmethod(digest_then_external_write)
    )
    inspector2 = RecoveryInspector(mem2.db)
    report2, trace2, checks2 = _trace_inspect(inspector2, monkeypatch, scope="all")
    assert checks2 and all(checks2)
    _assert_readonly_trace(trace2)
    assert report2.source_observation["concurrent_write_observed"] is True
    assert report2.source_observation["hash_change_attribution"] == "EXTERNAL_OR_CONCURRENT_WRITE"
    assert "CONCURRENT_WRITE_OBSERVED" in _lim_codes(report2)
    assert not _findings(report2, classification="AUTHORIZATION_STATE_MISMATCH")
    # 外部写入确实落在检查器之外，且检查器没有回写覆盖它。
    with sqlite3.connect(mem2.db.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM knowledge_events WHERE id='evt_external_f1'").fetchone()[0] == 1
    assert _snapshot_db(mem2.db)["knowledge_nodes"] == root_before["knowledge_nodes"]


# ---------------- T02 ----------------
def test_f1_t02_committed_applied_three_kinds_and_raw_evidence_location(tmp_path):
    mem = _new_mem(tmp_path / "t02.db")
    ev = _setup_evidence(mem)
    p_node = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    r_node = mem.structure.apply_proposal_once(p_node, "user:alice", "f1-create-node")
    node_id = r_node["node_id"]

    p_revise = _make_proposal(mem, "REVISE_NODE", {
        "node_id": node_id, "changes": {"confidence": 0.91}, "reason": "补充证据后调整置信度",
    })
    r_revise = mem.structure.apply_proposal_once(p_revise, "user:alice", "f1-revise-node")

    n2 = mem.nodes.create_node(**GOOD2, evidence_ids=[ev.id], actor="user:alice")
    p_rel = _make_proposal(mem, "CREATE_RELATION", {
        "source_id": node_id, "target_id": n2.id, "relation_type": "RELATED_TO",
        "confidence": 0.88, "evidence_ids": [ev.id],
    })
    r_rel = mem.structure.apply_proposal_once(p_rel, "user:alice", "f1-create-relation")

    report = RecoveryInspector(mem.db).inspect(scope="all", now=NOW)
    assert report.status == "CLEAN_VERIFIED" and report.coverage == "FULL"
    assert report.summary["applied_verified"] == 3
    findings = _findings(report, "proposal", "COMMITTED")
    assert len(findings) == 3
    by_pid = {f.target_id: f for f in findings}
    for pid in (p_node, p_revise, p_rel):
        f = by_pid[pid]
        assert f.severity == "INFO" and f.execution_semantics == "STATE_CHANGED"
        assert f.coverage == "FULL" and f.recommended_action.to_dict() == {
            "action": "NONE", "automatic": False, "executed_by_inspector": False,
        }
    assert by_pid[p_node].evidence_refs["node_id"] == node_id
    assert by_pid[p_revise].evidence_refs["revision_id"] is not None
    assert by_pid[p_revise].evidence_refs["target_version"] == r_revise["version"]
    assert by_pid[p_rel].evidence_refs["relation_id"] == r_rel["relation_id"]

    # raw_evidence_refs 必须能定位原始行与字段 SHA-256。
    with mem.db.cursor() as conn:
        for pid in (p_node, p_revise, p_rel):
            f = by_pid[pid]
            raw_table_fields = {(r["table"], r["field"]) for r in f.raw_evidence_refs}
            assert ("knowledge_proposals", "payload") in raw_table_fields
            assert ("knowledge_events", "payload") in raw_table_fields
            prop_row = conn.execute("SELECT rowid, payload, result_json FROM knowledge_proposals WHERE id=?", (pid,)).fetchone()
            matched = [r for r in f.raw_evidence_refs
                       if r["table"] == "knowledge_proposals" and r["field"] == "payload"]
            assert matched and matched[0]["rowid"] == prop_row["rowid"]
            assert matched[0]["proposal_id"] == pid
            assert matched[0]["value_sha256"] == hashlib.sha256(prop_row["payload"].encode()).hexdigest()
            ev_row = conn.execute(
                "SELECT rowid, payload FROM knowledge_events WHERE target_id=? AND event_type='PROPOSAL_APPLIED'", (pid,)
            ).fetchone()
            ev_ref = [r for r in f.raw_evidence_refs
                      if r["table"] == "knowledge_events" and r["field"] == "payload"]
            assert ev_ref and ev_ref[0]["rowid"] == ev_row["rowid"]
            assert ev_ref[0]["value_sha256"] == hashlib.sha256(ev_row["payload"].encode()).hexdigest()


# ---------------- T03 ----------------
def test_f1_t03_rejected_verified_and_no_entity_side_effect(tmp_path):
    mem = _new_mem(tmp_path / "t03.db")
    ev = _setup_evidence(mem)
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    res = mem.structure.apply_proposal_once(
        pid, "user:alice", "f1-reject", decision="REJECT", reason=SECRET_REJECT
    )
    assert res["status"] == "REJECTED"
    report = RecoveryInspector(mem.db).inspect(scope=f"proposal:{pid}", now=NOW)
    findings = _findings(report, "proposal")
    assert len(findings) == 1
    f = findings[0]
    assert f.classification == "REJECTED_VERIFIED" and f.severity == "INFO"
    assert f.execution_semantics == "NOT_APPLICABLE" and f.coverage == "FULL"
    assert f.recommended_action.to_dict()["action"] == "NONE"
    assert report.summary["rejected_verified"] == 1
    assert report.summary["applied_verified"] == 0
    assert report.status == "CLEAN_VERIFIED"
    with mem.db.cursor() as conn:
        assert conn.execute("SELECT COUNT(*) FROM knowledge_nodes").fetchone()[0] == 0
        events = conn.execute("SELECT event_type,payload FROM knowledge_events WHERE target_id=? ORDER BY rowid", (pid,)).fetchall()
    assert [e["event_type"] for e in events] == ["PROPOSAL_CREATED", "PROPOSAL_REJECTED"]
    assert SECRET_REJECT not in json.dumps(report.to_dict(), ensure_ascii=False)
    assert ("knowledge_proposals", "payload") in {(r["table"], r["field"]) for r in f.raw_evidence_refs}
    assert ("knowledge_events", "payload") in {(r["table"], r["field"]) for r in f.raw_evidence_refs}


# ---------------- T04 ----------------
def test_f1_t04_recorded_apply_failed_then_same_key_retry_keeps_history_compatible(tmp_path):
    mem = _new_mem(tmp_path / "t04.db")
    ev = _setup_evidence(mem)
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    _trigger(mem.db, "trg_f1_fail_insert",
             "BEFORE INSERT ON knowledge_nodes BEGIN SELECT RAISE(ABORT, 'f1 injected'); END")
    failed = mem.structure.apply_proposal_once(pid, "user:alice", "f1-retry-key")
    _drop_trigger(mem.db, "trg_f1_fail_insert")
    assert failed["status"] == "FAILED" and failed["failure_audit"] == "RECORDED"

    report = RecoveryInspector(mem.db).inspect(scope=f"proposal:{pid}", now=NOW)
    f = _findings(report, "proposal")[0]
    assert f.classification == "APPLY_FAILED_NO_CHANGE" and f.severity == "INFO"
    assert f.coverage == "FULL" and f.execution_semantics == "NOT_APPLICABLE"
    assert f.failure_evidence["level"] == "RECORDED_COMPLETE"
    assert f.failure_evidence["state_unchanged"] is True
    assert f.recommended_action.to_dict() == {
        "action": "RETRY_NEW_ATTEMPT", "automatic": False, "executed_by_inspector": False,
    }
    assert report.summary["pending"] == 1 and report.summary["apply_failed_recorded"] == 1
    assert report.summary["pending_unverifiable_history"] == 0
    assert report.status == "CLEAN_VERIFIED"  # 失败证据完整、状态未变，不是 UNVERIFIABLE

    retried = mem.structure.apply_proposal_once(pid, "user:alice", "f1-retry-key")
    assert retried["status"] == "APPLIED"
    report2 = RecoveryInspector(mem.db).inspect(scope=f"proposal:{pid}", now=NOW)
    f2 = _findings(report2, "proposal")
    assert len(f2) == 1 and f2[0].classification == "COMMITTED"
    assert report2.summary["applied_verified"] == 1 and report2.summary["apply_failed_recorded"] == 0
    assert report2.status == "CLEAN_VERIFIED"
    with mem.db.cursor() as conn:
        ev_types = [r["event_type"] for r in conn.execute(
            "SELECT event_type FROM knowledge_events WHERE target_id=? ORDER BY rowid", (pid,)
        ).fetchall()]
    assert "PROPOSAL_APPLY_FAILED" in ev_types and "PROPOSAL_APPLIED" in ev_types


# ---------------- T05 ----------------
def test_f1_t05_failure_audit_not_recorded_is_unobservable_not_retryable_success(tmp_path):
    mem = _new_mem(tmp_path / "t05.db")
    ev = _setup_evidence(mem)
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    _trigger(mem.db, "trg_f1_entity_fail",
             "BEFORE INSERT ON knowledge_nodes BEGIN SELECT RAISE(ABORT, 'f1 entity fail'); END")
    _trigger(mem.db, "trg_f1_audit_fail",
             "BEFORE INSERT ON knowledge_events WHEN NEW.event_type='PROPOSAL_APPLY_FAILED' "
             "BEGIN SELECT RAISE(ABORT, 'f1 audit fail'); END")
    res = mem.structure.apply_proposal_once(pid, "user:alice", "f1-audit-missing")
    assert res["status"] == "FAILED" and res["failure_audit"] == "NOT_RECORDED"
    _drop_trigger(mem.db, "trg_f1_entity_fail")
    _drop_trigger(mem.db, "trg_f1_audit_fail")

    before = _snapshot_db(mem.db)
    report = RecoveryInspector(mem.db).inspect(scope=f"proposal:{pid}", now=NOW)
    assert _snapshot_db(mem.db) == before
    f = _findings(report, "proposal")[0]
    assert f.classification == "PENDING_UNVERIFIABLE_HISTORY"
    assert f.severity == "UNVERIFIABLE" and f.coverage == "UNVERIFIABLE"
    assert f.failure_evidence["level"] == "NOT_RECORDED_UNOBSERVABLE"
    assert f.failure_evidence["state_unchanged"] is None
    assert f.recommended_action.to_dict()["action"] == "MANUAL_REVIEW"
    assert report.status == "UNVERIFIABLE" and report.coverage == "UNVERIFIABLE"
    assert {"NO_PERSISTENT_ATTEMPT_MARKER", "FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE"} <= _lim_codes(report)
    assert report.summary["pending_unverifiable_history"] == 1
    assert report.summary["apply_failed_recorded"] == 0
    with mem.db.cursor() as conn:
        assert conn.execute("SELECT COUNT(*) FROM knowledge_events WHERE event_type='PROPOSAL_APPLY_FAILED'").fetchone()[0] == 0


# ---------------- T06 ----------------
def test_f1_t06_new_record_terminal_or_failure_residue_is_contradiction_not_success(tmp_path):
    # 6a：PENDING 行被直接改成 APPLIED，却无终态元数据/事件/实体 -> PROPOSAL_STATE_INCONSISTENT
    mem = _new_mem(tmp_path / "t06a.db")
    ev = _setup_evidence(mem)
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    with mem.db.transaction() as conn:
        conn.execute("UPDATE knowledge_proposals SET status='APPLIED' WHERE id=?", (pid,))
    report = RecoveryInspector(mem.db).inspect(scope=f"proposal:{pid}", now=NOW)
    f = _findings(report, "proposal")[0]
    assert f.classification == "PROPOSAL_STATE_INCONSISTENT" and f.severity == "CONTRADICTION"
    assert f.execution_semantics == "AUTHORIZATION_STATE_MISMATCH"
    assert f.recommended_action.to_dict()["action"] == "MANUAL_REVIEW"
    assert report.status == "ISSUES_FOUND"
    assert report.summary["proposal_inconsistent"] == 1 and report.summary["applied_verified"] == 0

    # 6b：PENDING + 损坏/残留 APPLY_FAILED 事件 -> UNRELIABLE_OR_ABSENT，不归为确定失败
    mem2 = _new_mem(tmp_path / "t06b.db")
    ev2 = _setup_evidence(mem2)
    pid2 = _make_proposal(mem2, "CREATE_NODE", {**GOOD, "evidence_ids": [ev2.id]})
    bad_payload = json.dumps({"proposal_id": pid2, "attempt_id": "att-bad",
                              "state_unchanged": False}, ensure_ascii=False)
    with mem2.db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_f1_bad_failure", "PROPOSAL_APPLY_FAILED", "user:alice", "proposal", pid2,
             bad_payload, NOW.isoformat()),
        )
    report2 = RecoveryInspector(mem2.db).inspect(scope=f"proposal:{pid2}", now=NOW)
    f2 = _findings(report2, "proposal")[0]
    assert f2.classification == "PROPOSAL_STATE_INCONSISTENT"
    assert f2.severity == "CONTRADICTION"
    assert f2.failure_evidence["level"] == "UNRELIABLE_OR_ABSENT"
    assert f2.limit_reason == "FAILURE_EVIDENCE_UNRELIABLE"
    assert report2.summary["proposal_inconsistent"] == 1
    assert report2.summary["apply_failed_recorded"] == 0


# ---------------- T07 ----------------
def test_f1_t07_legacy_node_meta_points_to_pending_without_applied_is_inconsistent(tmp_path):
    mem = _new_mem(tmp_path / "t07.db")
    ev = _setup_evidence(mem)
    pid = "prop_legacy_pending_with_node"
    # 直接模拟历史旧 PENDING（无 PROPOSAL_CREATED / A2 元数据），并让节点 meta 指向它。
    mem.repo.insert_proposal(pid, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "model:old", "PENDING")
    node = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id], actor="model:old",
                                 meta={"proposal_id": pid})
    report = RecoveryInspector(mem.db).inspect(scope=f"proposal:{pid}", now=NOW)
    f = _findings(report, "proposal")[0]
    assert f.classification == "LEGACY_INCONSISTENT" and f.severity == "CONTRADICTION"
    assert f.execution_semantics == "AUTHORIZATION_STATE_MISMATCH"
    assert f.coverage == "PARTIAL" and f.target_id == pid
    assert f.evidence_refs["linked_entity_ids"] == [node.id]
    assert report.status == "ISSUES_FOUND"
    assert report.summary["legacy_inconsistent"] == 1
    assert report.summary["applied_verified"] == 0
    assert {"NO_PERSISTENT_PROPOSAL_LINK", "LEGACY_MISSING_APPROVAL_METADATA"} <= _lim_codes(report)
    assert any(r["table"] == "knowledge_nodes" and r["node_id"] == node.id
               for r in f.raw_evidence_refs)


# ---------------- T08 ----------------
def test_f1_t08_legacy_unverifiable_records_never_downgraded_to_clean(tmp_path):
    mem = _new_mem(tmp_path / "t08.db")
    ev = _setup_evidence(mem)
    # 历史旧 APPLIED：无 A2 元数据/无终态事件（仅旧状态列）。
    pid_applied = "prop_old_applied"
    mem.repo.insert_proposal(pid_applied, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]},
                             "model:old", "PENDING")
    mem.repo.set_proposal_status(pid_applied, "APPLIED")
    # 历史旧 REJECTED：无终态事件/实体。
    pid_rejected = "prop_old_rejected"
    mem.repo.insert_proposal(pid_rejected, "CREATE_NODE", {**GOOD, "title": "旧拒绝",
                                                          "evidence_ids": [ev.id]},
                             "model:old", "PENDING")
    mem.repo.set_proposal_status(pid_rejected, "REJECTED")

    report = RecoveryInspector(mem.db).inspect(scope="all", now=NOW)
    fs = _findings(report, "proposal", "LEGACY_UNVERIFIABLE")
    assert {f.target_id for f in fs} == {pid_applied, pid_rejected}
    assert all(f.severity == "UNVERIFIABLE" and f.execution_semantics == "UNVERIFIABLE" for f in fs)
    assert not _findings(report, "proposal", "COMMITTED")
    assert report.status != "CLEAN_VERIFIED"
    assert report.coverage == "UNVERIFIABLE"
    assert report.summary["legacy_proposals_unverifiable"] == 2
    assert {"NO_PERSISTENT_PROPOSAL_LINK", "LEGACY_MISSING_APPROVAL_METADATA"} <= _lim_codes(report)


# ---------------- T09 ----------------
def test_f1_t09_consumed_state_changed_strict_binding_and_no_secret_leak(tmp_path):
    mem = _new_mem(tmp_path / "t09.db")
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    with mem.db.cursor() as conn:
        args_hash = conn.execute("SELECT args_hash FROM tool_authorizations WHERE nonce=?", (nonce,)).fetchone()["args_hash"]
    res = _exec(mem, nonce, node)
    assert res["outcome"] == "EXECUTED" and res["domain_changed"] is True
    before = _snapshot_db(mem.db)
    before_sha = _file_sha(mem.db.path)
    report = RecoveryInspector(mem.db).inspect(scope=f"tool:{nonce}", now=NOW)
    assert _snapshot_db(mem.db) == before
    assert _file_sha(mem.db.path) == before_sha
    fs = _findings(report, "tool")
    assert len(fs) == 1
    f = fs[0]
    assert f.classification == "COMMITTED" and f.execution_semantics == "STATE_CHANGED"
    assert f.severity == "INFO" and f.coverage == "FULL"
    assert f.target_id.startswith("authref:")
    assert f.evidence_refs["event_type"] == "NODE_DEPRECATED"
    assert f.evidence_refs["node_id"] == node.id
    assert f.evidence_refs["previous_status"] == "VALIDATED"
    assert f.evidence_refs["execution_id"] == "exec-f1-1"
    assert f.replay_assessment == {
        "inspector_replayed": False,
        "expected_exact_retry_outcome": "REPLAYED",
        "requires_original_binding": True,
        "replay_blocked": False,
    }
    assert f.recommended_action.to_dict() == {
        "action": "NONE", "automatic": False, "executed_by_inspector": False,
    }
    assert report.summary["tools_checked"] == 1
    assert report.summary["consumed_state_changed"] == 1
    assert report.summary["consumed_noop"] == 0
    assert report.summary["replay_ready_consumed"] == 1
    assert report.summary["consumed_mismatch"] == 0
    assert report.status == "CLEAN_VERIFIED"

    serialized = json.dumps(report.to_dict(), ensure_ascii=False)
    assert nonce not in serialized
    assert SECRET_REASON not in serialized
    assert args_hash and args_hash not in serialized
    assert f"tool:{nonce}" not in serialized
    # raw_evidence_refs 保存定位与 SHA-256，不保存 nonce 明文。
    assert f.raw_evidence_refs
    assert all(nonce not in json.dumps(r, ensure_ascii=False) for r in f.raw_evidence_refs)
    with mem.db.cursor() as conn:
        auth_row = conn.execute("SELECT status, expires_at FROM tool_authorizations WHERE nonce=?", (nonce,)).fetchone()
        matched = [r for r in f.raw_evidence_refs
                   if r["table"] == "tool_authorizations" and r["field"] == "status"]
        assert matched and matched[0]["value_sha256"] == hashlib.sha256(auth_row["status"].encode()).hexdigest()
        assert f.evidence_refs["authorization_ref"] == matched[0]["authorization_ref"]


# ---------------- T10 ----------------
def test_f1_t10_noop_and_state_changed_are_separate_execution_semantics(tmp_path):
    mem = _new_mem(tmp_path / "t10.db")
    _, node = _setup_node(mem)
    issued1 = _issue(mem, node)
    _exec(mem, issued1["nonce"], node, execution_id="exec-f1-change")
    issued2 = _issue(mem, node)
    res2 = _exec(mem, issued2["nonce"], node, execution_id="exec-f1-noop")
    assert res2["domain_changed"] is False and res2["already_applied"] is True

    report = RecoveryInspector(mem.db).inspect(scope="all", now=NOW)
    tool_findings = _findings(report, "tool")
    assert len(tool_findings) == 2
    by_cls = {f.classification: f for f in tool_findings}
    assert set(by_cls) == {"COMMITTED", "NOOP"}
    assert by_cls["COMMITTED"].execution_semantics == "STATE_CHANGED"
    assert by_cls["NOOP"].execution_semantics == "NOOP"
    assert by_cls["NOOP"].evidence_refs["event_type"] == "TOOL_EXECUTION_NOOP"
    assert by_cls["NOOP"].evidence_refs["previous_status"] == "DEPRECATED"
    assert by_cls["NOOP"].evidence_refs["domain_changed"] is False
    assert by_cls["NOOP"].replay_assessment["inspector_replayed"] is False
    assert report.summary["consumed_state_changed"] == 1
    assert report.summary["consumed_noop"] == 1
    assert report.summary["replay_ready_consumed"] == 2
    assert report.summary["consumed_mismatch"] == 0
    assert report.status == "CLEAN_VERIFIED"
    with mem.db.cursor() as conn:
        ev_types = [r["event_type"] for r in conn.execute(
            "SELECT event_type FROM knowledge_events WHERE target_id=? ORDER BY rowid", (node.id,)
        ).fetchall()]
    assert ev_types.count("NODE_DEPRECATED") == 1 and ev_types.count("TOOL_EXECUTION_NOOP") == 1


# ---------------- T11 ----------------
def test_f1_t11_mismatch_duplicate_missing_evidence_and_malformed_noop_not_success(tmp_path):
    # 11a：CONSUMED 但缺少领域证据
    mem1 = _new_mem(tmp_path / "t11a.db")
    _, node1 = _setup_node(mem1)
    issued1 = _issue(mem1, node1)
    nonce1 = issued1["nonce"]
    with mem1.db.write_unit() as unit:
        unit.conn.execute(
            "UPDATE tool_authorizations SET status='CONSUMED', consumed_execution_id=?, consumed_at=? WHERE nonce=?",
            ("exec-missing-evidence", NOW.isoformat(), nonce1),
        )
    report1 = RecoveryInspector(mem1.db).inspect(scope=f"tool:{nonce1}", now=NOW)
    f1 = _findings(report1, "tool")[0]
    assert f1.classification == "AUTHORIZATION_STATE_MISMATCH"
    assert f1.severity == "CONTRADICTION" and f1.limit_reason == "MISSING_DOMAIN_EVIDENCE"
    assert f1.replay_assessment["replay_blocked"] is True
    assert report1.status == "ISSUES_FOUND"
    assert report1.summary["consumed_mismatch"] == 1 and report1.summary["replay_ready_consumed"] == 0

    # 11b：CONSUMED 事件绑定被篡改（approved_by 错配）
    mem2 = _new_mem(tmp_path / "t11b.db")
    _, node2 = _setup_node(mem2)
    issued2 = _issue(mem2, node2)
    executed2 = _exec(mem2, issued2["nonce"], node2, execution_id="exec-wrong-binding")
    with mem2.db.transaction() as conn:
        row = conn.execute("SELECT payload FROM knowledge_events WHERE id=?", (executed2["event_id"],)).fetchone()
        payload = json.loads(row["payload"])
        payload["approved_by"] = "user:mallory"
        conn.execute("UPDATE knowledge_events SET payload=? WHERE id=?",
                     (json.dumps(payload, ensure_ascii=False, sort_keys=True), executed2["event_id"]))
    report2 = RecoveryInspector(mem2.db).inspect(scope=f"tool:{issued2['nonce']}", now=NOW)
    f2 = _findings(report2, "tool")[0]
    assert f2.classification == "AUTHORIZATION_STATE_MISMATCH"
    assert f2.limit_reason == "APPROVER_BINDING_MISMATCH"
    assert f2.replay_assessment["replay_blocked"] is True
    assert report2.status == "ISSUES_FOUND" and report2.summary["consumed_state_changed"] == 0
    assert report2.summary["consumed_mismatch"] == 1

    # 11c：同一 execution_id 出现重复事件
    mem3 = _new_mem(tmp_path / "t11c.db")
    _, node3 = _setup_node(mem3)
    issued3 = _issue(mem3, node3)
    executed3 = _exec(mem3, issued3["nonce"], node3, execution_id="exec-duplicate")
    with mem3.db.transaction() as conn:
        row = conn.execute("SELECT * FROM knowledge_events WHERE id=?", (executed3["event_id"],)).fetchone()
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_duplicate_same_exec", row["event_type"], row["actor"], row["target_type"],
             row["target_id"], row["payload"], row["created_at"]),
        )
    report3 = RecoveryInspector(mem3.db).inspect(scope=f"tool:{issued3['nonce']}", now=NOW)
    f3 = _findings(report3, "tool")[0]
    assert f3.classification == "AUTHORIZATION_STATE_MISMATCH"
    assert f3.limit_reason == "DUPLICATE_EXECUTION_EVIDENCE"
    assert len(f3.evidence_refs["event_ids"]) == 2
    assert report3.status == "ISSUES_FOUND" and report3.summary["consumed_mismatch"] == 1

    # 11d：TOOL_EXECUTION_NOOP 缺少 execution_id 也是不可接受证据
    mem4 = _new_mem(tmp_path / "t11d.db")
    _, node4 = _setup_node(mem4)
    with mem4.db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_noop_no_exec", "TOOL_EXECUTION_NOOP", "assistant", "node", node4.id,
             json.dumps({"tool": "deprecate_node"}), NOW.isoformat()),
        )
    report4 = RecoveryInspector(mem4.db).inspect(scope="all", now=NOW)
    f4 = [f for f in _findings(report4, "tool") if f.target_id == "evt_noop_no_exec"]
    assert len(f4) == 1
    assert f4[0].classification == "AUTHORIZATION_STATE_MISMATCH"
    assert f4[0].limit_reason == "PAYLOAD_BINDING_MISMATCH"
    assert report4.status == "ISSUES_FOUND"


# ---------------- T12 ----------------
def test_f1_t12_orphan_execution_and_legacy_unlinked_events(tmp_path):
    # 12a：有 execution_id 但无 CONSUMED 授权 -> orphan mismatch
    mem1 = _new_mem(tmp_path / "t12a.db")
    _, node1 = _setup_node(mem1)
    with mem1.db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_orphan_f1", "NODE_DEPRECATED", "assistant", "node", node1.id,
             json.dumps({
                 "reason": "orphan", "execution_id": "exec-orphan-f1", "tool": "deprecate_node",
                 "risk": "HIGH_LOCAL", "side_effect_scope": "INTERNAL_DB",
                 "executor": "assistant", "approved_by": "user:alice",
                 "domain_result": {"node_id": node1.id, "node_status": "DEPRECATED",
                                   "node_version": node1.version, "previous_status": "VALIDATED"},
             }, ensure_ascii=False), NOW.isoformat()),
        )
    report1 = RecoveryInspector(mem1.db).inspect(scope="all", now=NOW)
    fs1 = _findings(report1, "tool", "AUTHORIZATION_STATE_MISMATCH")
    assert len(fs1) == 1
    assert fs1[0].target_id == "exec-orphan-f1"
    assert fs1[0].limit_reason == "ORPHAN_EXECUTION_EVIDENCE"
    assert report1.summary["orphan_execution_evidence"] == 1
    assert report1.status == "ISSUES_FOUND"

    # 12b：旧 NODE_DEPRECATED 无 execution_id -> 只记 legacy limitation，不判 mismatch
    mem2 = _new_mem(tmp_path / "t12b.db")
    _, node2 = _setup_node(mem2)
    with mem2.db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_legacy_dep", "NODE_DEPRECATED", "system", "node", node2.id,
             json.dumps({"reason": "旧路径废弃"}, ensure_ascii=False), NOW.isoformat()),
        )
    report2 = RecoveryInspector(mem2.db).inspect(scope="all", now=NOW)
    assert not _findings(report2, "tool", "AUTHORIZATION_STATE_MISMATCH")
    assert report2.summary["legacy_tool_events_unlinked"] == 1
    assert report2.summary["orphan_execution_evidence"] == 0
    assert "LEGACY_EVENT_NO_EXECUTION_LINK" in _lim_codes(report2)
    assert report2.status == "UNVERIFIABLE" and report2.coverage == "UNVERIFIABLE"


# ---------------- T13 ----------------
def test_f1_t13_authorization_lifecycle_issued_expired_cancelled_readonly(tmp_path):
    mem = _new_mem(tmp_path / "t13.db")
    _, node = _setup_node(mem)
    issued_ok = mem.tool_authorizations.issue_authorization(
        tool_name="deprecate_node", risk="HIGH_LOCAL", side_effect_scope="INTERNAL_DB",
        args={"node_id": node.id, "reason": SECRET_REASON},
        descriptor_hash=mem.tool_execution.get_descriptor("deprecate_node").descriptor_hash,
        issued_by="user:alice", now=NOW - timedelta(seconds=20), ttl_seconds=600,
    )
    expired = mem.tool_authorizations.issue_authorization(
        tool_name="deprecate_node", risk="HIGH_LOCAL", side_effect_scope="INTERNAL_DB",
        args={"node_id": node.id, "reason": "expired"},
        descriptor_hash=mem.tool_execution.get_descriptor("deprecate_node").descriptor_hash,
        issued_by="user:alice", now=NOW - timedelta(seconds=600), ttl_seconds=30,
    )
    cancelled = mem.tool_authorizations.issue_authorization(
        tool_name="deprecate_node", risk="HIGH_LOCAL", side_effect_scope="INTERNAL_DB",
        args={"node_id": node.id, "reason": "cancel"},
        descriptor_hash=mem.tool_execution.get_descriptor("deprecate_node").descriptor_hash,
        issued_by="user:alice", now=NOW - timedelta(seconds=60), ttl_seconds=600,
    )
    mem.tool_authorizations.cancel_authorization(
        cancelled["nonce"], "user:bob", reason="主动撤销", now=NOW - timedelta(seconds=10)
    )
    before = _snapshot_db(mem.db)
    before_sha = _file_sha(mem.db.path)
    report = RecoveryInspector(mem.db).inspect(scope="all", now=NOW)
    assert _snapshot_db(mem.db) == before
    assert _file_sha(mem.db.path) == before_sha
    by_cls = {f.classification: f for f in _findings(report, "tool")}
    assert set(by_cls) == {"AUTHORIZATION_ISSUED", "AUTHORIZATION_EXPIRED", "AUTHORIZATION_CANCELLED"}
    assert by_cls["AUTHORIZATION_ISSUED"].evidence_refs["authorization_ref"].startswith("authref:")
    assert by_cls["AUTHORIZATION_ISSUED"].execution_semantics == "NOT_APPLICABLE"
    assert all(f.severity == "INFO" and f.coverage == "FULL" for f in by_cls.values())
    assert all(f.recommended_action.to_dict()["action"] == "NONE" for f in by_cls.values())
    assert report.summary["authorizations_issued"] == 1
    assert report.summary["authorizations_expired"] == 1
    assert report.summary["authorizations_cancelled"] == 1
    assert report.summary["tools_checked"] == 3
    assert report.summary["consumed_mismatch"] == 0
    assert report.status == "CLEAN_VERIFIED"
    serialized = json.dumps(report.to_dict(), ensure_ascii=False)
    for value in (issued_ok["nonce"], expired["nonce"], cancelled["nonce"]):
        assert value not in serialized


# ---------------- T14 ----------------
def test_f1_t14_schema_v7_v8_missing_tables_corrupt_json_and_real_db_readonly(tmp_path):
    # 14a：v7 旧库（无 A2 列/无 tool_authorizations/坏事件 JSON），不迁移不建表
    v7 = tmp_path / "old_v7.db"
    with sqlite3.connect(v7) as conn:
        conn.executescript("""
            CREATE TABLE knowledge_proposals (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
                proposed_by TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE knowledge_events (
                id TEXT PRIMARY KEY, event_type TEXT NOT NULL, actor TEXT NOT NULL,
                target_type TEXT NOT NULL, target_id TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
            );
            INSERT INTO knowledge_proposals VALUES
                ('prop_v7_old','CREATE_NODE','{"title":"old"}','model:old','APPLIED','2026-01-01T00:00:00+00:00');
            INSERT INTO knowledge_events VALUES
                ('evt_v7_bad','NODE_DEPRECATED','system','node','kn_old','{bad json','2026-01-01T00:00:01+00:00');
            PRAGMA user_version = 7;
        """)
    before_v7_tables = _snapshot_db(Database(v7))
    before_v7_sha = _file_sha(v7)
    rep7 = RecoveryInspector(v7).inspect(scope="all", now=NOW)
    assert _snapshot_db(Database(v7)) == before_v7_tables
    assert _file_sha(v7) == before_v7_sha
    with sqlite3.connect(f"file:{v7.resolve()}?mode=ro", uri=True) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 7
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='tool_authorizations'").fetchone() is None
    assert rep7.database_schema_version == 7
    assert rep7.status == "UNVERIFIABLE" and rep7.coverage == "UNVERIFIABLE"
    assert {"SCHEMA_PRE_A2", "TABLE_MISSING_PRE_E1", "CORRUPT_EVENT_PAYLOAD",
            "LEGACY_MISSING_APPROVAL_METADATA"} <= _lim_codes(rep7)
    assert _findings(rep7, "proposal", "LEGACY_UNVERIFIABLE")

    # 14b：v8 库有 A2 列但缺 E1 tool_authorizations 表：不建表
    v8 = tmp_path / "old_v8.db"
    db8 = Database(v8)
    db8.init_schema()
    with db8.transaction() as conn:
        conn.execute("DROP TABLE tool_authorizations")
        conn.execute("PRAGMA user_version = 8")
    before_v8 = _snapshot_db(Database(v8))
    rep8 = RecoveryInspector(v8).inspect(scope="all", now=NOW)
    assert _snapshot_db(Database(v8)) == before_v8
    with sqlite3.connect(f"file:{v8.resolve()}?mode=ro", uri=True) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 8
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='tool_authorizations'").fetchone() is None
    assert rep8.database_schema_version == 8
    assert rep8.status == "UNVERIFIABLE" and rep8.coverage == "UNVERIFIABLE"
    assert "TABLE_MISSING_PRE_E1" in _lim_codes(rep8)
    assert "SCHEMA_PRE_A2" not in _lim_codes(rep8)

    # 14c：v9 坏 result_json / 坏事件 payload：容错、不写库、不 CLEAN
    mem = _new_mem(tmp_path / "corrupt_v9.db")
    ev = _setup_evidence(mem)
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    with mem.db.transaction() as conn:
        conn.execute("UPDATE knowledge_proposals SET result_json='{bad result' WHERE id=?", (pid,))
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_bad_payload", "NODE_DEPRECATED", "system", "node", "kn_missing", "{bad payload", NOW.isoformat()),
        )
    before_corrupt = _snapshot_db(mem.db)
    before_corrupt_sha = _file_sha(mem.db.path)
    rep9 = RecoveryInspector(mem.db).inspect(scope="all", now=NOW)
    assert _snapshot_db(mem.db) == before_corrupt
    assert _file_sha(mem.db.path) == before_corrupt_sha
    assert {"CORRUPT_RESULT_JSON", "CORRUPT_EVENT_PAYLOAD"} <= _lim_codes(rep9)
    assert rep9.status != "CLEAN_VERIFIED"
    assert rep9.coverage == "UNVERIFIABLE"
    assert _findings(rep9, "proposal", "PROPOSAL_STATE_INCONSISTENT")

    # 14d：真实研究库只读回归（若存在）：哈希/版本/文件不变，保持不可验证不 CLEAN
    if REAL_DB.exists():
        before_sha = _file_sha(REAL_DB)
        before_rows = _snapshot_db(Database(REAL_DB))
        real_report = RecoveryInspector(REAL_DB).inspect(scope="all", now=NOW)
        assert _file_sha(REAL_DB) == before_sha
        assert _snapshot_db(Database(REAL_DB)) == before_rows
        assert real_report.database_schema_version == 7
        assert "SCHEMA_PRE_A2" in _lim_codes(real_report)
        assert "TABLE_MISSING_PRE_E1" in _lim_codes(real_report)
        assert real_report.status != "CLEAN_VERIFIED"
        with sqlite3.connect(f"file:{REAL_DB.resolve()}?mode=ro", uri=True) as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 7


# ---------------- T15 ----------------
def test_f1_t15_scope_report_contract_determinism_and_no_write_sentinel(tmp_path, monkeypatch):
    mem = _new_mem(tmp_path / "t15.db")
    ev = _setup_evidence(mem)
    # 放一个 PENDING 提议，确保报告含人工建议且可检查建议分离。
    pid = _make_proposal(mem, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]})
    inspector = RecoveryInspector(mem.db)

    # 禁止调用任何写/执行/审批入口（若被调用立即失败）。
    def forbidden(*args, **kwargs):
        raise AssertionError("RecoveryInspector 不得调用写/执行/审批/消费入口")

    for cls, methods in (
        (Database, ("write_unit", "init_schema", "reset")),
        (AuthorizedToolExecutor, ("execute_authorized", "issue_authorization")),
        (ToolAuthorizationManager, ("issue_authorization", "cancel_authorization", "consume_authorization_in_tx")),
        (StructureManager, ("apply_proposal_once", "apply_structure", "propose_structure")),
        (NodeManager, ("deprecate_for_execution_in_tx", "deprecate", "create_node")),
    ):
        for method in methods:
            if hasattr(cls, method):
                monkeypatch.setattr(cls, method, forbidden, raising=False)

    rep = inspector.inspect(scope="all", now=NOW)
    d = rep.to_dict()
    expected_keys = {
        "report_version", "generated_at", "scope", "read_only",
        "database_schema_version", "status", "coverage", "findings",
        "summary", "limitations", "recommended_action", "source_observation",
        "snapshot_digest",
    }
    assert set(d) == expected_keys
    assert d["report_version"] == "1" and d["scope"] == "all" and d["read_only"] is True
    assert d["recommended_action"] == {
        "action": "MANUAL_REVIEW", "automatic": False, "executed_by_inspector": False,
    }
    assert d["status"] == "UNVERIFIABLE" and d["coverage"] == "UNVERIFIABLE"
    summary_keys = {
        "proposals_checked", "pending", "applied_verified", "rejected_verified",
        "apply_failed_recorded", "pending_unverifiable_history", "proposal_inconsistent",
        "legacy_proposals_unverifiable", "legacy_inconsistent", "tools_checked",
        "authorizations_issued", "authorizations_expired", "authorizations_cancelled",
        "consumed_state_changed", "consumed_noop", "consumed_mismatch",
        "orphan_execution_evidence", "replay_ready_consumed", "legacy_tool_events_unlinked",
    }
    assert set(d["summary"]) == summary_keys and "success" not in d["summary"]
    assert d["summary"]["proposals_checked"] == 1
    # scope=all 必须显式列出未实现域限制，不能冒充全系统覆盖。
    unimpl = [l for l in d["limitations"] if l["code"] == "DOMAIN_NOT_IMPLEMENTED"]
    assert {l["domain"] for l in unimpl} == {"session", "task", "preference"}
    # 每条 finding / 顶层建议都必须是人工提示，绝不允许自动执行标记。
    assert d["findings"]
    for f in d["findings"]:
        assert re.fullmatch(r"rfi_[0-9a-f]{12}", f["finding_id"])
        assert f["recommended_action"]["automatic"] is False
        assert f["recommended_action"]["executed_by_inspector"] is False
        assert set(f) == {
            "finding_id", "domain", "target_type", "target_id", "classification",
            "severity", "execution_semantics", "coverage", "requires_user_action",
            "recommended_action", "evidence_refs", "raw_evidence_refs",
            "failure_evidence", "replay_assessment", "explanation", "limit_reason",
        }
    for lim in d["limitations"]:
        assert set(lim) == {"code", "domain", "scope", "explanation", "evidence_refs"}

    # 同一快照、同一参数确定性报告；不同 now 只改变 generated_at，不影响 digest/分类。
    again = inspector.inspect(scope="all", now=NOW)
    assert again.to_dict() == d
    later = inspector.inspect(scope="all", now=NOW + timedelta(seconds=10))
    assert later.snapshot_digest == rep.snapshot_digest
    assert later.status == rep.status and later.coverage == rep.coverage
    assert [f.to_dict() for f in later.findings] == [f.to_dict() for f in rep.findings]

    # scope 边界与参数校验。
    knowledge = inspector.inspect(scope="knowledge", now=NOW)
    assert not [l for l in knowledge.limitations if l.code == "DOMAIN_NOT_IMPLEMENTED"]
    for bad_scope in ("session:s1", "task:t1", "preference:p1", "unknown"):
        with pytest.raises(UnsupportedRecoveryScopeError) as ei:
            inspector.inspect(scope=bad_scope, now=NOW)
        assert ei.value.code == "SCOPE_NOT_IMPLEMENTED"
    for malformed in ("", "proposal:", "tool:", 123):
        with pytest.raises(RecoveryValidationError):
            inspector.inspect(scope=malformed, now=NOW)
    for bad_now in (datetime(2026, 12, 23, 12, 0, 0), "2026-12-23T12:00:00", "not-a-time", 123):
        with pytest.raises(RecoveryValidationError):
            inspector.inspect(scope="all", now=bad_now)
    for missing_scope in ("proposal:does-not-exist", "tool:does-not-exist"):
        with pytest.raises(RecoveryTargetNotFoundError) as ei:
            inspector.inspect(scope=missing_scope, now=NOW)
        assert ei.value.code == "RECOVERY_TARGET_NOT_FOUND"
    # 合法 UTC ISO 字符串与 aware datetime 等价（generated_at 规范化一致）。
    iso_report = inspector.inspect(scope="all", now="2026-12-23T12:00:00Z")
    assert iso_report.generated_at == rep.generated_at
    assert iso_report.snapshot_digest == rep.snapshot_digest
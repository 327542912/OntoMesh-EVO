"""M6-D3-F2：RecoveryInspector 第二阶段（F2-T01–T15 + 制品存储故障测试）。

全部场景使用 tmp_path 临时数据库或纯内存 append-only 制品存储；
真实研究库仅在 T15 以只读方式核验，不迁移、不写入。
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cognitive.recovery_inspector import RecoveryInspector
from cognitive.recovery_workflow import (
    ArtifactStoreError,
    ManualReviewRecord,
    RecoveryArtifactStore,
    RecoveryCaseBuilder,
    RecoveryReportEnvelope,
    RecoveryTimeline,
    RecoveryWorkflow,
    ReportIntegrityError,
    ReviewIntegrityError,
    ReviewAlreadyExists,
    ReviewSupersedesConflict,
    ReviewSupersedesNotFound,
    ReviewValidationError,
    InMemoryRecoveryArtifactStore,
    build_manual_review,
    build_recovery_case,
    build_report,
    canonical_json,
    compare_reports,
    disposition_for_finding,
    disposition_for_report,
    publish_report,
    record_manual_review,
    verify_report,
    verify_review,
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
GOOD = dict(node_type="FACT", title="F2 测试事实", content="用于 F2 RecoveryInspector 测试的事实内容", confidence=0.82)
GOOD2 = dict(node_type="CONCEPT", title="F2 测试概念", content="用于 F2 测试的第二个合法节点内容", confidence=0.82)
SECRET_REASON = "SECRET_REASON_F2_不得到处泄露"


def _new_mem(path: Path) -> OntoMeshMemory:
    return OntoMeshMemory(Config(db_path=path, confidence_threshold=0.60))


def _setup_evidence(mem: OntoMeshMemory):
    return mem.nodes.add_evidence("EXPERIMENT_LOG", "f2/log.txt", excerpt="证据摘录", license="internal")


def _setup_node(mem: OntoMeshMemory, *, title="F2 待检查节点"):
    ev = _setup_evidence(mem)
    node = mem.nodes.create_node("FACT", title, "节点正文", 0.8, [ev.id], actor="user:alice")
    return ev, node


def _issue(mem: OntoMeshMemory, node, *, reason=SECRET_REASON, issued_by="user:alice",
           now=T0, ttl_seconds=300):
    return mem.tool_execution.issue_authorization(
        tool_name="deprecate_node", args={"node_id": node.id, "reason": reason},
        issued_by=issued_by, ttl_seconds=ttl_seconds, now=now,
    )


def _exec(mem: OntoMeshMemory, nonce: str, node, *, reason=SECRET_REASON,
          execution_id="exec-f2-1", executor="assistant", now=T0 + timedelta(seconds=1)):
    return mem.tool_execution.execute_authorized(
        nonce, tool_name="deprecate_node", args={"node_id": node.id, "reason": reason},
        execution_id=execution_id, executor=executor, now=now,
    )


def _snapshot_db(db: Database) -> dict[str, list[tuple]]:
    with sqlite3.connect(db.path) as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()]
        return {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()]
                for t in tables}


def _ro_snapshot(path: Path) -> dict[str, list[tuple]]:
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()]
        return {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()]
                for t in tables}


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trace_generate(workflow: RecoveryWorkflow, monkeypatch, *, scope="all", now=NOW):
    trace: list[str] = []
    checks: list[bool] = []
    original = workflow._inspector._read_db._connect_raw

    def traced(isolation_level=""):
        checks.append(workflow._inspector._read_db.readonly is True)
        conn = original(isolation_level)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(workflow._inspector._read_db, "_connect_raw", traced)
    report = workflow.generate_report(scope=scope, now=now)
    return report, trace, checks


def _assert_readonly_trace(trace: list[str]) -> None:
    assert trace
    forbidden = re.compile(r"\b(INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|ATTACH|DETACH|REPLACE|VACUUM|REINDEX|COMMIT)\b")
    allowed_pragmas = ("PRAGMA DATA_VERSION", "PRAGMA USER_VERSION", "PRAGMA TABLE_INFO")
    assert any("BEGIN" in line.upper() for line in trace)
    assert any("ROLLBACK" in line.upper() for line in trace)
    for line in trace:
        upper = line.strip().upper()
        assert not forbidden.search(upper), f"只读检查出现写语句 trace: {line!r}"
        if upper.startswith("PRAGMA"):
            assert any(upper.startswith(p) for p in allowed_pragmas), f"非允许 PRAGMA: {line!r}"


def _finding_by_class(report: RecoveryReportEnvelope, classification: str, domain: str | None = None):
    rows = [f for f in report.findings if f["classification"] == classification
            and (domain is None or f["domain"] == domain)]
    assert rows, f"未找到 classification={classification}, domain={domain}"
    return rows[0]


# ---------------- F2-T01 ----------------
def test_f2_t01_immutable_report_identity_canonical_hash_and_append_only_store(tmp_path):
    mem = _new_mem(tmp_path / "t01.db")
    _setup_node(mem)
    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope="all", now=NOW)
    assert isinstance(report, RecoveryReportEnvelope)
    assert verify_report(report) is True
    assert report.contract_version == "f2-report/1"
    assert report.report_version == "1"
    assert report.report_id.startswith("rpt_") and len(report.report_id) == 4 + 24
    assert report.report_hash.startswith("sha256:") and len(report.report_hash) == 7 + 64
    assert report.created_at == "2026-12-23T12:00:00+00:00"
    assert report.read_only is True
    assert report.database_fingerprint == "dbf:sha256:" + report.snapshot_digest
    required = {
        "contract_version", "report_version", "report_id", "created_at",
        "inspector_version", "schema_version", "database_fingerprint", "scope",
        "status", "coverage", "findings", "summary", "limitations",
        "recommended_action", "source_observation", "snapshot_digest", "report_hash",
    }
    assert required <= set(report.to_dict())

    # 规范哈希：字段排序、UTF-8/中文不转义、null 显式保留、哈希与 ID 字段排除。
    assert canonical_json({"b": 1, "a": None, "中文": "值"}) == '{"a":null,"b":1,"中文":"值"}'
    assert canonical_json({"a": None}) == '{"a":null}'
    payload = json.loads(report._payload_json)
    assert "report_id" not in payload and "report_hash" not in payload
    assert canonical_json(payload) == report._payload_json
    assert report.report_hash == "sha256:" + hashlib.sha256(report._payload_json.encode("utf-8")).hexdigest()
    assert report.report_id == "rpt_" + report.report_hash[7:][:24]

    # 报告不可原地修改；对外 to_dict/findings 返回拷贝。
    original = report.to_dict()
    altered = report.to_dict()
    altered["status"] = "ISSUES_FOUND"
    with pytest.raises(ReportIntegrityError):
        RecoveryReportEnvelope.from_dict(altered)
    altered_id = report.to_dict()
    altered_id["report_id"] = "rpt_" + "0" * 24
    with pytest.raises(ReportIntegrityError):
        RecoveryReportEnvelope.from_dict(altered_id)
    findings_copy = report.findings
    findings_copy.append({"finding_id": "tamper"})
    report.summary["tampered"] = 1
    assert report.to_dict() == original
    with pytest.raises(AttributeError):
        report.status = "CLEAN_VERIFIED"  # type: ignore[misc]

    # 追加同 id 幂等返回已存在报告，不覆盖、不重复。
    store = InMemoryRecoveryArtifactStore()
    first = store.append_report(report)
    second = store.append_report(report)
    assert first is report and second is report
    assert len(store.list_reports()) == 1
    assert store.get_report(report.report_id).to_dict() == original


# ---------------- F2-T02 ----------------
def test_f2_t02_deterministic_report_same_snapshot_scope_now_and_key_order(tmp_path):
    mem = _new_mem(tmp_path / "t02.db")
    _setup_node(mem)
    wf1 = RecoveryWorkflow(mem.db)
    wf2 = RecoveryWorkflow(mem.db)
    r1 = wf1.generate_report(scope="all", now=NOW)
    r2 = wf2.generate_report(scope="all", now=NOW)
    assert r1.report_id == r2.report_id and r1.report_hash == r2.report_hash
    assert r1.to_dict() == r2.to_dict()

    # 等价 UTC 表示必须产生相同 created_at 与报告哈希。
    r_z = wf1.generate_report(scope="all", now="2026-12-23T12:00:00Z")
    r_jst = wf1.generate_report(scope="all", now="2026-12-23T21:00:00+09:00")
    assert r_z.report_hash == r1.report_hash == r_jst.report_hash

    # 字段输入顺序不影响规范哈希。
    f1 = RecoveryInspector(mem.db).inspect(scope="all", now=NOW)
    f1d = f1.to_dict()
    reversed_f1 = {k: f1d[k] for k in reversed(list(f1d))}
    env_a = build_report(f1, now=NOW)
    env_b = build_report(reversed_f1, now=NOW)
    assert env_a.report_hash == env_b.report_hash and env_a.report_id == env_b.report_id

    # 相同快照但不同显式 now：只改变时间与身份，不改变快照/分类。
    later = wf1.generate_report(scope="all", now=NOW + timedelta(seconds=1))
    assert later.snapshot_digest == r1.snapshot_digest
    assert later.status == r1.status and later.findings == r1.findings
    assert later.created_at != r1.created_at and later.report_hash != r1.report_hash
    assert later.report_id != r1.report_id


# ---------------- F2-T03 ----------------
def test_f2_t03_incomparable_versions_schema_scope_contract_suppress_business_delta(tmp_path):
    mem = _new_mem(tmp_path / "t03.db")
    _setup_node(mem)
    wf = RecoveryWorkflow(mem.db)
    base = wf.generate_report(scope="all", now=NOW)
    f1 = RecoveryInspector(mem.db).inspect(scope="all", now=NOW)
    f1d = f1.to_dict()

    variants = {
        "CONTRACT_VERSION_MISMATCH": build_report(
            f1, now=NOW, contract_version="f2-report/2"),
        "INSPECTOR_VERSION_MISMATCH": build_report(
            f1, now=NOW, inspector_version="m6-d3-f2/1"),
        "REPORT_VERSION_MISMATCH": build_report(
            {**f1d, "report_version": "2"}, now=NOW),
        "SCHEMA_VERSION_MISMATCH": build_report(
            {**f1d, "database_schema_version": 8}, now=NOW),
    }
    knowledge = wf.generate_report(scope="knowledge", now=NOW)
    variants["SCOPE_MISMATCH"] = knowledge
    for expected_reason, variant in variants.items():
        diff = compare_reports(base, variant)
        assert diff.comparability == "INCOMPARABLE"
        assert expected_reason in diff.incomparable_reasons
        d = diff.to_dict()
        # INCOMPARABLE 禁止输出未经比较支持的业务状态/实体差异。
        assert d["status_change"] is None
        assert d["coverage_change"] is None
        assert d["finding_changes"] == []
        assert d["limitation_changes"] == []
        assert d["summary_deltas"] is None
        serialized = json.dumps(d, ensure_ascii=False)
        assert "STATUS_CHANGED" not in serialized
        assert "STATUS_UNCHANGED" not in serialized
        assert "APPEARED" not in serialized and "DISAPPEARED" not in serialized

    # 完全相同报告是可比的，使用中性观察词。
    same = compare_reports(base, base)
    assert same.comparability == "COMPARABLE"
    assert same.status_change["observation"] == "STATUS_UNCHANGED"
    assert same.coverage_change["observation"] == "COVERAGE_UNCHANGED"
    assert all(c["change"] == "UNCHANGED" for c in same.finding_changes)


# ---------------- F2-T04 ----------------
def test_f2_t04_cross_domain_links_use_only_explicit_provable_keys(tmp_path):
    mem = _new_mem(tmp_path / "t04.db")
    ev = _setup_evidence(mem)
    proposal = mem.structure.propose_structure(
        "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "model:evo-f2")
    applied = mem.structure.apply_proposal_once(proposal, "user:alice", "f2-create-node")
    node = mem.repo.get_node(applied["node_id"])
    issued = _issue(mem, node)
    executed = _exec(mem, issued["nonce"], node, execution_id="exec-f2-verified")
    assert executed["outcome"] == "EXECUTED"

    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope="all", now=NOW)
    case = RecoveryCaseBuilder.from_report(report)
    assert case.report_id == report.report_id and case.report_hash == report.report_hash
    assert case.assessment_status == report.status and case.assessment_coverage == report.coverage
    verified = [l for l in case.links if l["link_kind"] == "VERIFIED_LINK"]
    assert len(verified) == 2

    proposal_link = next(l for l in verified if l["domain"] == "proposal")
    assert proposal_link["correlation_key"] == {
        "proposal_id": proposal, "node_id": applied["node_id"],
    }
    tool_link = next(l for l in verified if l["domain"] == "tool")
    assert set(tool_link["correlation_key"]) == {"execution_id", "node_id", "authorization_ref"}
    assert tool_link["correlation_key"]["execution_id"] == "exec-f2-verified"
    assert tool_link["correlation_key"]["node_id"] == applied["node_id"]

    # 每个 VERIFIED_LINK 的键都原样来自该 finding 的显式 evidence_refs，不猜测额外关联。
    findings = {f["finding_id"]: f for f in report.findings}
    for link in verified:
        ev_refs = findings[link["finding_id"]]["evidence_refs"]
        for key, value in link["correlation_key"].items():
            assert ev_refs.get(key) == value
            assert value is not None and value != ""
    assert len({l["link_id"] for l in case.links}) == len(case.links)
    target_types = {t["type"] for t in case.primary_targets}
    assert {"proposal_id", "node_id", "execution_id", "authorization_ref"} <= target_types


# ---------------- F2-T05 ----------------
def test_f2_t05_duplicate_evidence_remains_ambiguous_never_merged_into_verified(tmp_path):
    mem = _new_mem(tmp_path / "t05.db")
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    executed = _exec(mem, issued["nonce"], node, execution_id="exec-f2-duplicate")
    with mem.db.transaction() as conn:
        row = conn.execute("SELECT * FROM knowledge_events WHERE id=?", (executed["event_id"],)).fetchone()
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_f2_duplicate_exec", row["event_type"], row["actor"], row["target_type"],
             row["target_id"], row["payload"], row["created_at"]),
        )
    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope="all", now=NOW)
    mismatch = _finding_by_class(report, "AUTHORIZATION_STATE_MISMATCH", "tool")
    assert mismatch["limit_reason"] == "DUPLICATE_EXECUTION_EVIDENCE"
    case = wf.build_case(report)
    tool_links = [l for l in case.links if l["domain"] == "tool"]
    assert len(tool_links) == 1
    link = tool_links[0]
    assert link["finding_id"] == mismatch["finding_id"]
    assert link["link_kind"] == "AMBIGUOUS_LINK"
    assert link["link_kind"] != "VERIFIED_LINK"
    # 两份重复事件证据都保留下来，未合并成一条“成功”执行。
    assert len(link["evidence_refs"]["event_ids"]) == 2
    assert {l["link_kind"] for l in case.links} == {"AMBIGUOUS_LINK"}


# ---------------- F2-T06 ----------------
def test_f2_t06_orphan_execution_evidence_kept_as_independent_finding_link(tmp_path):
    mem = _new_mem(tmp_path / "t06.db")
    _, node_ok = _setup_node(mem, title="F2 正常执行节点")
    _, node_orphan = _setup_node(mem, title="F2 孤立证据节点")
    issued = _issue(mem, node_ok)
    _exec(mem, issued["nonce"], node_ok, execution_id="exec-f2-ok")
    with mem.db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_f2_orphan", "NODE_DEPRECATED", "assistant", "node", node_orphan.id,
             json.dumps({
                 "reason": "orphan", "execution_id": "exec-f2-orphan", "tool": "deprecate_node",
                 "risk": "HIGH_LOCAL", "side_effect_scope": "INTERNAL_DB",
                 "executor": "assistant", "approved_by": "user:alice",
                 "domain_result": {"node_id": node_orphan.id, "node_status": "DEPRECATED",
                                   "node_version": node_orphan.version, "previous_status": "VALIDATED"},
             }, ensure_ascii=False), NOW.isoformat()),
        )
    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope="all", now=NOW)
    orphan = _finding_by_class(report, "AUTHORIZATION_STATE_MISMATCH", "tool")
    assert orphan["limit_reason"] == "ORPHAN_EXECUTION_EVIDENCE"
    case = wf.build_case(report)
    orphan_links = [l for l in case.links if l["link_kind"] == "ORPHAN_EVIDENCE"]
    assert len(orphan_links) == 1
    link = orphan_links[0]
    assert link["finding_id"] == orphan["finding_id"]
    assert link["correlation_key"]["execution_id"] == "exec-f2-orphan"
    verified = [l for l in case.links if l["link_kind"] == "VERIFIED_LINK"]
    assert len(verified) == 1 and verified[0]["finding_id"] != orphan["finding_id"]
    assert verified[0]["link_id"] != link["link_id"]
    assert all(l["correlation_key"].get("execution_id") != "exec-f2-orphan" for l in verified)


# ---------------- F2-T07 ----------------
def test_f2_t07_missing_link_keys_never_guessed_and_kept_explicit(tmp_path):
    mem = _new_mem(tmp_path / "t07.db")
    ev = _setup_evidence(mem)
    pid = "prop_f2_legacy_pending_with_node"
    mem.repo.insert_proposal(pid, "CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]},
                             "model:old", "PENDING")
    node = mem.nodes.create_node(**GOOD, evidence_ids=[ev.id], actor="model:old",
                                 meta={"proposal_id": pid})
    _, node2 = _setup_node(mem, title="F2 缺键事件节点")
    with mem.db.transaction() as conn:
        conn.execute(
            "INSERT INTO knowledge_events (id,event_type,actor,target_type,target_id,payload,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            ("evt_f2_noop_missing_exec", "TOOL_EXECUTION_NOOP", "assistant", "node", node2.id,
             json.dumps({"tool": "deprecate_node"}), NOW.isoformat()),
        )
    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope="all", now=NOW)
    case = wf.build_case(report)
    assert not any(l["link_kind"] == "VERIFIED_LINK" for l in case.links)
    # 旧 PENDING + 节点 meta 指向：只作为矛盾/不可证链接，不猜测为已验证写入。
    legacy_links = [l for l in case.links if l["classification"] in ("LEGACY_INCONSISTENT", "PROPOSAL_STATE_INCONSISTENT")]
    assert legacy_links and all(l["link_kind"] == "AMBIGUOUS_LINK" for l in legacy_links)
    # 缺少 execution_id 的 NOOP：明确 MISSING_LINK，correlation_key 不伪造，missing_keys 保留。
    missing_links = [l for l in case.links if l["link_kind"] == "MISSING_LINK"]
    assert missing_links
    noop_link = next(l for l in missing_links if l["finding_id"] ==
                     next(f["finding_id"] for f in report.findings
                          if f["target_id"] == "evt_f2_noop_missing_exec"))
    assert noop_link["correlation_key"] is None
    assert noop_link["missing_keys"] == ["persistent_binding_key"]
    assert "execution_id" not in json.dumps(noop_link.get("correlation_key"), ensure_ascii=False)


# ---------------- F2-T08 ----------------
def test_f2_t08_two_inspections_timeline_records_observation_only(tmp_path):
    mem = _new_mem(tmp_path / "t08.db")
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    executed = _exec(mem, issued["nonce"], node, execution_id="exec-f2-timeline")
    wf = RecoveryWorkflow(mem.db)
    r1 = wf.generate_report(scope="all", now=NOW)
    assert r1.status == "CLEAN_VERIFIED"
    with mem.db.transaction() as conn:
        row = conn.execute("SELECT payload FROM knowledge_events WHERE id=?", (executed["event_id"],)).fetchone()
        payload = json.loads(row["payload"])
        payload["approved_by"] = "user:mallory"
        conn.execute("UPDATE knowledge_events SET payload=? WHERE id=?",
                     (json.dumps(payload, ensure_ascii=False, sort_keys=True), executed["event_id"]))
    r2 = wf.generate_report(scope="all", now=NOW + timedelta(seconds=1))
    assert r2.status == "ISSUES_FOUND"
    assert _finding_by_class(r2, "AUTHORIZATION_STATE_MISMATCH", "tool")["limit_reason"] == "APPROVER_BINDING_MISMATCH"

    diff = compare_reports(r1, r2)
    assert diff.comparability == "COMPARABLE"
    assert diff.status_change == {
        "observation": "STATUS_CHANGED", "previous": "CLEAN_VERIFIED", "current": "ISSUES_FOUND",
    }
    assert any(c["change"] in ("APPEARED", "DISAPPEARED", "CHANGED") for c in diff.finding_changes)

    timeline = RecoveryTimeline()
    e1 = timeline.append_report(r1)
    e2 = timeline.append_report(r2)
    assert e1["observation"] == "FIRST_OBSERVED"
    assert e2["observation"] in (
        "OBSERVED_STATUS_CHANGE", "OBSERVED_FINDING_CHANGE",
        "OBSERVED_COVERAGE_CHANGE", "OBSERVED_LIMITATION_CHANGE",
        "OBSERVED_TEMPORAL_LIFECYCLE_CHANGE",
    )
    assert e2["observation"].startswith("OBSERVED_")
    assert e2["previous_report_id"] == r1.report_id and e2["report_id"] == r2.report_id
    assert e2["comparability"] == "COMPARABLE"
    assert e2["observed_status"] == "ISSUES_FOUND"
    assert e2["observed_delta"]["status_change"]["observation"] == "STATUS_CHANGED"
    serialized = json.dumps(e2, ensure_ascii=False).lower()
    for forbidden in ("illegal", "corruption", "corrupt", "rolled_back", "rollback", "damage", "fixed"):
        assert forbidden not in serialized, f"观察事件不应含业务/因果结论词: {forbidden}"
    assert "business_conclusion" not in e2 and "manual_reviews" not in e2
    e3 = timeline.append_report(r2)
    assert e3["observation"] == "NO_CHANGE"
    assert [e["event_id"] for e in timeline.events] == [e1["event_id"], e2["event_id"], e3["event_id"]]


# ---------------- F2-T09 ----------------
def test_f2_t09_manual_review_observations_separated_from_original_report(tmp_path):
    mem = _new_mem(tmp_path / "t09.db")
    ev = _setup_evidence(mem)
    pid = mem.structure.propose_structure("CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "model:evo-f2")
    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope=f"proposal:{pid}", now=NOW)
    pending = _finding_by_class(report, "PENDING_UNVERIFIABLE_HISTORY", "proposal")
    before_report = report.to_dict()
    before_db = _snapshot_db(mem.db)
    store = InMemoryRecoveryArtifactStore()
    store.append_report(report)
    review = record_manual_review(
        store, report_id=report.report_id, finding_id=pending["finding_id"],
        reviewer="user:alice", reviewed_at=NOW + timedelta(minutes=1),
        review_status="FALSE_POSITIVE_REPORTED", reason="人工复核认为证据缺失原因需继续调查",
        evidence_refs=[{"finding_id": pending["finding_id"], "table": "knowledge_proposals"}],
    )
    verify_review(review)
    assert review.advisory_only is True and review.automatic is False
    assert review.executed_by_inspector is False
    assert review.supersedes_review_id is None
    assert _snapshot_db(mem.db) == before_db
    # 人工记录不覆盖原报告/finding，也不改变其分类。
    assert report.to_dict() == before_report == store.get_report(report.report_id).to_dict()
    assert _finding_by_class(report, "PENDING_UNVERIFIABLE_HISTORY", "proposal")["classification"] == \
        "PENDING_UNVERIFIABLE_HISTORY"
    assert verify_report(store.get_report(report.report_id)) is True
    view = wf.case_view(report, store)
    assert view["observation_only"] is True and view["business_state_modified"] is False
    assert view["observed"]["findings"] == before_report["findings"]
    assert view["observed"]["status"] == report.status == view["observed"]["status"]
    assert len(view["manual_reviews"]) == 1
    assert view["manual_reviews"][0]["review_id"] == review.review_id
    assert view["manual_reviews"][0]["review_status"] == "FALSE_POSITIVE_REPORTED"
    assert view["dispositions"]["automatic"] is False


# ---------------- F2-T10 ----------------
def test_f2_t10_append_only_reviews_supersedes_and_concurrent_fork_prevention(tmp_path):
    mem = _new_mem(tmp_path / "t10.db")
    _setup_node(mem)
    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope="all", now=NOW)
    store = InMemoryRecoveryArtifactStore()
    store.append_report(report)
    assert store.append_only is True
    assert not hasattr(store, "update_review") and not hasattr(store, "delete_review")

    r1 = record_manual_review(
        store, report_id=report.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=1), review_status="NO_ACTION",
        reason="首次人工核对", evidence_refs=[],
    )
    r2 = record_manual_review(
        store, report_id=report.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=2), review_status="NEEDS_MORE_EVIDENCE",
        reason="更正：需要补充证据", evidence_refs=[], supersedes_review_id=r1.review_id,
    )
    r3 = record_manual_review(
        store, report_id=report.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=3), review_status="CONFIRMED_FINDING",
        reason="再次更正：确认原始发现", evidence_refs=[], supersedes_review_id=r2.review_id,
    )
    assert r2.supersedes_review_id == r1.review_id
    assert r3.supersedes_review_id == r2.review_id
    assert [r.review_id for r in store.list_reviews()] == [r1.review_id, r2.review_id, r3.review_id]
    assert store.get_review(r1.review_id).to_dict() == store.get_review(r1.review_id).to_dict()

    # 重复 review_id 拒绝；缺失 target 拒绝；已分叉的 supersedes 拒绝。
    with pytest.raises(ReviewAlreadyExists):
        store.append_review(r1)
    r_missing = build_manual_review(
        report_id=report.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=4), review_status="NO_ACTION",
        reason="指向不存在记录", evidence_refs=[], supersedes_review_id="rev_does_not_exist",
    )
    with pytest.raises(ReviewSupersedesNotFound):
        store.append_review(r_missing)
    r_fork_seq = build_manual_review(
        report_id=report.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=4), review_status="NO_ACTION",
        reason="尝试并行替代同一记录", evidence_refs=[], supersedes_review_id=r2.review_id,
    )
    with pytest.raises(ReviewSupersedesConflict):
        store.append_review(r_fork_seq)

    # 并发请求同时替代同一记录：唯一身份 + 锁内条件追加，只允许一个成功。
    ra = build_manual_review(
        report_id=report.report_id, finding_id=None, reviewer="user:bob",
        reviewed_at=NOW + timedelta(minutes=5), review_status="NO_ACTION",
        reason="并发更正 A", evidence_refs=[], supersedes_review_id=r3.review_id,
    )
    rb = build_manual_review(
        report_id=report.report_id, finding_id=None, reviewer="user:carol",
        reviewed_at=NOW + timedelta(minutes=5), review_status="UNRECOVERABLE",
        reason="并发更正 B", evidence_refs=[], supersedes_review_id=r3.review_id,
    )
    assert ra.review_id != rb.review_id
    barrier = threading.Barrier(2)

    def race(rec):
        barrier.wait(timeout=5)
        try:
            store.append_review(rec)
            return ("ok", rec.review_id)
        except ReviewSupersedesConflict as exc:
            return ("conflict", exc.code)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(race, (ra, rb)))
    statuses = [s for s, _ in results]
    assert statuses.count("ok") == 1 and statuses.count("conflict") == 1
    assert [r.review_id for r in store.list_reviews()] == [
        r1.review_id, r2.review_id, r3.review_id,
        ra.review_id if statuses[0] == "ok" else rb.review_id,
    ]


# ---------------- F2-T11 ----------------
def test_f2_t11_manual_review_cannot_overwrite_report_and_mutations_rejected(tmp_path):
    mem = _new_mem(tmp_path / "t11.db")
    _setup_node(mem)
    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope="all", now=NOW)
    store = InMemoryRecoveryArtifactStore()
    store.append_report(report)
    original = report.to_dict()
    # 篡改报告字典但保留原身份/哈希 -> 校验失败，不可能借此覆盖。
    tampered = report.to_dict()
    tampered["status"] = "ISSUES_FOUND"
    with pytest.raises(ReportIntegrityError):
        RecoveryReportEnvelope.from_dict(tampered)
    with pytest.raises(ReportIntegrityError):
        store.append_report(tampered)
    # 对外返回的列表/字典都是拷贝，修改不会污染原报告。
    f = report.findings
    if f:
        f[0]["classification"] = "TAMPERED"
    report.summary["applied_verified"] = 999
    assert report.to_dict() == original
    record_manual_review(
        store, report_id=report.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=1), review_status="NO_ACTION",
        reason="人工核对不覆盖报告", evidence_refs=[],
    )
    assert store.get_report(report.report_id).to_dict() == original
    assert report.to_dict() == original
    assert len(store.list_reports()) == 1
    # 人工记录同样不可原地篡改，规范负载缺少明确 null 字段也不能通过校验。
    review = store.list_reviews(report_id=report.report_id)[0]
    review_dict = review.to_dict()
    review_dict["review_status"] = "UNRECOVERABLE"
    with pytest.raises(ReviewIntegrityError):
        ManualReviewRecord.from_dict(review_dict)
    review_missing_null = review.to_dict()
    review_missing_null.pop("supersedes_review_id")
    with pytest.raises(ReviewIntegrityError):
        ManualReviewRecord.from_dict(review_missing_null)
    with pytest.raises(ReviewValidationError):
        record_manual_review(
            store, report_id=report.report_id, finding_id="rfi_not_exists",
            reviewer="user:alice", reviewed_at=NOW + timedelta(minutes=2),
            review_status="NO_ACTION", reason="位置不存在的 finding", evidence_refs=[],
        )
    assert store.get_report(report.report_id).to_dict() == original


# ---------------- F2-T12 ----------------
def test_f2_t12_manual_review_and_artifact_store_never_touch_domain_tables(tmp_path, monkeypatch):
    mem = _new_mem(tmp_path / "t12.db")
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    _exec(mem, issued["nonce"], node, execution_id="exec-f2-t12")
    before_rows = _snapshot_db(mem.db)
    before_sha = _file_sha(mem.db.path)
    wf = RecoveryWorkflow(mem.db)
    report, trace, checks = _trace_generate(wf, monkeypatch, scope="all", now=NOW)
    assert checks and all(checks)
    _assert_readonly_trace(trace)
    store = InMemoryRecoveryArtifactStore()
    pub = publish_report(report, store)
    assert pub.persistence_status == "PERSISTED" and pub.persisted is True
    record_manual_review(
        store, report_id=report.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=1), review_status="NO_ACTION",
        reason="只追加制品，不写领域表", evidence_refs=[],
    )
    timeline = RecoveryTimeline()
    timeline.append_report(report)
    wf.case_view(report, store)
    disposition_for_report(report)
    assert _snapshot_db(mem.db) == before_rows
    assert _file_sha(mem.db.path) == before_sha
    table_names = set(_snapshot_db(mem.db))
    assert not [t for t in table_names if t.startswith(("recovery_", "f2_"))]


# ---------------- F2-T13 ----------------
def test_f2_t13_unrecoverable_items_have_explicit_manual_boundaries(tmp_path):
    mem = _new_mem(tmp_path / "t13.db")
    ev = _setup_evidence(mem)
    pid = mem.structure.propose_structure("CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "model:evo-f2")
    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope=f"proposal:{pid}", now=NOW)
    finding = _finding_by_class(report, "PENDING_UNVERIFIABLE_HISTORY", "proposal")
    disp = disposition_for_report(report)
    assert disp["automatic"] is False and disp["executed_by_inspector"] is False
    item = next(i for i in disp["items"] if i["finding_id"] == finding["finding_id"])
    assert item["disposition"] == "INSUFFICIENT_EVIDENCE"
    assert item["manual_review_scope"] == "MANUAL_DOMAIN_CHECK"
    assert item["requires_user_action"] is True
    assert item["automatic"] is False and item["executed_by_inspector"] is False
    assert disp["limitations_boundary"]
    assert all(x["automatic"] is False and x["executed_by_inspector"] is False
               for x in disp["limitations_boundary"])
    # 设计表中的其他处置语义显式可核验（无任何自动重试/修复/重新审批）。
    assert disposition_for_finding({"classification": "APPLY_FAILED_NO_CHANGE"})["disposition"] == \
        "MANUAL_RETRY_NEW_ATTEMPT"
    assert disposition_for_finding({"classification": "AUTHORIZATION_STATE_MISMATCH"})["disposition"] == \
        "MANUAL_DOMAIN_CHECK"
    assert disposition_for_finding({"classification": "LEGACY_UNVERIFIABLE"})["disposition"] == \
        "INSUFFICIENT_EVIDENCE"
    unknown = disposition_for_finding({"classification": "SOMETHING_UNKNOWN"})
    assert unknown["disposition"] == "UNRECOVERABLE_OR_MANUAL_ESCALATION"
    assert unknown["automatic"] is False and unknown["executed_by_inspector"] is False


# ---------------- F2-T14 ----------------
def test_f2_t14_workflow_has_no_automatic_recovery_execution_sentinel(tmp_path, monkeypatch):
    mem = _new_mem(tmp_path / "t14.db")
    ev = _setup_evidence(mem)
    pid = mem.structure.propose_structure("CREATE_NODE", {**GOOD, "evidence_ids": [ev.id]}, "model:evo-f2")

    def forbidden(*args, **kwargs):
        raise AssertionError("F2 workflow 不得调用写/执行/审批/消费入口")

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

    wf = RecoveryWorkflow(mem.db)
    report = wf.generate_report(scope="all", now=NOW)
    case = wf.build_case(report)
    assert case.report_id == report.report_id
    diff = compare_reports(report, report)
    assert diff.comparability == "COMPARABLE"
    timeline = RecoveryTimeline()
    timeline.append_report(report)
    store = InMemoryRecoveryArtifactStore()
    pub = wf.inspect_and_publish(scope="all", now=NOW, store=store)
    assert pub.generation_status == "GENERATED" and pub.persistence_status == "PERSISTED"
    record_manual_review(
        store, report_id=pub.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=1), review_status="MANUAL_ACTION_RECOMMENDED",
        reason="仅人工建议，不自动执行", evidence_refs=[],
    )
    view = wf.case_view(report, store)
    assert view["business_state_modified"] is False
    assert all(i["automatic"] is False and i["executed_by_inspector"] is False
               for i in view["dispositions"]["items"])
    assert all(r["advisory_only"] is True and r["automatic"] is False and
               r["executed_by_inspector"] is False for r in view["manual_reviews"])
    assert _finding_by_class(report, "PENDING_UNVERIFIABLE_HISTORY", "proposal")


# ---------------- F2-T15 ----------------
def test_f2_t15_real_research_db_remains_readonly_schema_v7_and_unverifiable():
    if not REAL_DB.exists():
        pytest.skip("真实研究库不存在")
    before_sha = _file_sha(REAL_DB)
    before_rows = _ro_snapshot(REAL_DB)
    assert before_sha == "e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad"
    assert {"knowledge_events", "knowledge_proposals", "knowledge_nodes"} <= set(before_rows)
    assert "tool_authorizations" not in before_rows
    with sqlite3.connect(f"file:{REAL_DB.resolve()}?mode=ro", uri=True) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 7
        assert conn.execute("SELECT COUNT(*) FROM knowledge_events").fetchone()[0] == 84
        assert conn.execute("SELECT COUNT(*) FROM knowledge_proposals").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM knowledge_nodes").fetchone()[0] == 42

    wf = RecoveryWorkflow(REAL_DB)
    report = wf.generate_report(scope="all", now=NOW)
    verify_report(report)
    assert report.schema_version == 7
    assert report.database_fingerprint == "dbf:sha256:" + report.snapshot_digest
    assert len(report.snapshot_digest) == 64
    assert report.status == "UNVERIFIABLE" and report.coverage == "UNVERIFIABLE"
    lim_codes = {l["code"] for l in report.limitations}
    assert {"SCHEMA_PRE_A2", "TABLE_MISSING_PRE_E1"} <= lim_codes
    case = wf.build_case(report)
    assert case.f1_snapshot_digest == report.snapshot_digest
    timeline = RecoveryTimeline()
    assert timeline.append_report(report)["observation"] == "FIRST_OBSERVED"
    store = InMemoryRecoveryArtifactStore()
    pub = publish_report(report, store)
    assert pub.generation_status == "GENERATED" and pub.persistence_status == "PERSISTED"
    review = record_manual_review(
        store, report_id=report.report_id, finding_id=None, reviewer="user:alice",
        reviewed_at=NOW + timedelta(minutes=1), review_status="INSUFFICIENT_EVIDENCE",
        reason="真实研究库缺少 E1 表，保持不可验证，不迁移不写入", evidence_refs=[],
    )
    assert review.advisory_only is True and review.automatic is False
    assert _file_sha(REAL_DB) == before_sha
    assert _ro_snapshot(REAL_DB) == before_rows
    with sqlite3.connect(f"file:{REAL_DB.resolve()}?mode=ro", uri=True) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 7
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "tool_authorizations" not in tables
        assert not [t for t in tables if t.startswith(("recovery_", "f2_"))]
        assert {t for t in tables if not t.startswith("sqlite_")} == set(before_rows)


# ---------------- 制品存储故障测试（附加） ----------------
class _FailingStore(InMemoryRecoveryArtifactStore):
    def append_report(self, report):
        raise ArtifactStoreError("模拟 append-only 制品存储不可用")


class _BrokenStore(InMemoryRecoveryArtifactStore):
    def append_report(self, report):
        raise OSError("模拟磁盘只读")


def test_f2_artifact_store_failure_distinguishes_generated_from_persisted(tmp_path):
    mem = _new_mem(tmp_path / "store_failure.db")
    _setup_node(mem)
    wf = RecoveryWorkflow(mem.db)
    expected = wf.generate_report(scope="all", now=NOW)
    failed_store = _FailingStore()
    result = wf.inspect_and_publish(scope="all", now=NOW, store=failed_store)
    assert result.report_id == expected.report_id and result.report_hash == expected.report_hash
    assert result.generation_status == "GENERATED"
    assert result.persistence_status == "PERSIST_FAILED"
    assert result.persisted is False
    assert result.error_code == "ARTIFACT_STORE_ERROR"
    assert result.report is not None and verify_report(result.report) is True
    assert failed_store.get_report(result.report_id) is None
    assert failed_store.list_reports() == []
    assert result.to_dict()["persisted"] is False
    assert result.to_dict()["generation_status"] == "GENERATED"

    broken = _BrokenStore()
    result2 = wf.inspect_and_publish(scope="all", now=NOW, store=broken)
    assert result2.generation_status == "GENERATED"
    assert result2.persistence_status == "PERSIST_FAILED" and result2.persisted is False
    assert result2.error_code == "ARTIFACT_STORE_WRITE_FAILED"
    assert broken.get_report(result2.report_id) is None

    # 未提供存储时也不能伪装已持久化。
    result3 = wf.inspect_and_publish(scope="all", now=NOW)
    assert result3.generation_status == "GENERATED"
    assert result3.persistence_status == "NOT_REQUESTED" and result3.persisted is False
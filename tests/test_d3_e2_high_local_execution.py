"""D3-E2：HIGH_LOCAL 授权消费、领域写入与持久领域事件原子化测试。

覆盖：
- 单一 WriteUnit：凭证消费 + 知识节点变更 + NODE_DEPRECATED 持久事件同事务提交；
- 绑定/执行者范围/过期/撤销/未知凭证/只读模式；
- 精确执行请求重放（含响应丢失、TTL 过后）返回已提交成功且零重执行；
- 同一凭证绑定不同执行请求（不同 execution_id / 参数 / executor）拒绝；
- 授权 UPDATE、领域 UPDATE、事件 INSERT 故障注入全表快照回滚后同 token 重试；
- 真实 SQLite 双线程同 token 并发只消费一次、单事件；
- 子进程真实崩溃（提交前 on-exit 未提交回滚；提交后 exit 防重放）；
- 领域幂等 already_applied、CONSUMED 无领域证据报 AUTHORIZATION_STATE_MISMATCH；
- 重启后 AuthorizationQuery 与 A4 AuditQueryAdapter 均可查持久记录。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognitive.audit_query_adapter import AuditQueryAdapter
from cognitive.service import OntoMeshMemory
from cognitive.tool_authorization import (
    AuthorizationAlreadyConsumed,
    AuthorizationBindingMismatch,
    AuthorizationCancelled,
    AuthorizationExpired,
    AuthorizationNotFound,
    AuthorizationReadOnlyError,
    AuthorizationValidationError,
    authorization_draft_hash,
)
from cognitive.tool_execution import (
    AuthorizedToolExecutor,
    LocalToolDescriptor,
    ToolArgsInvalid,
    ToolDescriptorInvalid,
    ToolExecutionError,
    ToolExecutionStateMismatch,
    ToolExecutorNotAllowed,
    ToolNotRegistered,
    ToolRiskNotSupported,
)
from core.config import Config
from core.types import KnowledgeEvent
from memory.database import Database
from memory.repository import utc_now

ROOT = Path(__file__).resolve().parent.parent
T0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)
T_INSIDE = T0 + timedelta(seconds=1)
T_EXPIRED = T0 + timedelta(seconds=300)
ARGS_REASON = "清理过期结论"


def _snapshot(db: Database) -> dict[str, list[tuple]]:
    with db.cursor() as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()]
        return {t: [tuple(row) for row in conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()]
                for t in tables}


def _row(db: Database, nonce: str):
    with db.cursor() as conn:
        return conn.execute("SELECT * FROM tool_authorizations WHERE nonce=?", (nonce,)).fetchone()


def _count(db: Database, table: str) -> int:
    with db.cursor() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _trace_conn(db: Database, monkeypatch) -> list[str]:
    trace: list[str] = []
    original = db._connect_raw

    def traced(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(db, "_connect_raw", traced)
    return trace


def _setup_node(mem, title="待废弃事实"):
    ev = mem.nodes.add_evidence("EXPERIMENT_LOG", f"e2/{uuid.uuid4().hex[:8]}",
                               excerpt="证据摘录", license="internal")
    node = mem.nodes.create_node("FACT", title, "事实正文", 0.8, [ev.id], actor="user")
    assert node.status == "VALIDATED"
    return ev, node


def _issue(mem, node, *, reason=ARGS_REASON, issued_by="user:alice", now=T0, ttl_seconds=300):
    return mem.tool_execution.issue_authorization(
        tool_name="deprecate_node",
        args={"node_id": node.id, "reason": reason},
        issued_by=issued_by, ttl_seconds=ttl_seconds, now=now,
    )


def _exec(mem, nonce, node, *, reason=ARGS_REASON, execution_id="exec-e2-1",
          executor="assistant", now=T_INSIDE):
    return mem.tool_execution.execute_authorized(
        nonce, tool_name="deprecate_node",
        args={"node_id": node.id, "reason": reason},
        execution_id=execution_id, executor=executor, now=now,
    )


def _trigger(db: Database, name: str, ddl: str) -> None:
    with db.transaction() as conn:
        conn.execute(f"CREATE TRIGGER {name} {ddl}")


def _drop_trigger(db: Database, name: str) -> None:
    with db.transaction() as conn:
        conn.execute(f"DROP TRIGGER IF EXISTS {name}")


def _custom_validate(args):
    if not isinstance(args, dict) or set(args) != {"node_id", "reason"}:
        raise ToolArgsInvalid("自定义工具参数必须且仅包含 node_id/reason")
    if not isinstance(args["node_id"], str) or not args["node_id"].strip():
        raise ToolArgsInvalid("node_id 必须非空")
    if not isinstance(args["reason"], str) or not args["reason"].strip():
        raise ToolArgsInvalid("reason 必须非空")


def _dummy_lookup(conn, execution_id, args, executor, approved_by):
    return None


def _unexpected_handler(conn, execution_id, args, executor, approved_by):
    raise AssertionError("该 handler 不应被调用")


def _make_descriptor(mem, *, name="custom_high", description="自定义本地高风险工具",
                     allowed=("assistant",), version=1, handler=None, lookup=None):
    def default_handler(conn, execution_id, args, executor, approved_by):
        return mem.nodes.deprecate_for_execution_in_tx(
            conn, args["node_id"], args["reason"],
            actor=executor, execution_id=execution_id, approved_by=approved_by,
        )

    return LocalToolDescriptor(
        name=name, description=description, risk="HIGH_LOCAL",
        side_effect_scope="INTERNAL_DB", allowed_executors=tuple(allowed),
        args_contract=("node_id", "reason"), arg_validator=_custom_validate,
        handler_in_tx=handler or default_handler,
        lookup_execution=lookup or _dummy_lookup, version=version,
    )


# ---------------- 1. 单一 WriteUnit + 持久领域事件 ----------------
def test_execute_deprecate_node_commits_authorization_domain_and_event_together(mem, monkeypatch):
    ev, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    before_counts = {t: _count(mem.db, t) for t in
                     ("evidence", "knowledge_nodes", "knowledge_events", "knowledge_proposals")}
    trace = _trace_conn(mem.db, monkeypatch)

    res = _exec(mem, nonce, node)
    assert res["outcome"] == "EXECUTED" and res["committed"] is True
    assert res["replayed"] is False and res["domain_changed"] is True
    assert res["already_applied"] is False
    assert res["execution_id"] == "exec-e2-1" and res["tool_name"] == "deprecate_node"
    assert res["risk"] == "HIGH_LOCAL" and res["side_effect_scope"] == "INTERNAL_DB"
    assert res["executor"] == "assistant" and res["approved_by"] == "user:alice"
    assert res["authorization_status"] == "CONSUMED"
    assert res["authorization_consumed_at"] == T_INSIDE.isoformat()
    assert res["event_id"].startswith("evt_") and res["event_id"]
    assert res["domain_result"]["node_id"] == node.id
    assert res["domain_result"]["node_status"] == "DEPRECATED"
    assert res["domain_result"]["previous_status"] == "VALIDATED"
    assert res["domain_result"]["event_id"] == res["event_id"]
    assert res["domain_result"]["event_type"] == "NODE_DEPRECATED"
    assert nonce not in json.dumps(res, ensure_ascii=False)
    # 原始敏感 reason 不在通用执行响应里回显（保存在领域事件 payload 内供领域溯源）。
    assert ARGS_REASON not in json.dumps(res, ensure_ascii=False)

    raw = _row(mem.db, nonce)
    assert raw["status"] == "CONSUMED"
    assert raw["consumed_execution_id"] == "exec-e2-1"
    assert raw["consumed_at"] == T_INSIDE.isoformat()
    auth_view = mem.authorization_query.get_authorization(nonce, now=T_INSIDE)
    assert auth_view["status"] == "CONSUMED" and auth_view["consumed_execution_id"] == "exec-e2-1"
    assert auth_view["issued_by"] == "user:alice"

    stored_node = mem.repo.get_node(node.id)
    assert stored_node is not None and stored_node.status == "DEPRECATED"
    revisions = mem.repo.list_revisions(node.id)
    assert len(revisions) == 1 and revisions[0]["actor"] == "assistant"
    events = [e for e in mem.repo.list_events(target_id=node.id) if e.event_type == "NODE_DEPRECATED"]
    assert len(events) == 1
    evt = events[0]
    assert evt.id == res["event_id"] and evt.actor == "assistant"
    assert evt.payload["reason"] == ARGS_REASON
    assert evt.payload["execution_id"] == "exec-e2-1"
    assert evt.payload["tool"] == "deprecate_node"
    assert evt.payload["risk"] == "HIGH_LOCAL"
    assert evt.payload["side_effect_scope"] == "INTERNAL_DB"
    assert evt.payload["executor"] == "assistant"
    assert evt.payload["approved_by"] == "user:alice"
    assert evt.payload["domain_result"]["node_status"] == "DEPRECATED"
    assert nonce not in json.dumps(evt.payload, ensure_ascii=False)
    assert _count(mem.db, "evidence") == before_counts["evidence"]
    assert _count(mem.db, "knowledge_nodes") == before_counts["knowledge_nodes"]
    assert _count(mem.db, "knowledge_proposals") == before_counts["knowledge_proposals"]
    assert _count(mem.db, "knowledge_events") == before_counts["knowledge_events"] + 1

    upper = [s.strip().upper() for s in trace]
    assert sum(s.startswith("BEGIN IMMEDIATE") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 1
    assert not any(s.startswith("ROLLBACK") for s in upper)
    assert any("UPDATE TOOL_AUTHORIZATIONS" in s for s in upper)
    assert any("UPDATE KNOWLEDGE_NODES" in s for s in upper)
    assert any("INSERT INTO KNOWLEDGE_EVENTS" in s for s in upper)
    assert not any(("EXECUTESCRIPT" in s or "CREATE TABLE" in s or "ALTER TABLE" in s or "PRAGMA" in s)
                   for s in upper)


def test_persistent_authorization_and_domain_event_queryable_after_restart(mem):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    res = _exec(mem, issued["nonce"], node)
    reopened = OntoMeshMemory(Config(db_path=mem.db.path))
    view = reopened.authorization_query.get_authorization(issued["nonce"], now=T_INSIDE)
    assert view["status"] == "CONSUMED" and view["consumed_execution_id"] == "exec-e2-1"
    assert view["consumed_at"] == T_INSIDE.isoformat() and view["issued_by"] == "user:alice"

    # A4 v1 只读查询适配器无需改动即可查询同一事务写入的持久知识事件。
    audit = AuditQueryAdapter(Database(mem.db.path, readonly=True))
    audit_ev = audit.get_event(f"knowledge:{res['event_id']}")
    assert audit_ev is not None
    assert audit_ev.event_type == "NODE_DEPRECATED" and audit_ev.actor == "assistant"
    assert audit_ev.persistence.value == "PERSISTED"
    assert audit_ev.details["execution_id"] == "exec-e2-1"
    assert audit_ev.details["domain_result"]["node_status"] == "DEPRECATED"


# ---------------- 2. 绑定/执行者/只读/输入校验 ----------------
def test_argument_tool_draft_and_descriptor_mismatch_zero_write(mem):
    _, node = _setup_node(mem)
    issued = _issue(mem, node, reason="原参数")
    nonce = issued["nonce"]
    before = _snapshot(mem.db)

    # 参数被修改
    with pytest.raises(AuthorizationBindingMismatch) as ei:
        _exec(mem, nonce, node, reason="篡改后的原因", execution_id="exec-bad-args")
    assert "args_hash" in ei.value.mismatches
    assert _snapshot(mem.db) == before
    assert _row(mem.db, nonce)["status"] == "ISSUED"

    # 同一 nonce 用于另一注册工具
    mem.tool_execution.register_tool(_make_descriptor(mem, name="other_tool"))
    with pytest.raises(AuthorizationBindingMismatch) as ei2:
        mem.tool_execution.execute_authorized(
            nonce, tool_name="other_tool", args={"node_id": node.id, "reason": "原参数"},
            execution_id="exec-other-tool", executor="assistant", now=T_INSIDE,
        )
    assert "tool_name" in ei2.value.mismatches
    assert _snapshot(mem.db) == before

    # descriptor 被修改（描述/version 改变 descriptor_hash）
    desc_v1 = _make_descriptor(mem, name="desc_tool", version=1)
    mem.tool_execution.register_tool(desc_v1)
    issued_desc = mem.tool_execution.issue_authorization(
        tool_name="desc_tool", args={"node_id": node.id, "reason": "原参数"},
        issued_by="user:alice", now=T0,
    )
    before_desc_fail = _snapshot(mem.db)
    other_mem = OntoMeshMemory(Config(db_path=mem.db.path), init_schema=False)
    other_exec = AuthorizedToolExecutor(other_mem, register_builtin=False)
    other_exec.register_tool(_make_descriptor(
        other_mem, name="desc_tool", version=2, description="已被替换的描述"
    ))
    with pytest.raises(AuthorizationBindingMismatch) as ei3:
        other_exec.execute_authorized(
            issued_desc["nonce"], tool_name="desc_tool",
            args={"node_id": node.id, "reason": "原参数"},
            execution_id="exec-desc-changed", executor="assistant", now=T_INSIDE,
        )
    assert "descriptor_hash" in ei3.value.mismatches
    assert _snapshot(mem.db) == before_desc_fail
    assert _row(mem.db, issued_desc["nonce"])["status"] == "ISSUED"

    # MEDIUM 凭证（带 draft_hash）不能被 E2 HIGH_LOCAL 执行入口消费；风险与草稿均不匹配。
    medium = mem.tool_authorizations.issue_authorization(
        tool_name="deprecate_node", risk="MEDIUM", side_effect_scope="INTERNAL_DB",
        args={"node_id": node.id, "reason": ARGS_REASON},
        draft_hash=authorization_draft_hash({"preview": "draft"}),
        descriptor_hash=mem.tool_execution.descriptor_hash("deprecate_node"),
        issued_by="confirmation:conf-1", now=T0,
    )
    before_medium = _snapshot(mem.db)
    with pytest.raises(AuthorizationBindingMismatch) as ei4:
        _exec(mem, medium["nonce"], node, execution_id="exec-medium")
    assert {"risk", "draft_hash"} <= set(ei4.value.mismatches)
    assert _snapshot(mem.db) == before_medium
    assert _row(mem.db, medium["nonce"])["status"] == "ISSUED"


def test_invalid_args_execution_id_and_unknown_credential_rejected(mem):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    before = _snapshot(mem.db)

    for bad_args in (
        {"node_id": node.id},
        {"node_id": node.id, "reason": "x", "extra": 1},
        {"node_id": "", "reason": "x"},
        {"node_id": "   ", "reason": "x"},
        {"node_id": node.id, "reason": ""},
        {"node_id": node.id, "reason": 123},
        "not-dict",
    ):
        with pytest.raises(ToolArgsInvalid):
            mem.tool_execution.execute_authorized(
                nonce, tool_name="deprecate_node", args=bad_args,
                execution_id="exec-bad-args", executor="assistant", now=T_INSIDE,
            )
        assert _snapshot(mem.db) == before

    for bad_exec_id in ("", "   ", None, 123):
        with pytest.raises(AuthorizationValidationError):
            _exec(mem, nonce, node, execution_id=bad_exec_id)
        assert _snapshot(mem.db) == before

    with pytest.raises(AuthorizationNotFound):
        _exec(mem, "auth_forged", node)
    assert _snapshot(mem.db) == before
    assert _row(mem.db, nonce)["status"] == "ISSUED"


def test_executor_and_authorization_scope_validated(mem):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    before = _snapshot(mem.db)

    for bad_executor in ("model:qwen", "system", "", "   ", "user:", "assistant x", None):
        with pytest.raises(ToolExecutorNotAllowed):
            _exec(mem, nonce, node, executor=bad_executor)
        assert _snapshot(mem.db) == before
        assert _row(mem.db, nonce)["status"] == "ISSUED"

    # 自定义工具的执行者范围仅允许 user:alice；assistant 不得调用，也未消费凭证。
    desc = _make_descriptor(mem, name="user_only_tool", allowed=("user:alice",))
    mem.tool_execution.register_tool(desc)
    custom = mem.tool_execution.issue_authorization(
        tool_name="user_only_tool", args={"node_id": node.id, "reason": "只在用户执行范围"},
        issued_by="user:bob", now=T0,
    )
    with pytest.raises(ToolExecutorNotAllowed):
        mem.tool_execution.execute_authorized(
            custom["nonce"], tool_name="user_only_tool",
            args={"node_id": node.id, "reason": "只在用户执行范围"},
            execution_id="exec-scope-1", executor="assistant", now=T_INSIDE,
        )
    assert _row(mem.db, custom["nonce"])["status"] == "ISSUED"
    ok = mem.tool_execution.execute_authorized(
        custom["nonce"], tool_name="user_only_tool",
        args={"node_id": node.id, "reason": "只在用户执行范围"},
        execution_id="exec-scope-2", executor="user:alice", now=T_INSIDE,
    )
    assert ok["outcome"] == "EXECUTED" and ok["executor"] == "user:alice"
    assert ok["approved_by"] == "user:bob"
    dep_event = [e for e in mem.repo.list_events(target_id=node.id)
                 if e.event_type == "NODE_DEPRECATED"][-1]
    assert dep_event.actor == "user:alice" and dep_event.payload["approved_by"] == "user:bob"


def test_expired_and_cancelled_credentials_cannot_execute_and_are_distinguishable(mem):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    before = _snapshot(mem.db)

    with pytest.raises(AuthorizationExpired):
        _exec(mem, nonce, node, now=T_EXPIRED, execution_id="exec-expired")
    assert _snapshot(mem.db) == before
    row = _row(mem.db, nonce)
    assert row["status"] == "ISSUED"
    view_expired = mem.authorization_query.get_authorization(nonce, now=T_EXPIRED)
    assert view_expired["status"] == "ISSUED" and view_expired["effective_status"] == "EXPIRED"
    assert view_expired["expired"] is True

    # 过期后显式撤销是允许的；查询应区分“主动撤销”和“逻辑过期”，执行仍拒绝。
    cancelled = mem.tool_authorizations.cancel_authorization(
        nonce, "user:alice", reason="过期后主动撤销", now=T_EXPIRED + timedelta(seconds=1)
    )
    assert cancelled["status"] == "CANCELLED"
    after_cancel = _snapshot(mem.db)
    view_cancelled = mem.authorization_query.get_authorization(nonce, now=T_EXPIRED + timedelta(seconds=2))
    assert view_cancelled["status"] == "CANCELLED" and view_cancelled["effective_status"] == "CANCELLED"
    assert view_cancelled["expired"] is False
    with pytest.raises(AuthorizationCancelled):
        _exec(mem, nonce, node, now=T_INSIDE, execution_id="exec-cancelled")
    assert _snapshot(mem.db) == after_cancel

    # 有效期内撤销也立即拒绝执行。
    issued2 = _issue(mem, node, reason="另一原因")
    mem.tool_authorizations.cancel_authorization(issued2["nonce"], "user:bob", reason="主动取消", now=T_INSIDE)
    before2 = _snapshot(mem.db)
    with pytest.raises(AuthorizationCancelled):
        _exec(mem, issued2["nonce"], node, reason="另一原因", execution_id="exec-cancelled-2")
    assert _snapshot(mem.db) == before2


def test_readonly_execution_rejected_before_any_transaction_and_token_preserved(tmp_path):
    writable = OntoMeshMemory(Config(db_path=tmp_path / "e2_ro.db"))
    _, node = _setup_node(writable)
    issued = _issue(writable, node)
    nonce = issued["nonce"]
    before_rows = _snapshot(writable.db)
    before_hash = hashlib.sha256(Path(writable.db.path).read_bytes()).hexdigest()

    ro_db = Database(writable.db.path, readonly=True)
    fake_mem = SimpleNamespace(db=ro_db)  # 若进入 handler 会因缺少 nodes 失败，证明更早拒绝
    ro_exec = AuthorizedToolExecutor(fake_mem, register_builtin=True)
    trace: list[str] = []
    original = ro_db._connect_raw

    def traced(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_trace_callback(trace.append)
        return conn

    ro_db._connect_raw = traced
    try:
        with pytest.raises(AuthorizationReadOnlyError):
            ro_exec.execute_authorized(
                nonce, tool_name="deprecate_node",
                args={"node_id": node.id, "reason": ARGS_REASON},
                execution_id="exec-ro", executor="assistant", now=T_INSIDE,
            )
    finally:
        ro_db._connect_raw = original
    assert trace == []  # 连只读连接都未打开，更没有写事务/handler
    assert _snapshot(writable.db) == before_rows
    assert hashlib.sha256(Path(writable.db.path).read_bytes()).hexdigest() == before_hash
    assert _row(writable.db, nonce)["status"] == "ISSUED"

    # 原 ISSUED 凭证未被消费/撤销，随后在合法可写上下文可按原参数执行。
    ok = _exec(writable, nonce, node)
    assert ok["outcome"] == "EXECUTED" and ok["authorization_status"] == "CONSUMED"


# ---------------- 3. 重放与失败注入 ----------------
def test_exact_execution_replay_returns_committed_success_without_reexecution(mem, monkeypatch):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    calls = {"count": 0}
    original = mem.nodes.deprecate_for_execution_in_tx

    def counted(*args, **kwargs):
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mem.nodes, "deprecate_for_execution_in_tx", counted)
    first = _exec(mem, nonce, node)
    assert first["outcome"] == "EXECUTED" and calls["count"] == 1
    after_commit = _snapshot(mem.db)

    # 提交成功后“响应丢失”，TTL 已过仍重试完全相同的执行请求：返回已提交成功，
    # 不重新执行 handler、不写库、不把第一次成功报告成失败。
    replay = _exec(mem, nonce, node, now=T0 + timedelta(days=1))
    assert replay["outcome"] == "REPLAYED" and replay["committed"] is True
    assert replay["replayed"] is True and replay["domain_changed"] is False
    assert replay["already_applied"] is True
    assert replay["authorization_status"] == "CONSUMED"
    assert replay["event_id"] == first["event_id"]
    assert replay["domain_result"] == first["domain_result"]
    assert replay["authorization_consumed_at"] == first["authorization_consumed_at"]
    assert calls["count"] == 1
    assert _snapshot(mem.db) == after_commit

    # 同一凭证绑定不同 execution_id：拒绝 APPROVAL_REUSED，零写入。
    with pytest.raises(AuthorizationAlreadyConsumed) as ei:
        _exec(mem, nonce, node, execution_id="exec-different-request")
    assert ei.value.code == "APPROVAL_REUSED"
    assert calls["count"] == 1 and _snapshot(mem.db) == after_commit

    # 同一 execution_id 但参数被改：绑定不匹配，零写入。
    with pytest.raises(AuthorizationBindingMismatch) as ei2:
        _exec(mem, nonce, node, reason="换了参数", execution_id="exec-e2-1")
    assert "args_hash" in ei2.value.mismatches
    assert calls["count"] == 1 and _snapshot(mem.db) == after_commit

    # 同一 execution_id 但执行者不同（仍在授权范围内）：与已提交执行记录不一致，拒绝。
    with pytest.raises(ToolExecutionStateMismatch) as ei3:
        _exec(mem, nonce, node, executor="user:alice", execution_id="exec-e2-1")
    assert ei3.value.code == "AUTHORIZATION_STATE_MISMATCH"
    assert calls["count"] == 1 and _snapshot(mem.db) == after_commit


def test_consumed_without_domain_evidence_is_state_mismatch_not_success(mem):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    # 人工模拟不一致：凭证被标 CONSUMED，但领域仍是 VALIDATED 且无对应持久事件。
    with mem.db.write_unit() as unit:
        unit.conn.execute(
            """UPDATE tool_authorizations
               SET status='CONSUMED', consumed_execution_id='exec-orphan',
                   consumed_at=?
               WHERE nonce=?""",
            (T_INSIDE.isoformat(), nonce),
        )
    before = _snapshot(mem.db)
    with pytest.raises(ToolExecutionStateMismatch) as ei:
        _exec(mem, nonce, node, execution_id="exec-orphan")
    assert ei.value.code == "AUTHORIZATION_STATE_MISMATCH"
    assert _snapshot(mem.db) == before
    assert mem.repo.get_node(node.id).status == "VALIDATED"


def test_already_deprecated_domain_noop_is_idempotent_and_replayable(mem):
    _, node = _setup_node(mem)
    mem.nodes.deprecate(node.id, "旧路径先废弃", actor="user")
    prior_events = [e for e in mem.repo.list_events(target_id=node.id)
                    if e.event_type == "NODE_DEPRECATED"]
    assert len(prior_events) == 1
    prior_revisions = len(mem.repo.list_revisions(node.id))
    before_exec = _snapshot(mem.db)

    issued = _issue(mem, node, reason="再次授权废弃已废弃节点")
    res = _exec(mem, issued["nonce"], node, reason="再次授权废弃已废弃节点",
                execution_id="exec-noop")
    assert res["outcome"] == "NOOP" and res["committed"] is True
    assert res["replayed"] is False and res["domain_changed"] is False
    assert res["already_applied"] is True
    assert res["authorization_status"] == "CONSUMED"
    assert res["event_id"] != prior_events[0].id
    assert res["domain_result"]["node_status"] == "DEPRECATED"
    assert res["domain_result"]["event_id"] == res["event_id"]
    # 旧 NODE_DEPRECATED 仍只有一条；noop 追加一条绑定 execution_id 的持久执行证据。
    dep_events = [e for e in mem.repo.list_events(target_id=node.id)
                  if e.event_type == "NODE_DEPRECATED"]
    noop_events = [e for e in mem.repo.list_events(target_id=node.id)
                   if e.event_type == "TOOL_EXECUTION_NOOP"]
    assert len(dep_events) == 1 and len(noop_events) == 1
    assert noop_events[0].id == res["event_id"]
    assert noop_events[0].payload["execution_id"] == "exec-noop"
    assert noop_events[0].payload["executor"] == "assistant"
    assert len(mem.repo.list_revisions(node.id)) == prior_revisions
    assert _row(mem.db, issued["nonce"])["status"] == "CONSUMED"
    after_exec = _snapshot(mem.db)
    # 节点与修订不变；事件仅新增 noop 执行证据一条；授权行 CONSUMED。
    assert after_exec["knowledge_nodes"] == before_exec["knowledge_nodes"]
    assert len(after_exec["knowledge_events"]) == len(before_exec["knowledge_events"]) + 1
    assert after_exec["knowledge_node_revisions"] == before_exec["knowledge_node_revisions"]

    replay = _exec(mem, issued["nonce"], node, reason="再次授权废弃已废弃节点",
                   execution_id="exec-noop", now=T0 + timedelta(days=1))
    assert replay["outcome"] == "REPLAYED" and replay["committed"] is True
    assert replay["event_id"] == res["event_id"]
    assert replay["domain_result"] == res["domain_result"]
    assert _snapshot(mem.db) == after_exec

    # noop 重放也校验执行者：同一 execution_id 换执行者必须拒绝，零写入。
    with pytest.raises(ToolExecutionStateMismatch):
        _exec(mem, issued["nonce"], node, reason="再次授权废弃已废弃节点",
              execution_id="exec-noop", executor="user:alice")
    assert _snapshot(mem.db) == after_exec


@pytest.mark.parametrize("inject_kind", ["auth_update", "domain_update", "event_insert"])
def test_fault_injection_rolls_back_all_and_same_token_retry_succeeds(mem, inject_kind):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    before = _snapshot(mem.db)
    if inject_kind == "auth_update":
        _trigger(mem.db, "trg_e2_fail",
                 "BEFORE UPDATE ON tool_authorizations WHEN NEW.status='CONSUMED' "
                 "BEGIN SELECT RAISE(ABORT, 'injected auth update'); END")
    elif inject_kind == "domain_update":
        _trigger(mem.db, "trg_e2_fail",
                 f"BEFORE UPDATE ON knowledge_nodes WHEN NEW.status='DEPRECATED' "
                 f"BEGIN SELECT RAISE(ABORT, 'injected domain update'); END")
    else:
        _trigger(mem.db, "trg_e2_fail",
                 "BEFORE INSERT ON knowledge_events WHEN NEW.event_type='NODE_DEPRECATED' "
                 "BEGIN SELECT RAISE(ABORT, 'injected event insert'); END")

    with pytest.raises(sqlite3.IntegrityError):
        _exec(mem, nonce, node, execution_id=f"exec-fail-{inject_kind}")
    assert _snapshot(mem.db) == before
    row = _row(mem.db, nonce)
    assert row["status"] == "ISSUED" and row["consumed_execution_id"] == ""
    assert mem.repo.get_node(node.id).status == "VALIDATED"
    assert _count(mem.db, "knowledge_node_revisions") == 0
    assert not [e for e in mem.repo.list_events(target_id=node.id)
                if e.event_type == "NODE_DEPRECATED"]

    _drop_trigger(mem.db, "trg_e2_fail")
    retry = _exec(mem, nonce, node, execution_id=f"exec-fail-{inject_kind}")
    assert retry["outcome"] == "EXECUTED" and retry["committed"] is True
    assert _row(mem.db, nonce)["status"] == "CONSUMED"
    assert mem.repo.get_node(node.id).status == "DEPRECATED"
    assert len([e for e in mem.repo.list_events(target_id=node.id)
                if e.event_type == "NODE_DEPRECATED"]) == 1


def test_domain_missing_target_rolls_back_consumption(mem):
    _, node = _setup_node(mem)
    issued = _issue(mem, node, reason="目标稍后删除")
    # 直接构造一个指向不存在节点的合法授权，handler 抛 KeyError 时必须回滚授权消费。
    missing_nonce = mem.tool_authorizations.issue_authorization(
        tool_name="deprecate_node", risk="HIGH_LOCAL", side_effect_scope="INTERNAL_DB",
        args={"node_id": "kn_missing_xyz", "reason": "不存在"},
        draft_hash="", descriptor_hash=mem.tool_execution.descriptor_hash("deprecate_node"),
        issued_by="user:alice", now=T0,
    )
    before = _snapshot(mem.db)
    with pytest.raises(KeyError):
        mem.tool_execution.execute_authorized(
            missing_nonce["nonce"], tool_name="deprecate_node",
            args={"node_id": "kn_missing_xyz", "reason": "不存在"},
            execution_id="exec-missing", executor="assistant", now=T_INSIDE,
        )
    assert _snapshot(mem.db) == before
    assert _row(mem.db, missing_nonce["nonce"])["status"] == "ISSUED"
    assert _row(mem.db, issued["nonce"])["status"] == "ISSUED"


# ---------------- 4. 并发 ----------------
def test_concurrent_same_token_different_execution_ids_only_one_executes(mem, monkeypatch):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    barrier = threading.Barrier(2)
    original_write_unit = mem.db.write_unit
    write_conns: list[tuple[int, int]] = []
    original_connect = mem.db._connect_raw
    calls = {"count": 0}
    count_lock = threading.Lock()
    original_handler = mem.nodes.deprecate_for_execution_in_tx

    def traced_connect(isolation_level=""):
        conn = original_connect(isolation_level)
        if isolation_level is None:
            write_conns.append((threading.get_ident(), id(conn)))
        return conn

    @contextmanager
    def barrier_write_unit():
        barrier.wait(timeout=10)
        with original_write_unit() as unit:
            yield unit

    def counted_handler(*args, **kwargs):
        with count_lock:
            calls["count"] += 1
        return original_handler(*args, **kwargs)

    monkeypatch.setattr(mem.db, "_connect_raw", traced_connect)
    monkeypatch.setattr(mem.db, "write_unit", barrier_write_unit)
    monkeypatch.setattr(mem.nodes, "deprecate_for_execution_in_tx", counted_handler)

    def call(execution_id: str):
        try:
            return ("ok", _exec(mem, nonce, node, execution_id=execution_id))
        except Exception as exc:  # noqa: BLE001
            return ("err", type(exc).__name__, getattr(exc, "code", None), str(exc))

    with ThreadPoolExecutor(max_workers=2) as ex:
        out = list(ex.map(call, ["exec-conc-a", "exec-conc-b"]))
    oks = [x for x in out if x[0] == "ok"]
    errs = [x for x in out if x[0] == "err"]
    assert len(oks) == 1 and len(errs) == 1
    assert errs[0][1] == "AuthorizationAlreadyConsumed" and errs[0][2] == "APPROVAL_REUSED"
    winner = oks[0][1]
    assert winner["outcome"] == "EXECUTED" and winner["committed"] is True
    assert calls["count"] == 1
    assert len({tid for tid, _ in write_conns}) == 2
    assert len({cid for _, cid in write_conns}) >= 2
    row = _row(mem.db, nonce)
    assert row["status"] == "CONSUMED"
    assert row["consumed_execution_id"] == winner["execution_id"]
    assert row["consumed_execution_id"] in {"exec-conc-a", "exec-conc-b"}
    events = [e for e in mem.repo.list_events(target_id=node.id)
              if e.event_type == "NODE_DEPRECATED"]
    assert len(events) == 1 and events[0].payload["execution_id"] == winner["execution_id"]
    assert len(mem.repo.list_revisions(node.id)) == 1


def test_concurrent_exact_same_execution_request_one_executes_one_replays(mem, monkeypatch):
    _, node = _setup_node(mem)
    issued = _issue(mem, node)
    nonce = issued["nonce"]
    barrier = threading.Barrier(2)
    original_write_unit = mem.db.write_unit
    calls = {"count": 0}
    lock = threading.Lock()
    original_handler = mem.nodes.deprecate_for_execution_in_tx

    @contextmanager
    def barrier_write_unit():
        barrier.wait(timeout=10)
        with original_write_unit() as unit:
            yield unit

    def counted_handler(*args, **kwargs):
        with lock:
            calls["count"] += 1
        return original_handler(*args, **kwargs)

    monkeypatch.setattr(mem.db, "write_unit", barrier_write_unit)
    monkeypatch.setattr(mem.nodes, "deprecate_for_execution_in_tx", counted_handler)

    def call(_):
        return _exec(mem, nonce, node, execution_id="exec-concurrent-exact")

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(call, range(2)))
    assert all(r["committed"] is True for r in results)
    assert {r["outcome"] for r in results} == {"EXECUTED", "REPLAYED"}
    assert calls["count"] == 1
    assert len([e for e in mem.repo.list_events(target_id=node.id)
                if e.event_type == "NODE_DEPRECATED"]) == 1
    assert len(mem.repo.list_revisions(node.id)) == 1
    replayed = [r for r in results if r["outcome"] == "REPLAYED"][0]
    executed = [r for r in results if r["outcome"] == "EXECUTED"][0]
    assert replayed["event_id"] == executed["event_id"]
    assert replayed["domain_result"] == executed["domain_result"]


# ---------------- 5. 真实进程退出：提交前崩溃 / 提交后响应丢失 ----------------
def test_crash_before_commit_rolls_back_and_same_token_can_retry(tmp_path):
    mem = OntoMeshMemory(Config(db_path=tmp_path / "crash_before.db"))
    _, node = _setup_node(mem)
    meta = dict(
        name="crash_tool", description="测试提交前崩溃工具", risk="HIGH_LOCAL",
        side_effect_scope="INTERNAL_DB", allowed_executors=("assistant",),
        args_contract=("node_id", "reason"), version=1,
    )
    parent_exec = AuthorizedToolExecutor(mem, register_builtin=False)
    parent_exec.register_tool(LocalToolDescriptor(
        **meta, arg_validator=_custom_validate,
        handler_in_tx=_unexpected_handler, lookup_execution=_dummy_lookup,
    ))
    issued = parent_exec.issue_authorization(
        tool_name="crash_tool", args={"node_id": node.id, "reason": "提交前崩溃"},
        issued_by="user:alice", now=T0,
    )
    nonce = issued["nonce"]
    before = _snapshot(mem.db)
    child_script = r"""
import os, sys
from pathlib import Path
from cognitive.service import OntoMeshMemory
from core.config import Config
from cognitive.tool_execution import AuthorizedToolExecutor, LocalToolDescriptor, ToolArgsInvalid

def validate(args):
    if not isinstance(args, dict) or set(args) != {"node_id", "reason"}:
        raise ToolArgsInvalid("bad args")
    if not isinstance(args["node_id"], str) or not args["node_id"].strip():
        raise ToolArgsInvalid("bad node")
    if not isinstance(args["reason"], str) or not args["reason"].strip():
        raise ToolArgsInvalid("bad reason")

def crash_handler(conn, execution_id, args, executor, approved_by):
    # 在 WriteUnit 内已经写入部分领域状态与事件，然后在提交前真实退出进程。
    conn.execute(
        "UPDATE knowledge_nodes SET title='PARTIAL_BEFORE_CRASH' WHERE id=?",
        (args["node_id"],),
    )
    conn.execute(
        "INSERT INTO knowledge_events (id, event_type, actor, target_type, target_id, payload, created_at) "
        "VALUES ('evt_crash_partial', 'CRASH_PARTIAL', ?, 'node', ?, '{}', ?)",
        (executor, args["node_id"], "2026-12-22T10:00:01+00:00"),
    )
    os._exit(17)

def dummy_lookup(conn, execution_id, args, executor, approved_by):
    return None

mem = OntoMeshMemory(Config(db_path=Path(sys.argv[1])))
ex = AuthorizedToolExecutor(mem, register_builtin=False)
ex.register_tool(LocalToolDescriptor(
    name="crash_tool", description="测试提交前崩溃工具", risk="HIGH_LOCAL",
    side_effect_scope="INTERNAL_DB", allowed_executors=("assistant",),
    args_contract=("node_id", "reason"), arg_validator=validate,
    handler_in_tx=crash_handler, lookup_execution=dummy_lookup, version=1,
))
ex.execute_authorized(
    sys.argv[2], tool_name="crash_tool",
    args={"node_id": sys.argv[3], "reason": "提交前崩溃"},
    execution_id=sys.argv[4], executor="assistant", now=sys.argv[5],
)
os._exit(0)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_script, str(mem.db.path), nonce, node.id,
         "exec-crash-before", T_INSIDE.isoformat()],
        cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 17, proc.stderr
    assert _snapshot(mem.db) == before
    row = _row(mem.db, nonce)
    assert row["status"] == "ISSUED" and row["consumed_execution_id"] == ""
    assert mem.repo.get_node(node.id).status == "VALIDATED"
    assert len(mem.repo.list_revisions(node.id)) == 0
    assert _count(mem.db, "knowledge_events") == len(before["knowledge_events"])

    # 父进程用相同注册元数据/相同 token 显式重试成功（handler 正常写领域事件）。
    calls = {"count": 0}

    def normal_handler(conn, execution_id, args, executor, approved_by):
        calls["count"] += 1
        event_id = f"evt_custom_{uuid.uuid4().hex[:8]}"
        mem.repo.add_event(KnowledgeEvent(
            id=event_id, event_type="CUSTOM_APPLIED", actor=executor,
            target_type="node", target_id=args["node_id"],
            payload={"execution_id": execution_id, "approved_by": approved_by},
            created_at=utc_now(),
        ), conn=conn)
        return {
            "domain_changed": True, "already_applied": False,
            "event_id": event_id, "event_type": "CUSTOM_APPLIED",
            "domain_result": {"node_id": args["node_id"], "applied": True},
        }

    retry_exec = AuthorizedToolExecutor(mem, register_builtin=False)
    retry_exec.register_tool(LocalToolDescriptor(
        **meta, arg_validator=_custom_validate,
        handler_in_tx=normal_handler, lookup_execution=_dummy_lookup,
    ))
    retry = retry_exec.execute_authorized(
        nonce, tool_name="crash_tool", args={"node_id": node.id, "reason": "提交前崩溃"},
        execution_id="exec-crash-before", executor="assistant", now=T_INSIDE,
    )
    assert retry["outcome"] == "EXECUTED" and retry["committed"] is True
    assert calls["count"] == 1
    assert _row(mem.db, nonce)["status"] == "CONSUMED"
    assert _row(mem.db, nonce)["consumed_execution_id"] == "exec-crash-before"
    assert len([e for e in mem.repo.list_events(target_id=node.id)
                if e.event_type == "CUSTOM_APPLIED"]) == 1


def test_commit_success_process_exit_response_lost_replays_success_without_reexecution(tmp_path):
    mem = OntoMeshMemory(Config(db_path=tmp_path / "crash_after.db"))
    _, node = _setup_node(mem)
    issued = _issue(mem, node, reason="响应丢失测试")
    nonce = issued["nonce"]
    child_script = r"""
import os, sys
from pathlib import Path
from cognitive.service import OntoMeshMemory
from core.config import Config
from cognitive.tool_execution import AuthorizedToolExecutor

mem = OntoMeshMemory(Config(db_path=Path(sys.argv[1])))
ex = AuthorizedToolExecutor(mem)
ex.execute_authorized(
    sys.argv[2], tool_name="deprecate_node",
    args={"node_id": sys.argv[3], "reason": "响应丢失测试"},
    execution_id=sys.argv[4], executor="assistant", now=sys.argv[5],
)
# 模拟提交成功但调用方未收到响应：直接退出，不输出结果。
os._exit(0)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_script, str(mem.db.path), nonce, node.id,
         "exec-child-commit", T_INSIDE.isoformat()],
        cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    reopened = OntoMeshMemory(Config(db_path=mem.db.path))
    view = reopened.authorization_query.get_authorization(nonce, now=T_INSIDE)
    assert view["status"] == "CONSUMED" and view["consumed_execution_id"] == "exec-child-commit"
    assert reopened.repo.get_node(node.id).status == "DEPRECATED"
    events = [e for e in reopened.repo.list_events(target_id=node.id)
              if e.event_type == "NODE_DEPRECATED"]
    assert len(events) == 1 and events[0].payload["execution_id"] == "exec-child-commit"
    before_replay = _snapshot(reopened.db)

    # 响应丢失后重试完全相同的执行请求（即使 TTL 已过）→ 返回已提交成功，不重复执行。
    retry = reopened.tool_execution.execute_authorized(
        nonce, tool_name="deprecate_node",
        args={"node_id": node.id, "reason": "响应丢失测试"},
        execution_id="exec-child-commit", executor="assistant",
        now=T0 + timedelta(days=1),
    )
    assert retry["outcome"] == "REPLAYED" and retry["committed"] is True
    assert retry["authorization_status"] == "CONSUMED"
    assert retry["event_id"] == events[0].id
    assert _snapshot(reopened.db) == before_replay
    with pytest.raises(AuthorizationAlreadyConsumed) as ei:
        reopened.tool_execution.execute_authorized(
            nonce, tool_name="deprecate_node",
            args={"node_id": node.id, "reason": "响应丢失测试"},
            execution_id="exec-other-request", executor="assistant", now=T_INSIDE,
        )
    assert ei.value.code == "APPROVAL_REUSED"


# ---------------- 6. 注册契约与反例 ----------------
def test_registry_requires_high_local_transaction_bound_handler_and_descriptor_hash(mem):
    # risk/scope 限制
    base = dict(
        name="x_tool", description="x", risk="HIGH_LOCAL", side_effect_scope="INTERNAL_DB",
        allowed_executors=("assistant",), args_contract=("node_id", "reason"),
        arg_validator=_custom_validate, handler_in_tx=_unexpected_handler,
        lookup_execution=_dummy_lookup, version=1,
    )
    for bad in (dict(risk="LOW"), dict(risk="MEDIUM"), dict(risk="HIGH_EXTERNAL"),
                dict(side_effect_scope="EXTERNAL"), dict(side_effect_scope="NONE")):
        with pytest.raises(ToolRiskNotSupported):
            LocalToolDescriptor(**{**base, **bad})

    # handler/lookup 必须显式接受事务绑定 conn 等参数
    def no_conn(execution_id, args, executor, approved_by):
        return {}

    with pytest.raises(ToolDescriptorInvalid):
        LocalToolDescriptor(**{**base, "handler_in_tx": no_conn})
    with pytest.raises(ToolDescriptorInvalid):
        LocalToolDescriptor(**{**base, "lookup_execution": no_conn})

    ex = AuthorizedToolExecutor(mem)
    assert ex.get_descriptor("deprecate_node").risk == "HIGH_LOCAL"
    assert ex.descriptor_hash("deprecate_node") == ex.get_descriptor("deprecate_node").descriptor_hash
    with pytest.raises(ToolDescriptorInvalid):
        ex.register_tool(ex.get_descriptor("deprecate_node"))

    d1 = LocalToolDescriptor(**base)
    d1_diff_handler = LocalToolDescriptor(**{**base, "handler_in_tx": _make_descriptor(mem).handler_in_tx})
    assert d1.descriptor_hash == d1_diff_handler.descriptor_hash  # handler 实现不改变描述指纹
    d2 = LocalToolDescriptor(**{**base, "description": "changed"})
    d3 = LocalToolDescriptor(**{**base, "version": 2})
    d4 = LocalToolDescriptor(**{**base, "allowed_executors": ("assistant", "user:*")})
    assert len({d1.descriptor_hash, d2.descriptor_hash, d3.descriptor_hash, d4.descriptor_hash}) == 4
    # 无交易绑定实现不会进入注册表
    with pytest.raises(ToolRiskNotSupported):
        LocalToolDescriptor(**{**base, "name": "medium_tool", "risk": "MEDIUM"})
    # E2 未注册任何 HIGH_EXTERNAL / MEDIUM 工具
    for name in ("search_memory", "other_tool"):
        with pytest.raises(ToolNotRegistered) as ei:
            ex.get_descriptor(name)
        assert ei.value.code == "TOOL_NOT_REGISTERED"
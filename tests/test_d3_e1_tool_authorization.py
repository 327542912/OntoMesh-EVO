"""D3-E1：持久化工具授权凭证生命周期、绑定、只读保护、迁移与审计测试。

范围仅 E1：
- `tool_authorizations` schema v9 与 v7 临时库迁移；
- 签发、参数/风险/scope/draft/descriptor 绑定、过期、撤销、消费状态原语；
- 只读模式不签发/不消费/不撤销；
- 签发/撤销/消费失败完整回滚；
- 真实 SQLite 双连接同 token 并发只允许一个消费；
- 授权查询不泄漏原始参数/哈希/nonce；状态字段持久可查。

不实现完整 HIGH_LOCAL 执行流程（E2），不触发工具 handler。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cognitive.service import OntoMeshMemory
from cognitive.tool_authorization import (
    AuthorizationAlreadyConsumed, AuthorizationBindingMismatch,
    AuthorizationCancelled, AuthorizationExpired, AuthorizationNonceConflict,
    AuthorizationNotFound, AuthorizationQuery, AuthorizationReadOnlyError,
    AuthorizationRiskDisabled, AuthorizationStateConflict,
    AuthorizationValidationError, ToolAuthorizationManager,
    args_fingerprint, authorization_args_hash, authorization_descriptor_hash,
    authorization_draft_hash, authorization_payload_hash, descriptor_fingerprint,
    draft_fingerprint,
)
from core.config import Config
from memory.database import SCHEMA_VERSION, Database

ARGS = {"task_id": "t1", "title": "绝密任务标题", "tags": ["a", "b"], "count": 2}
DRAFT = {"preview": "绝密草稿预览", "changes": {"title": "新标题"}}
DESCRIPTOR = {
    "name": "create_personal_task",
    "risk": "MEDIUM",
    "side_effect_scope": "INTERNAL_DB",
    "description": "创建个人任务",
}
ARGS_HASH = authorization_args_hash(ARGS)
DRAFT_HASH = authorization_draft_hash(DRAFT)
DESCRIPTOR_HASH = authorization_descriptor_hash(DESCRIPTOR)
T0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)
T_INSIDE = T0 + timedelta(seconds=299)
T_EXPIRED = T0 + timedelta(seconds=300)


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


def _issue_medium(mem, **overrides):
    kwargs = dict(
        tool_name="create_personal_task", risk="MEDIUM", side_effect_scope="INTERNAL_DB",
        args=ARGS, draft_hash=DRAFT_HASH, descriptor_hash=DESCRIPTOR_HASH,
        issued_by="user:alice", now=T0,
    )
    kwargs.update(overrides)
    return mem.tool_authorizations.issue_authorization(**kwargs)


def _issue_high(mem, **overrides):
    kwargs = dict(
        tool_name="deprecate_node", risk="HIGH_LOCAL", side_effect_scope="INTERNAL_DB",
        args={"node_id": "kn_1", "reason": "测试"}, draft_hash="",
        descriptor_hash=authorization_descriptor_hash(
            {"name": "deprecate_node", "risk": "HIGH_LOCAL", "side_effect_scope": "INTERNAL_DB"}),
        issued_by="user:bob", now=T0,
    )
    kwargs.update(overrides)
    return mem.tool_authorizations.issue_authorization(**kwargs)


def _consume_kwargs_medium(**overrides):
    kwargs = dict(
        tool_name="create_personal_task", risk="MEDIUM", side_effect_scope="INTERNAL_DB",
        args=ARGS, draft_hash=DRAFT_HASH, descriptor_hash=DESCRIPTOR_HASH,
        execution_id="exec-1", now=T_INSIDE,
    )
    kwargs.update(overrides)
    return kwargs


def _trace_conn(db: Database, monkeypatch) -> list[str]:
    trace: list[str] = []
    original = db._connect_raw

    def traced(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(db, "_connect_raw", traced)
    return trace


def _trigger(db: Database, name: str, ddl: str) -> None:
    with db.transaction() as conn:
        conn.execute(f"CREATE TRIGGER {name} {ddl}")


def _drop_trigger(db: Database, name: str) -> None:
    with db.transaction() as conn:
        conn.execute(f"DROP TRIGGER IF EXISTS {name}")


# ---------------- 1. schema v9 / v7 迁移 / DB 约束 ----------------
def test_schema_v9_migrates_v7_temp_db_and_creates_tool_authorizations(tmp_path):
    path = tmp_path / "old_v7.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE knowledge_proposals (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
                proposed_by TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL
            );
            INSERT INTO knowledge_proposals VALUES
                ('old_pending','CREATE_NODE','{}','model:old','PENDING','2026-01-01T00:00:00+00:00');
            PRAGMA user_version = 7;
            """
        )
    db = Database(path)
    assert db.schema_version() == 7
    db.init_schema()
    assert db.schema_version() == SCHEMA_VERSION and SCHEMA_VERSION >= 9
    with db.cursor() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(tool_authorizations)")}
        assert cols == {
            "nonce", "tool_name", "risk", "side_effect_scope", "args_hash", "draft_hash",
            "descriptor_hash", "issued_by", "issued_at", "expires_at", "status",
            "consumed_execution_id", "consumed_at", "cancelled_by", "cancelled_at", "cancel_reason",
        }
        pcols = {r["name"] for r in conn.execute("PRAGMA table_info(knowledge_proposals)")}
        assert {"decision", "idempotency_key", "request_fingerprint"} <= pcols
        assert conn.execute("SELECT COUNT(*) FROM knowledge_proposals").fetchone()[0] == 1
        idx = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' "
            "AND name='uq_tool_authorizations_consumed_execution_id'"
        ).fetchone()
        assert idx is not None and "WHERE consumed_execution_id <> ''" in idx["sql"]
        triggers = {r["name"] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()}
        assert {"trg_tool_authorizations_binding_immutable",
                "trg_tool_authorizations_terminal_immutable"} <= triggers

    # 迁移后的临时库可直接签发持久授权凭证。
    mem = OntoMeshMemory(Config(db_path=path))
    issued = _issue_medium(mem)
    assert issued["status"] == "ISSUED" and issued["nonce"].startswith("auth_")


def test_database_constraints_and_triggers_protect_invariants(mem):
    issued = _issue_medium(mem)
    nonce = issued["nonce"]
    with pytest.raises(sqlite3.IntegrityError):
        with mem.db.write_unit() as unit:
            unit.conn.execute(
                """INSERT INTO tool_authorizations
                   (nonce, tool_name, risk, side_effect_scope, args_hash, draft_hash,
                    descriptor_hash, issued_by, issued_at, expires_at, status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,'ISSUED')""",
                (nonce, "x", "MEDIUM", "INTERNAL_DB", "a", "d", "desc", "user:alice", "t", "t2"),
            )
    # 绑定字段不可修改。
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with mem.db.write_unit() as unit:
            unit.conn.execute(
                "UPDATE tool_authorizations SET descriptor_hash='other' WHERE nonce=?", (nonce,)
            )
    # 无 execution_id 的 CONSUMED 被 CHECK 拒绝。
    with pytest.raises(sqlite3.IntegrityError):
        with mem.db.write_unit() as unit:
            unit.conn.execute(
                "UPDATE tool_authorizations SET status='CONSUMED', consumed_at='t' WHERE nonce=?",
                (nonce,),
            )
    # CONSUMED / CANCELLED 终态不可回退或二次更新。
    with mem.db.write_unit() as unit:
        unit.conn.execute(
            """UPDATE tool_authorizations
               SET status='CONSUMED', consumed_execution_id='exec-db-1', consumed_at='2026-12-22T10:00:01+00:00'
               WHERE nonce=?""", (nonce,),
        )
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with mem.db.write_unit() as unit:
            unit.conn.execute(
                "UPDATE tool_authorizations SET status='ISSUED' WHERE nonce=?", (nonce,)
            )
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with mem.db.write_unit() as unit:
            unit.conn.execute(
                "UPDATE tool_authorizations SET cancel_reason='x' WHERE nonce=?", (nonce,)
            )
    # 其他授权凭证不能复用同一个 consumed_execution_id。
    other = _issue_high(mem)
    with pytest.raises(sqlite3.IntegrityError):
        with mem.db.write_unit() as unit:
            unit.conn.execute(
                """UPDATE tool_authorizations
                   SET status='CONSUMED', consumed_execution_id='exec-db-1', consumed_at='2026-12-22T10:00:02+00:00'
                   WHERE nonce=?""", (other["nonce"],),
            )
    assert _row(mem.db, other["nonce"])["status"] == "ISSUED"


# ---------------- 2. 签发/绑定/查询脱敏 ----------------
def test_issue_medium_high_bindings_persisted_and_query_is_redacted(mem):
    res = _issue_medium(mem)
    nonce = res["nonce"]
    assert nonce.startswith("auth_") and len(nonce) >= 24
    assert res["status"] == "ISSUED" and res["effective_status"] == "ISSUED"
    assert res["expired"] is False and res["risk"] == "MEDIUM"
    assert res["side_effect_scope"] == "INTERNAL_DB" and res["issued_by"] == "user:alice"
    assert res["issued_at"] == T0.isoformat()
    assert res["expires_at"] == (T0 + timedelta(seconds=300)).isoformat()
    # 签发响应不含原始参数/草稿或内部哈希字段。
    dumped = json.dumps(res, ensure_ascii=False)
    assert "绝密" not in dumped
    for secret_key in ("args_hash", "draft_hash", "descriptor_hash"):
        assert secret_key not in res

    raw = _row(mem.db, nonce)
    assert raw["args_hash"] == ARGS_HASH
    assert raw["draft_hash"] == DRAFT_HASH
    assert raw["descriptor_hash"] == DESCRIPTOR_HASH
    assert raw["status"] == "ISSUED"
    assert raw["consumed_execution_id"] == "" and raw["consumed_at"] == ""
    assert raw["cancelled_by"] == "" and raw["cancelled_at"] == "" and raw["cancel_reason"] == ""
    assert "绝密" not in " ".join(str(v) for v in tuple(raw))
    assert datetime.fromisoformat(raw["expires_at"]) - datetime.fromisoformat(raw["issued_at"]) == timedelta(seconds=300)

    view = mem.authorization_query.get_authorization(nonce, now=T0 + timedelta(seconds=1))
    assert view is not None and view["status"] == "ISSUED" and view["effective_status"] == "ISSUED"
    assert view["tool_name"] == "create_personal_task" and view["issued_by"] == "user:alice"
    view_dump = json.dumps(view, ensure_ascii=False)
    assert "绝密" not in view_dump and nonce not in view_dump
    for hidden in ("nonce", "args_hash", "draft_hash", "descriptor_hash", "args", "draft"):
        assert hidden not in view
    assert mem.tool_authorizations.get_authorization(nonce, now=T0) == view
    assert mem.authorization_query.get_authorization("not-exist") is None
    assert mem.authorization_query.get_authorization("") is None

    high = _issue_high(mem)
    high_raw = _row(mem.db, high["nonce"])
    assert high_raw["risk"] == "HIGH_LOCAL" and high_raw["draft_hash"] == ""
    assert high_raw["issued_by"] == "user:bob"
    assert high["status"] == "ISSUED" and "draft_hash" not in high

    # nonce 高熵且不重复。
    many = {_issue_medium(mem)["nonce"] for _ in range(12)}
    assert len(many) == 12 and nonce not in many


def test_issuer_and_binding_input_validation_rejects_before_write(mem):
    before = _snapshot(mem.db)
    bad_cases = [
        dict(risk="LOW"),
        dict(risk="HIGH_EXTERNAL"),
        dict(risk="UNKNOWN"),
        dict(side_effect_scope="NONE"),
        dict(side_effect_scope="EXTERNAL"),
        dict(tool_name="   "),
        dict(args={"bad": float("nan")}),
        dict(args={"bad": float("inf")}),
        dict(args={"bad": {1, 2}}),
        dict(args={"bad": object()}),
        dict(args=["not", "dict"]),
        dict(descriptor_hash=""),
        dict(descriptor_hash="   "),
        dict(draft_hash=""),
        dict(risk="HIGH_LOCAL", draft_hash=DRAFT_HASH, issued_by="user:alice"),
        dict(issued_by=""),
        dict(issued_by="   "),
        dict(issued_by="system"),
        dict(issued_by="assistant"),
        dict(issued_by="model:qwen"),
        dict(issued_by="user:"),
        dict(issued_by="user:a b"),
        dict(risk="HIGH_LOCAL", issued_by="confirmation:conf-1", draft_hash=""),
        dict(ttl_seconds=0),
        dict(ttl_seconds=-1),
        dict(ttl_seconds=True),
        dict(now=datetime(2026, 12, 22, 10, 0, 0)),  # naive now
        dict(expires_at="2026-12-22T10:00:00"),       # naive expires
        dict(expires_at=T0 - timedelta(seconds=1)),
        dict(expires_at=T0),
    ]
    for overrides in bad_cases:
        with pytest.raises((AuthorizationValidationError, AuthorizationRiskDisabled)):
            _issue_medium(mem, **overrides)
        assert _snapshot(mem.db) == before
    assert _count(mem.db, "tool_authorizations") == 0

    # MEDIUM 接受明确的 confirmation 上下文；HIGH_LOCAL 仍仅接受人类 user[:id]。
    medium_confirmed = _issue_medium(mem, issued_by="confirmation:chat-1")
    assert medium_confirmed["issued_by"] == "confirmation:chat-1"
    assert _issue_high(mem, issued_by="user")["issued_by"] == "user"
    # 显式 expires_at 支持带偏移的 UTC ISO-8601，并按 UTC 比较；+01:00 的 11:00 等于 10:00Z，不晚于 T0。
    with pytest.raises(AuthorizationValidationError):
        _issue_medium(mem, now=T0, expires_at="2026-12-22T11:00:00+01:00", issued_by="user:alice")


def test_explicit_expires_at_validates_utc_order_and_ttl_default(mem):
    # +01:00 的 12:00 等于 11:00Z，晚于 T0；应接受并规范化为 UTC 存储。
    res = _issue_medium(mem, now=T0, expires_at="2026-12-22T12:00:00+01:00")
    raw = _row(mem.db, res["nonce"])
    expires = datetime.fromisoformat(raw["expires_at"])
    assert expires == datetime(2026, 12, 22, 11, 0, 0, tzinfo=timezone.utc)
    assert expires > T0


# ---------------- 3. 绑定校验与过期 ----------------
def test_validate_binding_mismatches_rejected_without_consuming(mem):
    issued = _issue_medium(mem)
    nonce = issued["nonce"]
    before = _snapshot(mem.db)
    variants = [
        dict(tool_name="other_task"),
        dict(risk="HIGH_LOCAL"),
        dict(side_effect_scope="NONE"),
        dict(args={**ARGS, "task_id": "t2"}),
        dict(draft_hash=authorization_draft_hash({"preview": "另一个草稿"})),
        dict(draft_hash=""),
        dict(descriptor_hash=authorization_descriptor_hash({**DESCRIPTOR, "description": "被换了"})),
    ]
    for overrides in variants:
        kwargs = _consume_kwargs_medium(**overrides)
        kwargs.pop("execution_id")
        with pytest.raises(AuthorizationBindingMismatch) as ei:
            mem.tool_authorizations.validate_authorization(nonce, **kwargs)
        assert ei.value.code == "AUTHORIZATION_BINDING_MISMATCH"
        assert ei.value.mismatches
        assert "绝密" not in str(ei.value)
        assert _snapshot(mem.db) == before
        assert _row(mem.db, nonce)["status"] == "ISSUED"
    with pytest.raises(AuthorizationNotFound):
        mem.tool_authorizations.validate_authorization("missing", **{k: v for k, v in _consume_kwargs_medium().items() if k != "execution_id"})
    assert _snapshot(mem.db) == before

    # 参数 key 顺序不同但规范化内容相同 → 校验通过，且不写库。
    reordered = {"count": 2, "tags": ["a", "b"], "title": ARGS["title"], "task_id": "t1"}
    assert authorization_args_hash(reordered) == ARGS_HASH
    view = mem.tool_authorizations.validate_authorization(
        nonce, **{k: v for k, v in _consume_kwargs_medium(args=reordered).items() if k != "execution_id"}
    )
    assert view["status"] == "ISSUED" and view["effective_status"] == "ISSUED"
    assert _snapshot(mem.db) == before


def test_expired_authorization_is_logically_expired_and_cannot_be_consumed(mem):
    issued = _issue_medium(mem)
    nonce = issued["nonce"]
    before = _snapshot(mem.db)
    assert mem.authorization_query.get_authorization(nonce, now=T_EXPIRED)["effective_status"] == "EXPIRED"
    assert mem.authorization_query.get_authorization(nonce, now=T_EXPIRED)["expired"] is True
    assert mem.authorization_query.get_authorization(nonce, now=T_INSIDE)["effective_status"] == "ISSUED"
    assert _snapshot(mem.db) == before  # 过期判定纯读取，不改行

    with pytest.raises(AuthorizationExpired) as ei:
        mem.tool_authorizations.validate_authorization(
            nonce, **{k: v for k, v in _consume_kwargs_medium(now=T_EXPIRED).items() if k != "execution_id"}
        )
    assert ei.value.code == "AUTHORIZATION_EXPIRED"
    with pytest.raises(AuthorizationExpired):
        mem.tool_authorizations.consume_authorization(nonce, **_consume_kwargs_medium(now=T_EXPIRED))
    assert _snapshot(mem.db) == before
    with pytest.raises(AuthorizationExpired):
        mem.tool_authorizations.consume_authorization(
            nonce, **_consume_kwargs_medium(now="2026-12-22T12:00:00+01:00")
        )  # 12:00+01:00 == 11:00Z > 10:05Z
    assert _row(mem.db, nonce)["status"] == "ISSUED"
    # 过期拒绝不消费；TTL 内仍可正常使用。
    consumed = mem.tool_authorizations.consume_authorization(
        nonce, **_consume_kwargs_medium(now=T_INSIDE, execution_id="exec-inside")
    )
    assert consumed["status"] == "CONSUMED" and consumed["consumed_execution_id"] == "exec-inside"


def test_hash_helpers_are_stable_and_reject_unserializable_values():
    assert args_fingerprint is authorization_args_hash
    assert draft_fingerprint is authorization_draft_hash
    assert descriptor_fingerprint is authorization_descriptor_hash
    assert authorization_args_hash({"b": 1, "a": 2}) == authorization_args_hash({"a": 2, "b": 1})
    assert authorization_payload_hash({"x": "秘密"}, label="x") != authorization_payload_hash({"x": "不同"}, label="x")
    for bad in ({"x": float("nan")}, {"x": {1}}, {"x": object()}, ["list"]):
        with pytest.raises(AuthorizationValidationError):
            authorization_payload_hash(bad)


# ---------------- 4. 消费、撤销、重用拒绝 ----------------
def test_consume_success_persists_execution_fields_and_blocks_reuse(mem):
    issued = _issue_medium(mem)
    nonce = issued["nonce"]
    result = mem.tool_authorizations.consume_authorization(
        nonce, **_consume_kwargs_medium(execution_id="exec-ok")
    )
    assert result["status"] == "CONSUMED" and result["effective_status"] == "CONSUMED"
    assert result["consumed_execution_id"] == "exec-ok"
    assert datetime.fromisoformat(result["consumed_at"]) == T_INSIDE
    raw = _row(mem.db, nonce)
    assert raw["status"] == "CONSUMED" and raw["consumed_execution_id"] == "exec-ok"
    assert raw["consumed_at"] == T_INSIDE.isoformat()
    after = _snapshot(mem.db)

    with pytest.raises(AuthorizationAlreadyConsumed) as ei:
        mem.tool_authorizations.consume_authorization(
            nonce, **_consume_kwargs_medium(execution_id="exec-again")
        )
    assert ei.value.code == "APPROVAL_REUSED"
    assert _snapshot(mem.db) == after
    with pytest.raises(AuthorizationAlreadyConsumed):
        mem.tool_authorizations.validate_authorization(
            nonce, **{k: v for k, v in _consume_kwargs_medium().items() if k != "execution_id"}
        )
    with pytest.raises(AuthorizationAlreadyConsumed):
        mem.tool_authorizations.cancel_authorization(nonce, "user:alice", now=T_INSIDE)
    assert _snapshot(mem.db) == after

    # consumed_execution_id 全局唯一：另一凭证不能复用 exec-ok。
    second = _issue_high(mem)
    high_kwargs = dict(
        tool_name="deprecate_node", risk="HIGH_LOCAL", side_effect_scope="INTERNAL_DB",
        args={"node_id": "kn_1", "reason": "测试"}, draft_hash="",
        descriptor_hash=_row(mem.db, second["nonce"])["descriptor_hash"],
        execution_id="exec-ok", now=T_INSIDE,
    )
    with pytest.raises(AuthorizationStateConflict) as ei2:
        mem.tool_authorizations.consume_authorization(second["nonce"], **high_kwargs)
    assert ei2.value.code == "AUTHORIZATION_EXECUTION_ID_CONFLICT"
    assert _row(mem.db, second["nonce"])["status"] == "ISSUED"
    consumed2 = mem.tool_authorizations.consume_authorization(
        second["nonce"], **{**high_kwargs, "execution_id": "exec-high"}
    )
    assert consumed2["status"] == "CONSUMED" and consumed2["consumed_execution_id"] == "exec-high"


def test_cancel_authorization_persists_audit_and_blocks_all_future_use(mem):
    issued = _issue_medium(mem)
    nonce = issued["nonce"]
    result = mem.tool_authorizations.cancel_authorization(
        nonce, "user:carol", reason="用户取消", now=T_INSIDE
    )
    assert result["status"] == "CANCELLED" and result["effective_status"] == "CANCELLED"
    assert result["cancelled_by"] == "user:carol"
    assert result["cancelled_at"] == T_INSIDE.isoformat()
    assert result["cancel_reason"] == "用户取消"
    raw = _row(mem.db, nonce)
    assert raw["status"] == "CANCELLED" and raw["cancelled_by"] == "user:carol"
    assert raw["consumed_execution_id"] == ""
    after = _snapshot(mem.db)

    with pytest.raises(AuthorizationCancelled) as ei:
        mem.tool_authorizations.validate_authorization(
            nonce, **{k: v for k, v in _consume_kwargs_medium().items() if k != "execution_id"}
        )
    assert ei.value.code == "AUTHORIZATION_CANCELLED"
    with pytest.raises(AuthorizationCancelled):
        mem.tool_authorizations.consume_authorization(
            nonce, **_consume_kwargs_medium(execution_id="exec-after-cancel")
        )
    with pytest.raises(AuthorizationCancelled):
        mem.tool_authorizations.cancel_authorization(nonce, "user:carol", now=T_INSIDE)
    assert _snapshot(mem.db) == after

    for bad_actor in ("", "system", "assistant", "model:qwen", "user:", "user:a b"):
        with pytest.raises(AuthorizationValidationError):
            mem.tool_authorizations.cancel_authorization(nonce, bad_actor)
    with pytest.raises(AuthorizationNotFound):
        mem.tool_authorizations.cancel_authorization("missing", "user:alice")
    assert _snapshot(mem.db) == after


def test_query_persistence_after_reopen_and_no_collateral_domain_writes(mem):
    consumed = _issue_medium(mem)
    cancelled = _issue_medium(mem)
    mem.tool_authorizations.consume_authorization(
        consumed["nonce"], **_consume_kwargs_medium(execution_id="exec-persist")
    )
    mem.tool_authorizations.cancel_authorization(
        cancelled["nonce"], "user:dave", reason="持久撤销", now=T_INSIDE
    )
    # 其他业务表/知识事件均未因授权生命周期被写入。
    for table in ("knowledge_nodes", "knowledge_events", "knowledge_proposals", "evidence"):
        assert _count(mem.db, table) == 0

    reopened = OntoMeshMemory(Config(db_path=mem.db.path))
    q1 = reopened.authorization_query.get_authorization(consumed["nonce"], now=T_INSIDE)
    q2 = reopened.authorization_query.get_authorization(cancelled["nonce"], now=T_INSIDE)
    assert q1["status"] == "CONSUMED" and q1["consumed_execution_id"] == "exec-persist"
    assert q1["consumed_at"] == T_INSIDE.isoformat() and q1["issued_by"] == "user:alice"
    assert q2["status"] == "CANCELLED" and q2["cancelled_by"] == "user:dave"
    assert q2["cancel_reason"] == "持久撤销" and q2["cancelled_at"] == T_INSIDE.isoformat()
    for q in (q1, q2):
        dump = json.dumps(q, ensure_ascii=False)
        assert "绝密" not in dump and "args_hash" not in q and "nonce" not in q


# ---------------- 5. 失败注入/回滚与只读保护 ----------------
def test_consume_in_tx_rolls_back_with_caller_transaction_and_can_retry(mem):
    issued = _issue_medium(mem)
    nonce = issued["nonce"]
    before = _snapshot(mem.db)
    with pytest.raises(RuntimeError, match="domain failure"):
        with mem.db.write_unit() as unit:
            res = mem.tool_authorizations.consume_authorization_in_tx(
                unit.conn, nonce, **_consume_kwargs_medium(execution_id="exec-rollback")
            )
            assert res["status"] == "CONSUMED"
            raise RuntimeError("domain failure after authorization update")
    assert _snapshot(mem.db) == before
    assert _row(mem.db, nonce)["status"] == "ISSUED"
    assert mem.authorization_query.get_authorization(nonce, now=T_INSIDE)["status"] == "ISSUED"
    retry = mem.tool_authorizations.consume_authorization(
        nonce, **_consume_kwargs_medium(execution_id="exec-rollback")
    )
    assert retry["status"] == "CONSUMED" and retry["consumed_execution_id"] == "exec-rollback"
    # 在事务外直接调用消费原语必须拒绝。
    with mem.db.cursor() as raw_conn:
        with pytest.raises(AuthorizationStateConflict) as ei:
            mem.tool_authorizations.consume_authorization_in_tx(
                raw_conn, nonce, **_consume_kwargs_medium(execution_id="exec-outside")
            )
        assert ei.value.code == "AUTHORIZATION_TRANSACTION_REQUIRED"


@pytest.mark.parametrize("action", ["issue", "cancel", "consume"])
def test_failure_injection_rolls_back_all_lifecycle_writes(mem, action):
    nonce = None
    if action in ("cancel", "consume"):
        nonce = _issue_medium(mem)["nonce"]
    before = _snapshot(mem.db)
    if action == "issue":
        _trigger(mem.db, "trg_inject_auth",
                 "BEFORE INSERT ON tool_authorizations BEGIN SELECT RAISE(ABORT, 'injected issue'); END")

        def invoke():
            return _issue_medium(mem)
    elif action == "cancel":
        _trigger(mem.db, "trg_inject_auth",
                 "BEFORE UPDATE ON tool_authorizations WHEN NEW.status='CANCELLED' "
                 "BEGIN SELECT RAISE(ABORT, 'injected cancel'); END")

        def invoke():
            return mem.tool_authorizations.cancel_authorization(nonce, "user:alice", now=T_INSIDE)
    else:
        _trigger(mem.db, "trg_inject_auth",
                 "BEFORE UPDATE ON tool_authorizations WHEN NEW.status='CONSUMED' "
                 "BEGIN SELECT RAISE(ABORT, 'injected consume'); END")

        def invoke():
            return mem.tool_authorizations.consume_authorization(
                nonce, **_consume_kwargs_medium(execution_id="exec-trigger")
            )
    with pytest.raises(sqlite3.IntegrityError):
        invoke()
    assert _snapshot(mem.db) == before
    if nonce is not None:
        raw = _row(mem.db, nonce)
        assert raw["status"] == "ISSUED" and raw["consumed_execution_id"] == ""
        assert raw["cancelled_by"] == "" and raw["cancelled_at"] == "" and raw["cancel_reason"] == ""
    else:
        assert _count(mem.db, "tool_authorizations") == 0
    _drop_trigger(mem.db, "trg_inject_auth")

    if action == "issue":
        issued = _issue_medium(mem)
        assert _row(mem.db, issued["nonce"])["status"] == "ISSUED"
    elif action == "cancel":
        out = mem.tool_authorizations.cancel_authorization(nonce, "user:alice", now=T_INSIDE)
        assert out["status"] == "CANCELLED"
    else:
        out = mem.tool_authorizations.consume_authorization(
            nonce, **_consume_kwargs_medium(execution_id="exec-trigger")
        )
        assert out["status"] == "CONSUMED"


def test_issue_nonce_collision_rejected_without_duplicate_or_partial_row(mem, monkeypatch):
    import cognitive.tool_authorization as mod
    monkeypatch.setattr(mod.secrets, "token_urlsafe", lambda n: "fixed_nonce_value")
    first = _issue_medium(mem)
    assert first["nonce"] == "auth_fixed_nonce_value"
    before = _snapshot(mem.db)
    with pytest.raises(AuthorizationNonceConflict) as ei:
        _issue_medium(mem)
    assert ei.value.code == "AUTHORIZATION_NONCE_CONFLICT"
    assert _snapshot(mem.db) == before
    assert _count(mem.db, "tool_authorizations") == 1


def test_readonly_mode_rejects_issue_consume_cancel_before_write_transaction(tmp_path):
    writable = OntoMeshMemory(Config(db_path=tmp_path / "auth_ro.db"))
    issued = _issue_medium(writable)
    nonce = issued["nonce"]
    before_hash = hashlib.sha256(Path(writable.db.path).read_bytes()).hexdigest()
    before_rows = _snapshot(writable.db)

    ro_db = Database(writable.db.path, readonly=True)
    ro_mgr = ToolAuthorizationManager(ro_db)
    trace: list[str] = []
    original = ro_db._connect_raw

    def traced(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_trace_callback(trace.append)
        return conn

    ro_db._connect_raw = traced
    try:
        with pytest.raises(AuthorizationReadOnlyError):
            ro_mgr.issue_authorization(
                tool_name="create_personal_task", risk="MEDIUM", side_effect_scope="INTERNAL_DB",
                args=ARGS, draft_hash=DRAFT_HASH, descriptor_hash=DESCRIPTOR_HASH,
                issued_by="user:alice", now=T0,
            )
        with pytest.raises(AuthorizationReadOnlyError):
            ro_mgr.cancel_authorization(nonce, "user:alice")
        with pytest.raises(AuthorizationReadOnlyError):
            ro_mgr.consume_authorization(nonce, **_consume_kwargs_medium(execution_id="exec-ro"))
        with pytest.raises(AuthorizationReadOnlyError):
            ro_mgr.consume_authorization_in_tx(None, nonce, **_consume_kwargs_medium(execution_id="exec-ro"))
        # 只读查询/绑定校验允许（不写库）。
        assert ro_mgr.get_authorization(nonce, now=T_INSIDE)["status"] == "ISSUED"
        assert ro_mgr.validate_authorization(
            nonce, **{k: v for k, v in _consume_kwargs_medium().items() if k != "execution_id"}
        )["status"] == "ISSUED"
    finally:
        ro_db._connect_raw = original
    upper = [s.strip().upper() for s in trace]
    assert not any(s.startswith(("BEGIN", "UPDATE", "INSERT", "DELETE", "COMMIT", "ROLLBACK")) for s in upper)
    assert _snapshot(writable.db) == before_rows
    assert hashlib.sha256(Path(writable.db.path).read_bytes()).hexdigest() == before_hash
    # 只读拒绝对既有 ISSUED token 不产生消费/撤销；可写上下文仍可按原参数消费。
    writable_row = _row(writable.db, nonce)
    assert writable_row["status"] == "ISSUED" and writable_row["consumed_execution_id"] == ""
    ok = writable.tool_authorizations.consume_authorization(
        nonce, **_consume_kwargs_medium(execution_id="exec-writable-after-ro")
    )
    assert ok["status"] == "CONSUMED"


# ---------------- 6. 并发消费（真实 SQLite 锁竞争） ----------------
def test_concurrent_same_token_only_one_consumes_with_real_sqlite_lock(mem, monkeypatch):
    issued = _issue_medium(mem)
    nonce = issued["nonce"]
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
        barrier.wait(timeout=10)
        with original_write_unit() as unit:
            yield unit

    monkeypatch.setattr(mem.db, "_connect_raw", traced_connect)
    monkeypatch.setattr(mem.db, "write_unit", barrier_write_unit)

    def call(execution_id: str):
        try:
            return ("ok", mem.tool_authorizations.consume_authorization(
                nonce, **_consume_kwargs_medium(execution_id=execution_id)
            ))
        except Exception as exc:  # noqa: BLE001
            return ("err", type(exc).__name__, getattr(exc, "code", None), str(exc))

    with ThreadPoolExecutor(max_workers=2) as ex:
        out = list(ex.map(call, ["exec-conc-a", "exec-conc-b"]))
    oks = [x for x in out if x[0] == "ok"]
    errs = [x for x in out if x[0] == "err"]
    assert len(oks) == 1 and len(errs) == 1
    assert errs[0][1] == "AuthorizationAlreadyConsumed" and errs[0][2] == "APPROVAL_REUSED"
    winner = oks[0][1]
    assert winner["status"] == "CONSUMED"
    assert len({tid for tid, _ in write_conns}) == 2
    assert len({cid for _, cid in write_conns}) >= 2
    row = _row(mem.db, nonce)
    assert row["status"] == "CONSUMED"
    assert row["consumed_execution_id"] == winner["consumed_execution_id"]
    assert row["consumed_execution_id"] in {"exec-conc-a", "exec-conc-b"}
    assert _count(mem.db, "tool_authorizations") == 1


# ---------------- 7. trace 单事务审计 ----------------
def test_lifecycle_writes_use_single_begin_immediate_commit_without_ddl_or_pragma(mem, monkeypatch):
    trace = _trace_conn(mem.db, monkeypatch)
    issued = _issue_medium(mem)
    nonce = issued["nonce"]
    upper = [s.strip().upper() for s in trace]
    assert sum(s.startswith("BEGIN IMMEDIATE") for s in upper) == 1
    assert sum(s.startswith("BEGIN") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 1
    assert not any(s.startswith("ROLLBACK") for s in upper)
    assert not any(("EXECUTESCRIPT" in s or "CREATE TABLE" in s or "ALTER TABLE" in s or "PRAGMA" in s)
                   for s in upper)

    trace.clear()
    mem.tool_authorizations.consume_authorization(
        nonce, **_consume_kwargs_medium(execution_id="exec-trace")
    )
    upper = [s.strip().upper() for s in trace]
    assert sum(s.startswith("BEGIN IMMEDIATE") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 1
    assert not any(s.startswith("ROLLBACK") for s in upper)
    assert not any(("EXECUTESCRIPT" in s or "CREATE TABLE" in s or "ALTER TABLE" in s or "PRAGMA" in s)
                   for s in upper)

    trace.clear()
    cancelled = _issue_medium(mem)
    trace.clear()
    mem.tool_authorizations.cancel_authorization(cancelled["nonce"], "user:alice", now=T_INSIDE)
    upper = [s.strip().upper() for s in trace]
    assert sum(s.startswith("BEGIN IMMEDIATE") for s in upper) == 1
    assert sum(s.startswith("COMMIT") for s in upper) == 1
    assert not any(s.startswith("ROLLBACK") for s in upper)
    assert not any(("EXECUTESCRIPT" in s or "CREATE TABLE" in s or "ALTER TABLE" in s or "PRAGMA" in s)
                   for s in upper)
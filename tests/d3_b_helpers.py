"""D3-B 契约测试共用夹具（测试实现阶段；仅测试代码与测试本地临时库）。

本模块不实现 B 业务逻辑；所有生产接口通过 contract_api() 延迟导入。
在 B 业务代码获批前，相关测试应明确失败为“生产实现未就绪”，不得伪装通过。
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parent.parent
REAL_DB = ROOT / "data" / "ontomesh_evo.db"
REAL_DB_SHA256 = "e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad"
FIXED_NOW = "2026-12-23T12:00:00.000000Z"

V10_DDL = r"""
CREATE TABLE IF NOT EXISTS assistant_sessions (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL CHECK(length(trim(owner_id)) > 0),
    title TEXT NOT NULL DEFAULT '' CHECK(length(title) <= 200),
    status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK(status IN ('ACTIVE','ARCHIVED')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_turn_index INTEGER NOT NULL DEFAULT 0 CHECK(last_turn_index >= 0)
);

CREATE TABLE IF NOT EXISTS assistant_turns (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES assistant_sessions(id),
    turn_index INTEGER NOT NULL CHECK(turn_index >= 1),
    request_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    user_text TEXT NOT NULL,
    assistant_text TEXT NOT NULL,
    decision TEXT NOT NULL CHECK(decision IN ('ANSWERABLE','CONFLICT','INSUFFICIENT_EVIDENCE','NOT_FOUND','NOT_ADMITTED')),
    refusal_reason TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL DEFAULT '',
    adapter_id TEXT NOT NULL DEFAULT '',
    readonly INTEGER NOT NULL DEFAULT 0 CHECK(readonly IN (0,1)),
    used_node_ids TEXT NOT NULL DEFAULT '[]',
    evidence_ids TEXT NOT NULL DEFAULT '[]',
    conflict_ids TEXT NOT NULL DEFAULT '[]',
    version_map TEXT NOT NULL DEFAULT '{}',
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(session_id, turn_index)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_assistant_turns_request_key
ON assistant_turns(session_id, request_key) WHERE request_key <> '';
CREATE INDEX IF NOT EXISTS idx_assistant_turns_session_index
ON assistant_turns(session_id, turn_index);

CREATE TRIGGER IF NOT EXISTS trg_sessions_no_delete
BEFORE DELETE ON assistant_sessions
BEGIN SELECT RAISE(ABORT, 'SESSION_DELETE_FORBIDDEN'); END;

CREATE TRIGGER IF NOT EXISTS trg_sessions_immutable_identity
BEFORE UPDATE OF id, owner_id, created_at ON assistant_sessions
BEGIN SELECT RAISE(ABORT, 'SESSION_IMMUTABLE_FIELD'); END;

CREATE TRIGGER IF NOT EXISTS trg_sessions_title_immutable
BEFORE UPDATE OF title ON assistant_sessions
WHEN NEW.title <> OLD.title
BEGIN SELECT RAISE(ABORT, 'SESSION_TITLE_IMMUTABLE'); END;

CREATE TRIGGER IF NOT EXISTS trg_turns_no_update
BEFORE UPDATE ON assistant_turns
BEGIN SELECT RAISE(ABORT, 'TURN_IMMUTABLE'); END;

CREATE TRIGGER IF NOT EXISTS trg_turns_no_delete
BEFORE DELETE ON assistant_turns
BEGIN SELECT RAISE(ABORT, 'TURN_IMMUTABLE'); END;
"""


def contract_api() -> SimpleNamespace:
    """延迟导入 D3-B 生产接口；未授权/未实现时明确失败而非跳过。"""
    try:
        from assistant.runtime import AnswerResult, AssistantRuntime
        from cognitive import canonical, session_request, session_store
        from cognitive.memory_port import AnswerDecision
        from memory.database import Database
        from memory.repository import utc_now
        from model.adapter import GenerationResult
    except Exception as exc:  # pragma: no cover - expected before B implementation approval
        pytest.fail(f"D3-B production implementation not ready/authorized: {type(exc).__name__}: {exc}")
    required = [
        (canonical, "canonical_json_v1"),
        (canonical, "parse_json_strict_v1"),
        (session_request, "compute_turn_request_hash"),
        (session_request, "compute_turn_content_hash"),
        (session_store, "SessionStore"),
    ]
    missing = [f"{mod.__name__}.{name}" for mod, name in required if not hasattr(mod, name)]
    if missing:
        pytest.fail("D3-B contract API missing: " + ", ".join(missing))
    return SimpleNamespace(
        canonical=canonical,
        session_request=session_request,
        session_store=session_store,
        SessionStore=session_store.SessionStore,
        Database=Database,
        AnswerResult=AnswerResult,
        AssistantRuntime=AssistantRuntime,
        AnswerDecision=AnswerDecision,
        GenerationResult=GenerationResult,
        utc_now=utc_now,
    )


def init_v10_db(tmp_path: Path, name: str = "d3_b.db") -> Path:
    """创建仅属于本测试的临时库：v9 基础表 + B v10 两表/触发器（不碰真实库）。"""
    from memory.database import Database

    path = tmp_path / name
    db = Database(path)
    db.init_schema()  # 仅临时库初始化 schema；绝不传真实库路径
    conn = sqlite3.connect(path)
    try:
        # B 契约测试定位为 v10 临时库（生产 Database 初始化已带 v11 表，不触碰真实库）
        conn.execute("PRAGMA user_version = 10")
        conn.commit()
    finally:
        conn.close()
    return path


def new_store(api: SimpleNamespace, path: Path, *, readonly: bool = False):
    db = api.Database(path, readonly=readonly)
    return api.SessionStore(db), db


def attr(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    if default is not None:
        return default
    raise AssertionError(f"对象缺少字段 {names}: {obj!r}")


def session_id(session: Any) -> str:
    return str(attr(session, "id", "session_id"))


def make_answer(
    api: SimpleNamespace,
    text: str = "固定回答",
    *,
    decision: Any = None,
    model_id: str = "evo-0.5b",
    adapter_id: str = "adapter-a",
    readonly: bool = False,
    refusal_reason: str = "",
):
    decision = decision or api.AnswerDecision.ANSWERABLE
    return api.AnswerResult(
        text=text,
        model_id=model_id,
        status=getattr(decision, "value", str(decision)),
        decision=decision,
        answer=text,
        refusal_reason=refusal_reason,
        adapter_id=adapter_id,
        readonly=readonly,
    )


def make_identity(
    api: SimpleNamespace,
    *,
    session_id: str,
    owner_id: str = "user:alice",
    query: str = "请回答",
    history_turns: int = 2,
    turns: tuple[Any, ...] = (),
    **overrides: Any,
):
    sr = api.session_request
    project_fn = getattr(sr, "compute_history_projection_hash", None) or getattr(sr, "history_projection_hash", None)
    if project_fn is None:
        pytest.fail("D3-B contract API missing history projection hash function")
    if turns:
        projection_hash = project_fn(turns)
    else:
        projection_hash = project_fn(())
    fields = dict(
        hash_version="turn-request/2",
        session_id=session_id,
        owner_id=owner_id,
        query=query,
        readonly=False,
        history_turns=history_turns,
        runtime_contract_version="b-runtime/1",
        decision_policy_version="answer-decision/1",
        model_id="evo-0.5b",
        model_revision="rev-001",
        adapter_id="adapter-a",
        generation_config_version="gen-v1",
        system_prompt_version="sys-v1",
        retrieval_policy_version="ret-v1",
        history_projection_hash=projection_hash,
    )
    fields.update(overrides)
    builder = getattr(sr, "build_turn_request_identity", None)
    if builder is not None:
        try:
            return builder(**fields)
        except TypeError:
            pass
    cls = getattr(sr, "TurnRequestIdentity")
    return cls(**fields)


def request_hash(api: SimpleNamespace, identity: Any) -> str:
    return api.session_request.compute_turn_request_hash(identity)


def append_turn(
    api: SimpleNamespace,
    store: Any,
    session_id_value: str,
    owner_id: str,
    query: str,
    answer: Any,
    identity: Any,
    *,
    request_key: str = "req-0001",
    expected_last_turn_index: int | None = None,
):
    return store.append_turn(
        session_id_value,
        owner_id,
        query,
        answer,
        request_key=request_key,
        request_identity=identity,
        expected_last_turn_index=expected_last_turn_index,
    )


def create_session(store: Any, owner_id: str = "user:alice", title: str = "测试会话"):
    return store.create_session(owner_id, title)


def count_rows(path: Path) -> dict[str, int]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        out = {}
        for table in ("assistant_sessions", "assistant_turns", "knowledge_events", "knowledge_nodes", "knowledge_evidence"):
            try:
                out[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.Error:
                out[table] = 0
        return out
    finally:
        conn.close()


def table_dump(path: Path, table: str, order: str = "rowid") -> list[dict[str, Any]]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY {order}").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def event_id_for_turn(turn_id: str) -> str:
    return "evt_ans_" + turn_id


def expect_error(code: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Exception:
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        actual = getattr(exc, "code", None) or getattr(exc, "error_code", None) or str(exc)
        assert code in str(actual), f"期望错误码 {code}，实际 {type(exc).__name__}: {exc}"
        return exc
    raise AssertionError(f"期望抛出错误码 {code}，但调用成功返回")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def install_abort_trigger(path: Path, table: str, event: str, name: str, condition: str = "1") -> None:
    """测试故障注入：在指定表的 BEFORE INSERT/UPDATE 触发 ABORT（不修改生产代码）。"""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            f"CREATE TRIGGER IF NOT EXISTS {name} BEFORE {event} ON {table} "
            f"WHEN {condition} BEGIN SELECT RAISE(ABORT, 'INJECTED_{name}'); END;"
        )
        conn.commit()
    finally:
        conn.close()
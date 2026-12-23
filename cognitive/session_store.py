"""D3-B 会话持久化：SessionStore、完整 turn 校验与历史快照。"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any

from cognitive.canonical import (
    CanonicalError, canonical_json_v1, is_sha256, normalize_utc_timestamp, parse_json_strict_v1,
)
from cognitive.memory_port import AnswerDecision
from cognitive.session_request import (
    DECISIONS, SessionError, TurnRequestIdentity, compute_history_projection_hash,
    compute_turn_content_hash, compute_turn_request_hash, validate_turn_request_identity,
    validate_turn_request_key,
)


def _now() -> str:
    return normalize_utc_timestamp(__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat())


@dataclass(frozen=True)
class Session:
    id: str
    owner_id: str
    title: str
    status: str
    created_at: str
    updated_at: str
    last_turn_index: int


@dataclass(frozen=True)
class Turn:
    id: str
    session_id: str
    turn_index: int
    request_key: str
    request_hash: str
    user_text: str
    assistant_text: str
    decision: str
    refusal_reason: str
    model_id: str
    adapter_id: str
    readonly: bool
    used_node_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    conflict_ids: tuple[str, ...]
    version_map: dict[str, int]
    content_hash: str
    created_at: str

    @property
    def turn_id(self) -> str:
        return self.id


@dataclass(frozen=True)
class TurnAppendResult:
    turn: Turn
    replayed: bool
    turn_persisted: bool
    persistence_error: str | None = None
    request_key: str = ""
    request_hash: str = ""


@dataclass(frozen=True)
class HistoryLoadResult:
    turns: tuple[Turn, ...] = ()
    degraded: bool = False
    degradation_reason: str = ""
    last_valid_turn_index: int | None = None
    observed_max_turn_index: int | None = None
    scanned_turn_count: int = 0
    invalid_turn_count: int = 0
    first_invalid_turn_index: int | None = None
    validated_suffix_start: int | None = None
    validated_suffix_end: int | None = None
    readonly: bool = True


@dataclass(frozen=True)
class HistorySnapshot:
    session_id: str
    owner_id: str
    session_status: str
    session_last_turn_index: int
    turns: tuple[Turn, ...]
    history_projection_hash: str
    degraded: bool
    degradation_reason: str
    first_invalid_turn_index: int | None = None
    validated_suffix_start: int | None = None
    validated_suffix_end: int | None = None
    observed_max_turn_index: int | None = None


def assistant_answer_event_id(turn_id: str) -> str:
    return "evt_ans_" + turn_id


def _row_to_session(row: sqlite3.Row) -> Session:
    return Session(
        id=row["id"], owner_id=row["owner_id"], title=row["title"], status=row["status"],
        created_at=row["created_at"], updated_at=row["updated_at"],
        last_turn_index=row["last_turn_index"],
    )


def _row_to_turn(row: sqlite3.Row) -> Turn:
    def parse_json(text, expected_type, name):
        try:
            val = parse_json_strict_v1(text)
        except CanonicalError as exc:
            raise SessionError("TURN_INTEGRITY_ERROR", str(exc), "INVALID_JSON") from exc
        if not isinstance(val, expected_type):
            raise SessionError("TURN_INTEGRITY_ERROR", name, "INVALID_FIELD")
        return val

    def req_str(name, nonempty=True):
        v = row[name]
        if not isinstance(v, str) or (nonempty and not v.strip()):
            raise SessionError("TURN_INTEGRITY_ERROR", name, "INVALID_FIELD")
        return v

    used = parse_json(row["used_node_ids"], list, "used_node_ids")
    evid = parse_json(row["evidence_ids"], list, "evidence_ids")
    conf = parse_json(row["conflict_ids"], list, "conflict_ids")
    vmap = parse_json(row["version_map"], dict, "version_map")
    for lst in (used, evid, conf):
        if any(not isinstance(x, str) for x in lst):
            raise SessionError("TURN_INTEGRITY_ERROR", "array field", "INVALID_FIELD")
    for k, v in vmap.items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise SessionError("TURN_INTEGRITY_ERROR", "version_map", "INVALID_FIELD")
    readonly = row["readonly"]
    if readonly not in (0, 1) or isinstance(readonly, bool):
        raise SessionError("TURN_INTEGRITY_ERROR", "readonly", "INVALID_FIELD")
    return Turn(
        id=req_str("id"), session_id=req_str("session_id"),
        turn_index=row["turn_index"], request_key=req_str("request_key"),
        request_hash=req_str("request_hash"), user_text=req_str("user_text", nonempty=False),
        assistant_text=req_str("assistant_text", nonempty=False),
        decision=req_str("decision"), refusal_reason=req_str("refusal_reason", nonempty=False),
        model_id=req_str("model_id", nonempty=False), adapter_id=req_str("adapter_id", nonempty=False),
        readonly=bool(readonly), used_node_ids=tuple(used), evidence_ids=tuple(evid),
        conflict_ids=tuple(conf), version_map=dict(vmap), content_hash=req_str("content_hash"),
        created_at=req_str("created_at"),
    )


def verify_turn_complete(conn: sqlite3.Connection, session: Session, row: sqlite3.Row | Turn) -> Turn:
    """校验单 turn 字段、content_hash 与确定性 ASSISTANT_ANSWER 事件的完整绑定。"""
    if isinstance(row, Turn):
        turn = row
    else:
        if row["turn_index"] is None or isinstance(row["turn_index"], bool) or not isinstance(row["turn_index"], int) or row["turn_index"] < 1:
            raise SessionError("TURN_INTEGRITY_ERROR", "turn_index", "INVALID_FIELD")
        turn = _row_to_turn(row)
    if turn.session_id != session.id:
        raise SessionError("TURN_INTEGRITY_ERROR", "session mismatch", "INVALID_FIELD")
    if turn.turn_index < 1:
        raise SessionError("TURN_INTEGRITY_ERROR", "turn_index", "INVALID_FIELD")
    if turn.decision not in DECISIONS or not is_sha256(turn.request_hash) or not is_sha256(turn.content_hash):
        raise SessionError("TURN_INTEGRITY_ERROR", "field format", "INVALID_FIELD")
    try:
        created = normalize_utc_timestamp(turn.created_at)
    except CanonicalError as exc:
        raise SessionError("TURN_INTEGRITY_ERROR", str(exc), "INVALID_FIELD") from exc
    if created != turn.created_at:
        raise SessionError("TURN_INTEGRITY_ERROR", "created_at not canonical", "INVALID_FIELD")
    payload = {
        "hash_version": "turn-content/1", "session_id": turn.session_id,
        "owner_id": session.owner_id, "turn_id": turn.id, "turn_index": turn.turn_index,
        "request_key": turn.request_key, "request_hash": turn.request_hash,
        "user_text": turn.user_text, "assistant_text": turn.assistant_text,
        "decision": turn.decision, "refusal_reason": turn.refusal_reason,
        "model_id": turn.model_id, "adapter_id": turn.adapter_id, "readonly": turn.readonly,
        "used_node_ids": list(turn.used_node_ids), "evidence_ids": list(turn.evidence_ids),
        "conflict_ids": list(turn.conflict_ids), "version_map": turn.version_map,
        "created_at": turn.created_at,
    }
    try:
        expected_hash = compute_turn_content_hash(payload)
    except SessionError as exc:
        raise SessionError("TURN_INTEGRITY_ERROR", str(exc), "INVALID_FIELD") from exc
    if expected_hash != turn.content_hash:
        raise SessionError("TURN_INTEGRITY_ERROR", "content hash mismatch", "HASH_MISMATCH")
    ev_table = "knowledge_events" if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_events'"
    ).fetchone() else "assistant_events"
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (ev_table,)).fetchone():
        raise SessionError("TURN_INTEGRITY_ERROR", "event table missing", "EVENT_MISSING")
    ev = conn.execute(f"SELECT * FROM {ev_table} WHERE id=?", (assistant_answer_event_id(turn.id),)).fetchone()
    if ev is None:
        raise SessionError("TURN_INTEGRITY_ERROR", "event missing", "EVENT_MISSING")
    if (ev["event_type"] != "ASSISTANT_ANSWER" or ev["actor"] != "assistant"
            or ev["target_type"] != "conversation" or ev["target_id"] != turn.session_id
            or normalize_utc_timestamp(ev["created_at"]) != turn.created_at):
        raise SessionError("TURN_INTEGRITY_ERROR", "event binding mismatch", "EVENT_MISMATCH")
    try:
        ev_payload = parse_json_strict_v1(ev["payload"])
    except CanonicalError as exc:
        raise SessionError("TURN_INTEGRITY_ERROR", str(exc), "EVENT_PAYLOAD_INVALID") from exc
    if not isinstance(ev_payload, dict):
        raise SessionError("TURN_INTEGRITY_ERROR", "payload not object", "EVENT_PAYLOAD_INVALID")
    expected_bind = {
        "session_id": turn.session_id, "turn_id": turn.id, "turn_index": turn.turn_index,
        "turn_content_hash": turn.content_hash, "persisted": True,
    }
    for k, v in expected_bind.items():
        if ev_payload.get(k) != v:
            raise SessionError("TURN_INTEGRITY_ERROR", f"event {k} mismatch", "EVENT_MISMATCH")
    return turn


class SessionStore:
    def __init__(self, db):
        self.db = db

    def _require_writable(self):
        if getattr(self.db, "readonly", False):
            raise SessionError("SESSION_READONLY", "database is readonly", "SESSION_READONLY")

    @staticmethod
    def _conn_read(db):
        return db.connect()

    def _with_read_tx(self, fn):
        conn = self.db.connect()
        try:
            conn.execute("BEGIN")
            result = fn(conn)
            conn.execute("ROLLBACK")
            return result
        except Exception:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    # ---------------- sessions ----------------
    def create_session(self, owner_id: str, title: str = "") -> Session:
        self._require_writable()
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise SessionError("SESSION_VALIDATION_ERROR", "owner_id", "INVALID_FIELD")
        if not isinstance(title, str):
            raise SessionError("SESSION_VALIDATION_ERROR", "title", "INVALID_FIELD")
        title = title.strip()
        if len(title) > 200:
            raise SessionError("SESSION_VALIDATION_ERROR", "title too long", "INVALID_FIELD")
        now = _now()
        sid = "sess_" + uuid.uuid4().hex
        with self.db.write_unit() as unit:
            unit.execute(
                "INSERT INTO assistant_sessions(id,owner_id,title,status,created_at,updated_at,last_turn_index) VALUES(?,?,?,?,?,?,0)",
                (sid, owner_id, title, "ACTIVE", now, now),
            )
            row = unit.execute("SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (sid, owner_id)).fetchone()
        return _row_to_session(row)

    def get_session(self, session_id: str, owner_id: str) -> Session | None:
        conn = self.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (session_id, owner_id)
            ).fetchone()
            return _row_to_session(row) if row else None
        finally:
            conn.close()

    def list_sessions(self, owner_id: str, status: str | None = None) -> list[Session]:
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise SessionError("SESSION_VALIDATION_ERROR", "owner_id", "INVALID_FIELD")
        if status is not None and status not in ("ACTIVE", "ARCHIVED"):
            raise SessionError("SESSION_VALIDATION_ERROR", "status", "INVALID_FIELD")
        conn = self.db.connect()
        try:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM assistant_sessions WHERE owner_id=? ORDER BY updated_at DESC, id ASC", (owner_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM assistant_sessions WHERE owner_id=? AND status=? ORDER BY updated_at DESC, id ASC",
                    (owner_id, status),
                ).fetchall()
            return [_row_to_session(r) for r in rows]
        finally:
            conn.close()

    def archive_session(self, session_id: str, owner_id: str, actor: str) -> Session:
        self._require_writable()
        if not isinstance(actor, str) or not actor.strip():
            raise SessionError("SESSION_VALIDATION_ERROR", "actor", "INVALID_FIELD")
        with self.db.write_unit() as unit:
            row = unit.execute(
                "SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (session_id, owner_id)
            ).fetchone()
            if row is None:
                raise SessionError("SESSION_NOT_FOUND", "session not found")
            if row["status"] == "ACTIVE":
                now = _now()
                unit.execute(
                    "UPDATE assistant_sessions SET status='ARCHIVED', updated_at=? WHERE id=? AND owner_id=?",
                    (now, session_id, owner_id),
                )
                row = unit.execute(
                    "SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (session_id, owner_id)
                ).fetchone()
            return _row_to_session(row)

    # ---------------- queries ----------------
    def get_turn_by_request_key(self, session_id: str, owner_id: str,
                                request_key: str) -> Turn | None:
        """按 request_key 读取并校验轮次完整性与归属；不比较 request_hash（由调用方按原历史快照复核）。"""
        validate_turn_request_key(request_key)

        def op(conn):
            srow = conn.execute(
                "SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (session_id, owner_id)
            ).fetchone()
            if srow is None:
                raise SessionError("SESSION_NOT_FOUND", "session not found")
            session = _row_to_session(srow)
            row = conn.execute(
                "SELECT * FROM assistant_turns WHERE session_id=? AND request_key=?",
                (session_id, request_key),
            ).fetchone()
            if row is None:
                return None
            return verify_turn_complete(conn, session, row)

        return self._with_read_tx(op)

    def find_turn_by_request(self, session_id: str, owner_id: str, request_key: str, request_hash: str) -> Turn | None:
        validate_turn_request_key(request_key)
        if not is_sha256(request_hash):
            raise SessionError("TURN_VALIDATION_ERROR", "invalid request_hash", "INVALID_FIELD")

        def op(conn):
            srow = conn.execute(
                "SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (session_id, owner_id)
            ).fetchone()
            if srow is None:
                raise SessionError("SESSION_NOT_FOUND", "session not found")
            session = _row_to_session(srow)
            row = conn.execute(
                "SELECT * FROM assistant_turns WHERE session_id=? AND request_key=?",
                (session_id, request_key),
            ).fetchone()
            if row is None:
                return None
            turn = verify_turn_complete(conn, session, row)
            if turn.request_hash != request_hash:
                raise SessionError("IDEMPOTENCY_KEY_CONFLICT", "request hash mismatch", "IDEMPOTENCY_KEY_CONFLICT")
            return turn

        return self._with_read_tx(op)

    def _history_snapshot_internal(self, conn: sqlite3.Connection, session_id: str, owner_id: str,
                                   *, history_turns: int | None = None, limit: int | None = None,
                                   before_turn_index: int | None = None):
        if history_turns is not None and (isinstance(history_turns, bool) or not isinstance(history_turns, int) or history_turns < 0):
            raise SessionError("TURN_VALIDATION_ERROR", "history_turns", "INVALID_FIELD")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise SessionError("TURN_VALIDATION_ERROR", "limit", "INVALID_FIELD")
        if before_turn_index is not None and (isinstance(before_turn_index, bool) or not isinstance(before_turn_index, int) or before_turn_index < 1):
            raise SessionError("TURN_VALIDATION_ERROR", "before_turn_index", "INVALID_FIELD")
        srow = conn.execute(
            "SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (session_id, owner_id)
        ).fetchone()
        if srow is None:
            empty_hash = compute_history_projection_hash(())
            return None, empty_hash, HistoryLoadResult(
                turns=(), degraded=True, degradation_reason="SESSION_MISSING", readonly=True,
            )
        session = _row_to_session(srow)
        expected_high = session.last_turn_index
        rows = conn.execute(
            "SELECT * FROM assistant_turns WHERE session_id=? ORDER BY turn_index DESC", (session_id,)
        ).fetchall()
        by_index = {}
        observed_max = None
        for r in rows:
            idx = r["turn_index"]
            if isinstance(idx, int) and not isinstance(idx, bool):
                observed_max = idx if observed_max is None else max(observed_max, idx)
                by_index.setdefault(idx, []).append(r)
        valid_desc: list[Turn] = []
        degraded = False
        reason = ""
        first_invalid = None
        invalid_count = 0
        scanned = 0
        for idx in range(expected_high, 0, -1):
            scanned += 1
            candidates = by_index.get(idx)
            if not candidates:
                degraded = True
                reason = "TURN_GAP"
                first_invalid = idx
                invalid_count += 1
                break
            if len(candidates) != 1:
                degraded = True
                reason = "TURN_INDEX_INCONSISTENT"
                first_invalid = idx
                invalid_count += 1
                break
            try:
                t = verify_turn_complete(conn, session, candidates[0])
            except SessionError as exc:
                degraded = True
                reason = exc.reason or "INVALID_FIELD"
                first_invalid = idx
                invalid_count += 1
                break
            valid_desc.append(t)
        if observed_max != expected_high and not degraded:
            degraded = True
            reason = "SESSION_TURN_INDEX_MISMATCH"
        elif observed_max != expected_high and degraded and reason not in ("SESSION_TURN_INDEX_MISMATCH",):
            # 保留首个更具体原因，但附加不一致也属于 degraded（诊断以首个失败为准）
            pass
        valid_asc = list(reversed(valid_desc))
        suffix_start = valid_asc[0].turn_index if valid_asc else None
        suffix_end = valid_asc[-1].turn_index if valid_asc else None
        # 应用窗口/过滤（在完整性验证之后）
        projected = valid_asc
        if before_turn_index is not None:
            projected = [t for t in projected if t.turn_index < before_turn_index]
        if history_turns is not None:
            projected = projected[-history_turns:] if history_turns > 0 else []
        if limit is not None:
            projected = projected[-limit:]
        result = HistoryLoadResult(
            turns=tuple(projected), degraded=degraded, degradation_reason=reason,
            last_valid_turn_index=valid_asc[-1].turn_index if valid_asc else None,
            observed_max_turn_index=observed_max,
            scanned_turn_count=scanned, invalid_turn_count=invalid_count,
            first_invalid_turn_index=first_invalid,
            validated_suffix_start=suffix_start, validated_suffix_end=suffix_end,
            readonly=True,
        )
        projection_hash = compute_history_projection_hash(projected)
        return session, projection_hash, result

    def load_turns(self, session_id: str, owner_id: str, *, limit: int | None = None,
                   before_turn_index: int | None = None) -> HistoryLoadResult:
        def op(conn):
            session, _, result = self._history_snapshot_internal(
                conn, session_id, owner_id, limit=limit, before_turn_index=before_turn_index
            )
            if session is None:
                return result
            return result
        return self._with_read_tx(op)

    def load_history_snapshot(self, session_id: str, owner_id: str, history_turns: int = 6,
                              *, limit: int | None = None, before_turn_index: int | None = None) -> HistorySnapshot:
        def op(conn):
            session, phash, result = self._history_snapshot_internal(
                conn, session_id, owner_id, history_turns=history_turns, limit=limit,
                before_turn_index=before_turn_index,
            )
            if session is None:
                return HistorySnapshot(
                    session_id=session_id, owner_id=owner_id, session_status="MISSING",
                    session_last_turn_index=0, turns=(), history_projection_hash=phash,
                    degraded=True, degradation_reason="SESSION_MISSING", observed_max_turn_index=None,
                )
            return HistorySnapshot(
                session_id=session.id, owner_id=session.owner_id, session_status=session.status,
                session_last_turn_index=session.last_turn_index, turns=result.turns,
                history_projection_hash=phash, degraded=result.degraded,
                degradation_reason=result.degradation_reason,
                first_invalid_turn_index=result.first_invalid_turn_index,
                validated_suffix_start=result.validated_suffix_start,
                validated_suffix_end=result.validated_suffix_end,
                observed_max_turn_index=result.observed_max_turn_index,
            )
        return self._with_read_tx(op)

    # ---------------- append ----------------
    @staticmethod
    def _classify_integrity(exc: sqlite3.IntegrityError) -> str:
        msg = str(exc)
        if "UNIQUE constraint failed:" in msg:
            cols = msg.split("UNIQUE constraint failed:", 1)[1].strip()
            parts = [c.strip() for c in cols.split(",")]
            if set(parts) == {"assistant_turns.session_id", "assistant_turns.request_key"}:
                return "REQUEST_KEY_UNIQUE"
            if set(parts) == {"assistant_turns.session_id", "assistant_turns.turn_index"}:
                return "TURN_INDEX_UNIQUE"
            if parts == ["assistant_turns.id"]:
                return "TURN_PRIMARY_KEY_CONFLICT"
            if parts == ["knowledge_events.id"]:
                return "ASSISTANT_EVENT_PRIMARY_KEY_CONFLICT"
            return "OTHER_UNIQUE_CONSTRAINT"
        if "FOREIGN KEY constraint failed" in msg:
            return "FOREIGN_KEY_CONSTRAINT"
        if "NOT NULL constraint failed" in msg:
            return "NOT_NULL_CONSTRAINT"
        if "CHECK constraint failed" in msg:
            return "CHECK_CONSTRAINT"
        return "UNCLASSIFIED_PERSISTENCE_ERROR"

    def _recover_after_unique(self, session_id: str, owner_id: str, request_key: str,
                              request_hash: str, kind: str) -> TurnAppendResult:
        def op(conn):
            srow = conn.execute(
                "SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (session_id, owner_id)
            ).fetchone()
            if srow is None:
                raise SessionError("SESSION_NOT_FOUND", "session not found")
            session = _row_to_session(srow)
            row = conn.execute(
                "SELECT * FROM assistant_turns WHERE session_id=? AND request_key=?",
                (session_id, request_key),
            ).fetchone()
            if row is None:
                if kind == "REQUEST_KEY_UNIQUE":
                    raise SessionError("TURN_PERSISTENCE_ERROR", "request key conflict without row",
                                       "REQUEST_KEY_CONFLICT_WITHOUT_ROW")
                raise SessionError("TURN_SEQUENCE_CONFLICT", "turn index conflict", "TURN_SEQUENCE_CONFLICT")
            turn = verify_turn_complete(conn, session, row)
            if turn.request_hash == request_hash:
                return TurnAppendResult(turn=turn, replayed=True, turn_persisted=True,
                                        request_key=request_key, request_hash=request_hash)
            raise SessionError("IDEMPOTENCY_KEY_CONFLICT", "request hash mismatch", "IDEMPOTENCY_KEY_CONFLICT")
        return self._with_read_tx(op)

    def append_turn(self, session_id: str, owner_id: str, query: str, answer_result: Any, *,
                    request_key: str, request_identity: TurnRequestIdentity | dict,
                    expected_last_turn_index: int | None = None) -> TurnAppendResult:
        self._require_writable()
        validate_turn_request_key(request_key)
        if expected_last_turn_index is not None:
            if isinstance(expected_last_turn_index, bool) or not isinstance(expected_last_turn_index, int) or expected_last_turn_index < 0:
                raise SessionError("TURN_VALIDATION_ERROR", "expected_last_turn_index", "INVALID_FIELD")
        if not isinstance(query, str) or not query.strip():
            raise SessionError("TURN_VALIDATION_ERROR", "query", "INVALID_FIELD")
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise SessionError("SESSION_VALIDATION_ERROR", "owner_id", "INVALID_FIELD")
        identity_data = validate_turn_request_identity(request_identity)
        if identity_data["session_id"] != session_id or identity_data["owner_id"] != owner_id or identity_data["query"] != query:
            raise SessionError("TURN_VALIDATION_ERROR", "identity does not match request", "IDENTITY_MISMATCH")
        request_hash = compute_turn_request_hash(identity_data)
        try:
            with self.db.write_unit() as unit:
                conn = unit.conn
                srow = conn.execute(
                    "SELECT * FROM assistant_sessions WHERE id=? AND owner_id=?", (session_id, owner_id)
                ).fetchone()
                if srow is None:
                    raise SessionError("SESSION_NOT_FOUND", "session not found")
                session = _row_to_session(srow)
                existing = conn.execute(
                    "SELECT * FROM assistant_turns WHERE session_id=? AND request_key=?",
                    (session_id, request_key),
                ).fetchone()
                if existing is not None:
                    turn = verify_turn_complete(conn, session, existing)
                    if turn.request_hash == request_hash:
                        return TurnAppendResult(turn=turn, replayed=True, turn_persisted=True,
                                                request_key=request_key, request_hash=request_hash)
                    raise SessionError("IDEMPOTENCY_KEY_CONFLICT", "request hash mismatch", "IDEMPOTENCY_KEY_CONFLICT")
                if session.status == "ARCHIVED":
                    raise SessionError("SESSION_ARCHIVED", "session archived", "SESSION_ARCHIVED")
                if expected_last_turn_index is not None and session.last_turn_index != expected_last_turn_index:
                    raise SessionError("TURN_SEQUENCE_CONFLICT", "expected index mismatch", "TURN_SEQUENCE_CONFLICT")
                next_index = session.last_turn_index + 1
                now = _now()
                turn_id = "turn_" + uuid.uuid4().hex
                decision = getattr(answer_result, "decision", None)
                decision_value = decision.value if isinstance(decision, AnswerDecision) else str(decision or getattr(answer_result, "status", "NOT_FOUND"))
                qr = getattr(answer_result, "query_result", None)
                if qr is not None:
                    used_node_ids = [getattr(h, "node_id", "") for h in getattr(qr, "hits", ())]
                    evidence_ids = [getattr(c, "evidence_id", "") for c in getattr(qr, "citations", ())]
                    conflict_ids = [getattr(c, "relation_id", "") for c in getattr(qr, "conflicts", ())]
                else:
                    used_node_ids = [getattr(h, "node_id", "") for h in getattr(answer_result, "used_hits", ()) or ()]
                    evidence_ids = [getattr(c, "evidence_id", "") for c in getattr(answer_result, "citations", ()) or ()]
                    conflict_ids = [getattr(c, "relation_id", "") for c in getattr(answer_result, "conflicts", ()) or ()]
                if not used_node_ids:
                    used_node_ids = [getattr(n, "node_id", getattr(getattr(n, "node", None), "id", ""))
                                     for n in getattr(answer_result, "used_nodes", ()) or ()]
                versions = dict(getattr(answer_result, "versions", None) or getattr(answer_result, "version_map", {}) or {})
                versions = {str(k): int(v) for k, v in versions.items() if not isinstance(v, bool)}
                answer_text = getattr(answer_result, "answer", "") or getattr(answer_result, "text", "") or ""
                payload = {
                    "hash_version": "turn-content/1", "session_id": session_id, "owner_id": owner_id,
                    "turn_id": turn_id, "turn_index": next_index, "request_key": request_key,
                    "request_hash": request_hash, "user_text": query, "assistant_text": str(answer_text),
                    "decision": decision_value, "refusal_reason": str(getattr(answer_result, "refusal_reason", "") or ""),
                    "model_id": str(getattr(answer_result, "model_id", "") or ""),
                    "adapter_id": str(getattr(answer_result, "adapter_id", "") or ""),
                    "readonly": bool(getattr(answer_result, "readonly", False)),
                    "used_node_ids": used_node_ids, "evidence_ids": evidence_ids,
                    "conflict_ids": conflict_ids, "version_map": versions, "created_at": now,
                }
                content_hash = compute_turn_content_hash(payload)
                unit.execute(
                    """INSERT INTO assistant_turns(
                        id,session_id,turn_index,request_key,request_hash,user_text,assistant_text,
                        decision,refusal_reason,model_id,adapter_id,readonly,used_node_ids,evidence_ids,
                        conflict_ids,version_map,content_hash,created_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (turn_id, session_id, next_index, request_key, request_hash, query, str(answer_text),
                     decision_value, payload["refusal_reason"], payload["model_id"], payload["adapter_id"],
                     int(payload["readonly"]),
                     canonical_json_v1(used_node_ids).decode("utf-8"),
                     canonical_json_v1(evidence_ids).decode("utf-8"),
                     canonical_json_v1(conflict_ids).decode("utf-8"),
                     canonical_json_v1(versions).decode("utf-8"),
                     content_hash, now),
                )
                cur = unit.execute(
                    "UPDATE assistant_sessions SET last_turn_index=?, updated_at=? WHERE id=? AND owner_id=?",
                    (next_index, now, session_id, owner_id),
                )
                if cur.rowcount != 1:
                    raise SessionError("TURN_PERSISTENCE_ERROR", "session update failed", "SESSION_UPDATE_FAILED")
                ev_payload = {
                    "query": query, "decision": decision_value,
                    "status": str(getattr(answer_result, "status", decision_value) or decision_value),
                    "used_node_ids": used_node_ids, "evidence_ids": evidence_ids,
                    "conflict_ids": conflict_ids, "version_map": versions,
                    "refusal_reason": payload["refusal_reason"], "model_id": payload["model_id"],
                    "adapter": payload["adapter_id"], "readonly": payload["readonly"],
                    "session_id": session_id, "turn_id": turn_id, "turn_index": next_index,
                    "turn_content_hash": content_hash, "persisted": True,
                }
                # 研究库沿用 knowledge_events；独立产品库使用 assistant_events（不创建任何研究知识表）。
                audit_table = "knowledge_events" if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_events'"
                ).fetchone() else "assistant_events"
                if not conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (audit_table,)
                ).fetchone():
                    raise SessionError("TURN_PERSISTENCE_ERROR", "会话审计事件表不存在", "AUDIT_TABLE_MISSING")
                unit.execute(
                    f"INSERT INTO {audit_table}(id,event_type,actor,target_type,target_id,payload,created_at) VALUES(?,?,?,?,?,?,?)",
                    (assistant_answer_event_id(turn_id), "ASSISTANT_ANSWER", "assistant",
                     "conversation", session_id, canonical_json_v1(ev_payload).decode("utf-8"), now),
                )
                new_row = conn.execute("SELECT * FROM assistant_turns WHERE id=?", (turn_id,)).fetchone()
                turn = _row_to_turn(new_row)
                return TurnAppendResult(turn=turn, replayed=False, turn_persisted=True,
                                        request_key=request_key, request_hash=request_hash)
        except sqlite3.IntegrityError as exc:
            kind = self._classify_integrity(exc)
            if kind == "REQUEST_KEY_UNIQUE" or kind == "TURN_INDEX_UNIQUE":
                return self._recover_after_unique(session_id, owner_id, request_key, request_hash, kind)
            raise SessionError("TURN_PERSISTENCE_ERROR", str(exc), kind) from exc
        except sqlite3.Error as exc:
            raise SessionError("TURN_PERSISTENCE_ERROR", str(exc), "UNCLASSIFIED_PERSISTENCE_ERROR") from exc
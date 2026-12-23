"""D3-C 个人任务 Store：四态状态机、owner 隔离、乐观版本与写幂等。"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from cognitive.canonical import (
    CanonicalError, canonical_json_v1, is_sha256, normalize_utc_timestamp, parse_json_strict_v1,
)
from cognitive.session_request import SessionError, validate_turn_request_key

STATUSES = ("OPEN", "IN_PROGRESS", "DONE", "CANCELLED")
ALLOWED_TRANSITIONS = {
    "OPEN": {"IN_PROGRESS", "DONE", "CANCELLED"},
    "IN_PROGRESS": {"DONE", "CANCELLED"},
    "DONE": set(),
    "CANCELLED": set(),
}
TASK_UPDATE_FIELDS = ("title", "description", "priority", "due_at")


class TaskError(SessionError):
    pass


def _now() -> str:
    return normalize_utc_timestamp(datetime.now(timezone.utc).isoformat())


def _sha(data: bytes) -> str:
    return "sha256:" + __import__("hashlib").sha256(data).hexdigest()


@dataclass(frozen=True)
class PersonalTask:
    id: str
    owner_id: str
    title: str
    description: str
    status: str
    priority: int
    due_at: str
    created_at: str
    updated_at: str
    completed_at: str
    cancelled_at: str
    version: int
    created_by: str
    updated_by: str
    create_request_key: str = ""
    create_request_hash: str = ""


@dataclass(frozen=True)
class PersonalTaskEvent:
    id: int
    owner_id: str
    task_id: str
    event_type: str
    actor: str
    from_status: str
    to_status: str
    changes: dict[str, Any]
    reason: str
    task_version: int
    request_key: str
    request_hash: str
    occurred_at: str
    task_snapshot: dict[str, Any]
    task_snapshot_hash: str
    event_hash: str


@dataclass(frozen=True)
class CorruptEventRef:
    event_id: int | None
    owner_id: str
    task_id: str
    reason: str


@dataclass(frozen=True)
class TaskWriteResult:
    task: PersonalTask
    replayed: bool = False
    event_id: int | None = None
    outcome: str = "OK"
    code: str = ""
    automatic_action: bool = False


@dataclass(frozen=True)
class PersonalTaskEventPage:
    outcome: str
    task_exists: bool
    events: tuple[PersonalTaskEvent, ...] = ()
    corrupt: tuple[CorruptEventRef, ...] = ()
    next_cursor: str | None = None
    scanned_count: int = 0
    valid_count: int = 0
    corrupt_count: int = 0
    filtered_out_count: int = 0
    readonly: bool = True


@dataclass(frozen=True)
class PersonalTaskEventLookup:
    outcome: str
    event: PersonalTaskEvent | None = None
    reason: str = ""
    readonly: bool = True


def _row_to_task(row: sqlite3.Row) -> PersonalTask:
    return PersonalTask(**{f: row[f] for f in PersonalTask.__dataclass_fields__})


def task_snapshot(task: PersonalTask) -> dict[str, Any]:
    return {
        "snapshot_version": "task-snapshot/1",
        "id": task.id, "owner_id": task.owner_id, "title": task.title,
        "description": task.description, "status": task.status, "priority": task.priority,
        "due_at": task.due_at, "created_at": task.created_at, "updated_at": task.updated_at,
        "completed_at": task.completed_at, "cancelled_at": task.cancelled_at,
        "version": task.version, "created_by": task.created_by, "updated_by": task.updated_by,
    }


def event_payload_for_hash(event: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "owner_id", "task_id", "event_type", "actor", "from_status", "to_status",
        "changes", "reason", "task_version", "request_key", "request_hash",
        "occurred_at", "task_snapshot_hash",
    )
    payload = {"event_hash_version": "task-event/1"}
    for f in fields:
        payload[f] = event[f]
    return payload


def _hash_json(value: Any) -> str:
    return _sha(canonical_json_v1(value))


def _validate_text(value, name, *, min_len=0, max_len=None, trim=False):
    if not isinstance(value, str):
        raise TaskError("TASK_VALIDATION_ERROR", f"{name} must be str", f"INVALID_FIELD:{name}")
    if trim:
        value = value.strip()
    if len(value) < min_len or (max_len is not None and len(value) > max_len):
        raise TaskError("TASK_VALIDATION_ERROR", f"invalid {name}", f"INVALID_FIELD:{name}")
    return value


def _validate_due(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TaskError("TASK_VALIDATION_ERROR", "due_at", "INVALID_FIELD:due_at")
    if value == "":
        return ""
    try:
        return normalize_utc_timestamp(value)
    except CanonicalError as exc:
        raise TaskError("TASK_VALIDATION_ERROR", str(exc), "INVALID_FIELD:due_at") from exc


def _validate_priority(value):
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= 100):
        raise TaskError("TASK_VALIDATION_ERROR", "priority", "INVALID_FIELD:priority")
    return value


def _validate_expected_version(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TaskError("TASK_VALIDATION_ERROR", "expected_version", "INVALID_FIELD:expected_version")
    return value


class PersonalTaskStore:
    def __init__(self, db):
        self.db = db

    def _require_writable(self):
        if getattr(self.db, "readonly", False):
            raise TaskError("TASK_READONLY", "database readonly", "TASK_READONLY")

    def get_task(self, task_id: str, owner_id: str) -> PersonalTask | None:
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise TaskError("TASK_VALIDATION_ERROR", "owner_id", "INVALID_FIELD:owner_id")
        conn = self.db.connect()
        try:
            row = conn.execute(
                "SELECT * FROM personal_tasks WHERE id=? AND owner_id=?", (task_id, owner_id)
            ).fetchone()
            return _row_to_task(row) if row else None
        finally:
            conn.close()

    def list_tasks(self, *, owner_id: str, status: str | None = None,
                   due_before: str | None = None, limit: int | None = None) -> list[PersonalTask]:
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise TaskError("TASK_VALIDATION_ERROR", "owner_id", "INVALID_FIELD:owner_id")
        if status is not None and status not in STATUSES:
            raise TaskError("TASK_VALIDATION_ERROR", "status", "INVALID_FIELD:status")
        due = None
        if due_before is not None:
            due = _validate_due(due_before)
            if due == "":
                raise TaskError("TASK_VALIDATION_ERROR", "due_before", "INVALID_FIELD:due_before")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise TaskError("TASK_VALIDATION_ERROR", "limit", "INVALID_FIELD:limit")
        sql = "SELECT * FROM personal_tasks WHERE owner_id=?"
        params: list[Any] = [owner_id]
        if status is not None:
            sql += " AND status=?"; params.append(status)
        if due is not None:
            sql += " AND due_at <> '' AND due_at <= ?"; params.append(due)
        sql += " ORDER BY created_at ASC, id ASC"
        if limit is not None:
            sql += " LIMIT ?"; params.append(limit)
        conn = self.db.connect()
        try:
            return [_row_to_task(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def _insert_event(self, unit, task: PersonalTask, *, event_type: str, actor: str,
                      from_status: str, to_status: str, changes: dict[str, Any], reason: str,
                      request_key: str, request_hash: str, occurred_at: str) -> tuple[int, PersonalTaskEvent]:
        snap = task_snapshot(task)
        snap_hash = _hash_json(snap)
        base = {
            "owner_id": task.owner_id, "task_id": task.id, "event_type": event_type,
            "actor": actor, "from_status": from_status, "to_status": to_status,
            "changes": changes, "reason": reason, "task_version": task.version,
            "request_key": request_key, "request_hash": request_hash,
            "occurred_at": occurred_at, "task_snapshot_hash": snap_hash,
        }
        ev_hash = _hash_json(event_payload_for_hash(base))
        cur = unit.execute(
            """INSERT INTO personal_task_events(
                owner_id,task_id,event_type,actor,from_status,to_status,changes,reason,
                task_version,request_key,request_hash,occurred_at,task_snapshot,
                task_snapshot_hash,event_hash
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (task.owner_id, task.id, event_type, actor, from_status, to_status,
             canonical_json_v1(changes).decode("utf-8"), reason, task.version,
             request_key, request_hash, occurred_at, canonical_json_v1(snap).decode("utf-8"),
             snap_hash, ev_hash),
        )
        ev = PersonalTaskEvent(
            id=int(cur.lastrowid), owner_id=task.owner_id, task_id=task.id, event_type=event_type,
            actor=actor, from_status=from_status, to_status=to_status, changes=changes,
            reason=reason, task_version=task.version, request_key=request_key,
            request_hash=request_hash, occurred_at=occurred_at, task_snapshot=snap,
            task_snapshot_hash=snap_hash, event_hash=ev_hash,
        )
        return ev.id, ev

    def _fetch_event_by_key(self, conn, owner_id, task_id, request_key):
        return conn.execute(
            "SELECT * FROM personal_task_events WHERE owner_id=? AND task_id=? AND request_key=?",
            (owner_id, task_id, request_key),
        ).fetchone()

    def create_task(self, *, owner_id: str, title: str, description: str = "",
                    priority: int = 50, due_at: str | None = None, actor: str,
                    request_key: str | None = None) -> TaskWriteResult:
        self._require_writable()
        owner_id = _validate_text(owner_id, "owner_id", min_len=1)
        actor = _validate_text(actor, "actor", min_len=1)
        title = _validate_text(title, "title", min_len=1, max_len=200, trim=True)
        description = _validate_text(description, "description", max_len=4000)
        priority = _validate_priority(priority)
        due = _validate_due(due_at)
        if request_key is not None:
            try:
                validate_turn_request_key(request_key)
            except SessionError as exc:
                raise TaskError("TASK_VALIDATION_ERROR", str(exc), "REQUEST_KEY_INVALID") from exc
        req_hash = ""
        if request_key is not None:
            req_hash = _hash_json({
                "hash_version": "task-create-request/1", "owner_id": owner_id,
                "title": title, "description": description, "priority": priority,
                "due_at": due, "actor": actor,
            })
        try:
            with self.db.write_unit() as unit:
                conn = unit.conn
                if request_key is not None:
                    existing = conn.execute(
                        "SELECT * FROM personal_tasks WHERE owner_id=? AND create_request_key=?",
                        (owner_id, request_key),
                    ).fetchone()
                    if existing is not None:
                        if existing["create_request_hash"] != req_hash:
                            raise TaskError("TASK_IDEMPOTENCY_CONFLICT", "create request hash mismatch")
                        ev = conn.execute(
                            "SELECT id FROM personal_task_events WHERE owner_id=? AND task_id=? AND event_type='TASK_CREATED' ORDER BY id ASC LIMIT 1",
                            (owner_id, existing["id"]),
                        ).fetchone()
                        return TaskWriteResult(task=_row_to_task(existing), replayed=True,
                                               event_id=ev["id"] if ev else None, outcome="REPLAYED")
                now = _now()
                tid = "pt_" + uuid.uuid4().hex
                unit.execute(
                    """INSERT INTO personal_tasks(
                        id,owner_id,title,description,status,priority,due_at,created_at,updated_at,
                        completed_at,cancelled_at,version,created_by,updated_by,
                        create_request_key,create_request_hash
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (tid, owner_id, title, description, "OPEN", priority, due,
                     now, now, "", "", 1, actor, actor,
                     request_key or "", req_hash),
                )
                row = conn.execute("SELECT * FROM personal_tasks WHERE id=?", (tid,)).fetchone()
                task = _row_to_task(row)
                ev_id, _ = self._insert_event(
                    unit, task, event_type="TASK_CREATED", actor=actor, from_status="", to_status="OPEN",
                    changes={}, reason="", request_key=request_key or "", request_hash=req_hash,
                    occurred_at=now,
                )
                return TaskWriteResult(task=task, replayed=False, event_id=ev_id)
        except sqlite3.IntegrityError as exc:
            if request_key is not None and "personal_tasks.create_request_key" in str(exc) or (
                request_key is not None and "personal_tasks.owner_id, personal_tasks.create_request_key" in str(exc)
            ):
                conn = self.db.connect()
                try:
                    existing = conn.execute(
                        "SELECT * FROM personal_tasks WHERE owner_id=? AND create_request_key=?",
                        (owner_id, request_key),
                    ).fetchone()
                    if existing is None:
                        raise TaskError("TASK_PERSISTENCE_ERROR", str(exc), "CREATE_CONFLICT_WITHOUT_ROW") from exc
                    if existing["create_request_hash"] != req_hash:
                        raise TaskError("TASK_IDEMPOTENCY_CONFLICT", "create request hash mismatch") from exc
                    ev = conn.execute(
                        "SELECT id FROM personal_task_events WHERE owner_id=? AND task_id=? AND event_type='TASK_CREATED' ORDER BY id ASC LIMIT 1",
                        (owner_id, existing["id"]),
                    ).fetchone()
                    return TaskWriteResult(task=_row_to_task(existing), replayed=True,
                                           event_id=ev["id"] if ev else None, outcome="REPLAYED")
                finally:
                    conn.close()
            raise TaskError("TASK_PERSISTENCE_ERROR", str(exc), "PERSISTENCE_ERROR") from exc

    def _normalize_changes(self, changes: Any) -> dict[str, Any]:
        if not isinstance(changes, dict) or not changes or any(k not in TASK_UPDATE_FIELDS for k in changes):
            raise TaskError("TASK_VALIDATION_ERROR", "invalid changes", "INVALID_CHANGES")
        out = {}
        if "title" in changes:
            out["title"] = _validate_text(changes["title"], "title", min_len=1, max_len=200, trim=True)
        if "description" in changes:
            out["description"] = _validate_text(changes["description"], "description", max_len=4000)
        if "priority" in changes:
            out["priority"] = _validate_priority(changes["priority"])
        if "due_at" in changes:
            out["due_at"] = _validate_due(changes["due_at"])
        return out

    def update_task(self, *, task_id: str, owner_id: str, actor: str, expected_version: int,
                    changes: dict[str, Any], request_key: str | None = None) -> TaskWriteResult:
        self._require_writable()
        owner_id = _validate_text(owner_id, "owner_id", min_len=1)
        actor = _validate_text(actor, "actor", min_len=1)
        expected_version = _validate_expected_version(expected_version)
        norm = self._normalize_changes(changes)
        if request_key is not None:
            try:
                validate_turn_request_key(request_key)
            except SessionError as exc:
                raise TaskError("TASK_VALIDATION_ERROR", str(exc), "REQUEST_KEY_INVALID") from exc
        req_hash = ""
        if request_key is not None:
            req_hash = _hash_json({
                "hash_version": "task-update-request/1", "operation": "update",
                "owner_id": owner_id, "task_id": task_id, "actor": actor,
                "expected_version": expected_version, "changes": norm,
            })
        with self.db.write_unit() as unit:
            conn = unit.conn
            row = conn.execute("SELECT * FROM personal_tasks WHERE id=? AND owner_id=?", (task_id, owner_id)).fetchone()
            if row is None:
                raise TaskError("TASK_NOT_FOUND", "task not found")
            current = _row_to_task(row)
            if request_key is not None:
                ev = self._fetch_event_by_key(conn, owner_id, task_id, request_key)
                if ev is not None:
                    if ev["request_hash"] != req_hash:
                        raise TaskError("TASK_IDEMPOTENCY_CONFLICT", "update request hash mismatch")
                    if expected_version != current.version - 1 or current.version != ev["task_version"]:
                        raise TaskError("TASK_VERSION_CONFLICT", "replay version conflict")
                    return TaskWriteResult(task=current, replayed=True, event_id=ev["id"], outcome="REPLAYED")
            if expected_version != current.version:
                raise TaskError("TASK_VERSION_CONFLICT", "expected version mismatch")
            diff = {}
            for f in TASK_UPDATE_FIELDS:
                if f in norm and getattr(current, f) != norm[f]:
                    diff[f] = {"old": getattr(current, f), "new": norm[f]}
            if not diff:
                return TaskWriteResult(task=current, replayed=False, event_id=None,
                                       outcome="NO_CHANGES", code="TASK_NO_CHANGES")
            now = _now()
            sets = ["version=?", "updated_at=?", "updated_by=?"]
            vals: list[Any] = [current.version + 1, now, actor]
            for f in TASK_UPDATE_FIELDS:
                if f in norm:
                    sets.append(f"{f}=?"); vals.append(norm[f])
            vals += [task_id, owner_id, current.version]
            cur = unit.execute(
                f"UPDATE personal_tasks SET {','.join(sets)} WHERE id=? AND owner_id=? AND version=?",
                vals,
            )
            if cur.rowcount != 1:
                raise TaskError("TASK_VERSION_CONFLICT", "concurrent update")
            updated = _row_to_task(conn.execute("SELECT * FROM personal_tasks WHERE id=?", (task_id,)).fetchone())
            ev_id, _ = self._insert_event(
                unit, updated, event_type="TASK_UPDATED", actor=actor,
                from_status=current.status, to_status=current.status, changes=diff, reason="",
                request_key=request_key or "", request_hash=req_hash, occurred_at=now,
            )
            return TaskWriteResult(task=updated, replayed=False, event_id=ev_id)

    def change_task_status(self, *, task_id: str, owner_id: str, actor: str, expected_version: int,
                           to_status: str, reason: str = "", request_key: str | None = None) -> TaskWriteResult:
        self._require_writable()
        owner_id = _validate_text(owner_id, "owner_id", min_len=1)
        actor = _validate_text(actor, "actor", min_len=1)
        expected_version = _validate_expected_version(expected_version)
        if to_status not in STATUSES:
            raise TaskError("TASK_VALIDATION_ERROR", "unknown to_status", "INVALID_FIELD:to_status")
        reason = _validate_text(reason, "reason", max_len=1000)
        if request_key is not None:
            try:
                validate_turn_request_key(request_key)
            except SessionError as exc:
                raise TaskError("TASK_VALIDATION_ERROR", str(exc), "REQUEST_KEY_INVALID") from exc
        req_hash = ""
        if request_key is not None:
            req_hash = _hash_json({
                "hash_version": "task-status-request/1", "operation": "status",
                "owner_id": owner_id, "task_id": task_id, "actor": actor,
                "expected_version": expected_version, "to_status": to_status, "reason": reason,
            })
        with self.db.write_unit() as unit:
            conn = unit.conn
            row = conn.execute("SELECT * FROM personal_tasks WHERE id=? AND owner_id=?", (task_id, owner_id)).fetchone()
            if row is None:
                raise TaskError("TASK_NOT_FOUND", "task not found")
            current = _row_to_task(row)
            if request_key is not None:
                ev = self._fetch_event_by_key(conn, owner_id, task_id, request_key)
                if ev is not None:
                    if ev["request_hash"] != req_hash:
                        raise TaskError("TASK_IDEMPOTENCY_CONFLICT", "status request hash mismatch")
                    if expected_version != current.version - 1 or current.version != ev["task_version"]:
                        raise TaskError("TASK_VERSION_CONFLICT", "replay version conflict")
                    return TaskWriteResult(task=current, replayed=True, event_id=ev["id"], outcome="REPLAYED")
            if expected_version != current.version:
                raise TaskError("TASK_VERSION_CONFLICT", "expected version mismatch")
            if to_status not in ALLOWED_TRANSITIONS.get(current.status, set()):
                raise TaskError("TASK_INVALID_TRANSITION", f"{current.status}->{to_status}")
            now = _now()
            completed = now if to_status == "DONE" else ""
            cancelled = now if to_status == "CANCELLED" else ""
            cur = unit.execute(
                """UPDATE personal_tasks SET status=?, completed_at=?, cancelled_at=?,
                   version=?, updated_at=?, updated_by=? WHERE id=? AND owner_id=? AND version=?""",
                (to_status, completed, cancelled, current.version + 1, now, actor,
                 task_id, owner_id, current.version),
            )
            if cur.rowcount != 1:
                raise TaskError("TASK_VERSION_CONFLICT", "concurrent status update")
            updated = _row_to_task(conn.execute("SELECT * FROM personal_tasks WHERE id=?", (task_id,)).fetchone())
            diff = {"status": {"old": current.status, "new": to_status}}
            if completed != current.completed_at:
                diff["completed_at"] = {"old": current.completed_at, "new": completed}
            if cancelled != current.cancelled_at:
                diff["cancelled_at"] = {"old": current.cancelled_at, "new": cancelled}
            ev_id, _ = self._insert_event(
                unit, updated, event_type="TASK_STATUS_CHANGED", actor=actor,
                from_status=current.status, to_status=to_status, changes=diff, reason=reason,
                request_key=request_key or "", request_hash=req_hash, occurred_at=now,
            )
            return TaskWriteResult(task=updated, replayed=False, event_id=ev_id)
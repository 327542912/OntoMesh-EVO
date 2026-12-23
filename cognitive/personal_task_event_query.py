"""D3-C 个人任务事件独立只读查询（HMAC 游标、损坏诊断与快照分页）。"""
from __future__ import annotations

import base64
import hashlib
import hmac
import sqlite3
from typing import Any

from cognitive.canonical import (
    CanonicalError, canonical_json_v1, is_sha256, normalize_utc_timestamp, parse_json_strict_v1,
)
from cognitive.personal_task_store import (
    PersonalTaskEvent, PersonalTaskEventLookup, PersonalTaskEventPage, CorruptEventRef,
    TaskError, event_payload_for_hash, _hash_json,
)
from memory.database import Database

_EVENT_TYPES = ("TASK_CREATED", "TASK_UPDATED", "TASK_STATUS_CHANGED")
_STATUSES = ("OPEN", "IN_PROGRESS", "DONE", "CANCELLED")
_SNAPSHOT_FIELDS = {
    "snapshot_version", "id", "owner_id", "title", "description", "status", "priority",
    "due_at", "created_at", "updated_at", "completed_at", "cancelled_at", "version",
    "created_by", "updated_by",
}


def _b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64d(text: str) -> bytes:
    if not isinstance(text, str) or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for c in text):
        raise ValueError("bad base64url")
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _corrupt_reason(reason: str) -> str:
    return reason or "INVALID_FIELD"


def validate_event_row(row: sqlite3.Row, task_owner_id: str) -> PersonalTaskEvent:
    """严格校验事件行；失败抛 TaskError("EVENT_CORRUPT", reason=...)（内部使用）。"""
    def fail(reason: str, detail: str = ""):
        raise TaskError("EVENT_CORRUPT", detail or reason, reason)

    if row["owner_id"] != task_owner_id:
        fail("OWNER_MISMATCH")
    if row["event_type"] not in _EVENT_TYPES:
        fail("INVALID_FIELD")
    if not isinstance(row["actor"], str) or not row["actor"].strip():
        fail("INVALID_FIELD")
    if row["to_status"] not in _STATUSES:
        fail("INVALID_FIELD")
    if isinstance(row["task_version"], bool) or not isinstance(row["task_version"], int) or row["task_version"] < 1:
        fail("INVALID_FIELD")
    try:
        changes = parse_json_strict_v1(row["changes"])
        snap = parse_json_strict_v1(row["task_snapshot"])
    except CanonicalError as exc:
        fail("INVALID_JSON", str(exc))
    if not isinstance(changes, dict) or not isinstance(snap, dict):
        fail("INVALID_FIELD")
    if set(snap.keys()) != _SNAPSHOT_FIELDS or snap.get("snapshot_version") != "task-snapshot/1":
        fail("SNAPSHOT_INVALID")
    if snap["id"] != row["task_id"] or snap["owner_id"] != row["owner_id"]:
        fail("SNAPSHOT_MISMATCH")
    if snap["version"] != row["task_version"] or snap["status"] != row["to_status"]:
        fail("VERSION_MISMATCH")
    if snap["status"] not in _STATUSES:
        fail("INVALID_FIELD")
    if isinstance(snap["priority"], bool) or not isinstance(snap["priority"], int) or not (0 <= snap["priority"] <= 100):
        fail("INVALID_FIELD")
    try:
        for f in ("created_at", "updated_at"):
            if normalize_utc_timestamp(snap[f]) != snap[f]:
                fail("INVALID_FIELD")
        for f in ("due_at", "completed_at", "cancelled_at"):
            if snap[f] != "" and normalize_utc_timestamp(snap[f]) != snap[f]:
                fail("INVALID_FIELD")
        if normalize_utc_timestamp(row["occurred_at"]) != row["occurred_at"]:
            fail("INVALID_FIELD")
    except CanonicalError:
        fail("INVALID_FIELD")
    if snap["status"] == "DONE" and (not snap["completed_at"] or snap["cancelled_at"]):
        fail("INVALID_FIELD")
    if snap["status"] == "CANCELLED" and (not snap["cancelled_at"] or snap["completed_at"]):
        fail("INVALID_FIELD")
    if snap["status"] in ("OPEN", "IN_PROGRESS") and (snap["completed_at"] or snap["cancelled_at"]):
        fail("INVALID_FIELD")
    snap_hash = _hash_json(snap)
    if snap_hash != row["task_snapshot_hash"]:
        fail("SNAPSHOT_HASH_MISMATCH")
    base = {
        "owner_id": row["owner_id"], "task_id": row["task_id"], "event_type": row["event_type"],
        "actor": row["actor"], "from_status": row["from_status"], "to_status": row["to_status"],
        "changes": changes, "reason": row["reason"], "task_version": row["task_version"],
        "request_key": row["request_key"], "request_hash": row["request_hash"],
        "occurred_at": row["occurred_at"], "task_snapshot_hash": row["task_snapshot_hash"],
    }
    if _hash_json(event_payload_for_hash(base)) != row["event_hash"]:
        fail("EVENT_HASH_MISMATCH")
    if row["request_key"] and not is_sha256(row["request_hash"]):
        fail("INVALID_FIELD")
    if not row["request_key"] and row["request_hash"] != "":
        fail("INVALID_FIELD")
    return PersonalTaskEvent(
        id=row["id"], owner_id=row["owner_id"], task_id=row["task_id"],
        event_type=row["event_type"], actor=row["actor"], from_status=row["from_status"],
        to_status=row["to_status"], changes=changes, reason=row["reason"],
        task_version=row["task_version"], request_key=row["request_key"],
        request_hash=row["request_hash"], occurred_at=row["occurred_at"],
        task_snapshot=snap, task_snapshot_hash=row["task_snapshot_hash"],
        event_hash=row["event_hash"],
    )


class PersonalTaskEventQuery:
    def __init__(self, db_or_path, cursor_hmac_key: bytes | bytearray):
        if not isinstance(cursor_hmac_key, (bytes, bytearray)) or len(cursor_hmac_key) < 32:
            raise ValueError("cursor_hmac_key must be at least 32 bytes")
        self._key = bytes(cursor_hmac_key)
        path = db_or_path.path if isinstance(db_or_path, Database) else db_or_path
        self.db = Database(path, readonly=True)

    def _read_tx(self, fn):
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

    @staticmethod
    def _validate_owner_task(owner_id, task_id):
        if not isinstance(owner_id, str) or not owner_id.strip() or not isinstance(task_id, str) or not task_id.strip():
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "owner_id/task_id", "INVALID_FIELD")

    @staticmethod
    def _filters(since, until, event_types, actor, limit):
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= 200):
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "limit", "INVALID_LIMIT")
        def norm_ts(v, name):
            if v is None:
                return None
            if not isinstance(v, str):
                raise TaskError("TASK_QUERY_VALIDATION_ERROR", name, "INVALID_TIME")
            try:
                return normalize_utc_timestamp(v)
            except CanonicalError as exc:
                raise TaskError("TASK_QUERY_VALIDATION_ERROR", str(exc), "INVALID_TIME") from exc
        s = norm_ts(since, "since")
        u = norm_ts(until, "until")
        if s is not None and u is not None and s > u:
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "since > until", "INVALID_TIME")
        if event_types is not None:
            if isinstance(event_types, str) or not hasattr(event_types, "__iter__"):
                raise TaskError("TASK_QUERY_VALIDATION_ERROR", "event_types", "INVALID_FILTER")
            et = tuple(sorted(set(event_types)))
            if any(x not in _EVENT_TYPES for x in et):
                raise TaskError("TASK_QUERY_VALIDATION_ERROR", "event_types", "INVALID_FILTER")
        else:
            et = None
        if actor is not None:
            if not isinstance(actor, str) or not actor.strip():
                raise TaskError("TASK_QUERY_VALIDATION_ERROR", "actor", "INVALID_FILTER")
        return {"since": s, "until": u, "event_types": et, "actor": actor, "limit": limit}

    def _sign(self, payload: bytes) -> str:
        return _b64e(hmac.new(self._key, b"task-event-cursor-v1." + payload, hashlib.sha256).digest())

    def _encode_cursor(self, owner_id, task_id, filters, high_water, last_scanned):
        payload_obj = {
            "cursor_version": "v1", "owner_id": owner_id, "task_id": task_id,
            "filters": filters, "snapshot_high_water_id": high_water,
            "last_scanned_id": last_scanned,
        }
        payload = canonical_json_v1(payload_obj)
        return f"v1.{_b64e(payload)}.{self._sign(payload)}"

    def _decode_cursor(self, cursor, owner_id, task_id, filters):
        if not isinstance(cursor, str):
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "cursor", "CURSOR_INVALID")
        parts = cursor.split(".")
        if len(parts) != 3 or parts[0] != "v1":
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "cursor format", "CURSOR_INVALID")
        try:
            payload = _b64d(parts[1])
            sig = _b64d(parts[2])
            if not hmac.compare_digest(sig, hmac.new(self._key, b"task-event-cursor-v1." + payload, hashlib.sha256).digest()):
                raise TaskError("TASK_QUERY_VALIDATION_ERROR", "cursor signature", "CURSOR_SIGNATURE_INVALID")
            obj = parse_json_strict_v1(payload)
        except TaskError:
            raise
        except Exception as exc:
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", str(exc), "CURSOR_INVALID") from exc
        if not isinstance(obj, dict) or canonical_json_v1(obj) != payload:
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "cursor canonical", "CURSOR_INVALID")
        if (obj.get("cursor_version") != "v1" or obj.get("owner_id") != owner_id
                or obj.get("task_id") != task_id or obj.get("filters") != filters):
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "cursor binding mismatch", "CURSOR_MISMATCH")
        high = obj.get("snapshot_high_water_id")
        last = obj.get("last_scanned_id")
        if (isinstance(high, bool) or not isinstance(high, int) or high < 0
                or isinstance(last, bool) or not isinstance(last, int) or last < 0 or last > high):
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "cursor positions", "CURSOR_INVALID")
        return high, last

    @staticmethod
    def _matches(event: PersonalTaskEvent, filters) -> bool:
        if filters["since"] is not None and event.occurred_at < filters["since"]:
            return False
        if filters["until"] is not None and event.occurred_at > filters["until"]:
            return False
        if filters["event_types"] is not None and event.event_type not in filters["event_types"]:
            return False
        if filters["actor"] is not None and event.actor != filters["actor"]:
            return False
        return True

    def get_event(self, *, owner_id: str, task_id: str, event_id: int) -> PersonalTaskEventLookup:
        self._validate_owner_task(owner_id, task_id)
        if isinstance(event_id, bool) or not isinstance(event_id, int) or event_id < 1:
            raise TaskError("TASK_QUERY_VALIDATION_ERROR", "event_id", "INVALID_FIELD")

        def op(conn):
            task = conn.execute(
                "SELECT owner_id FROM personal_tasks WHERE id=? AND owner_id=?", (task_id, owner_id)
            ).fetchone()
            if task is None:
                return PersonalTaskEventLookup(outcome="TASK_NOT_FOUND")
            row = conn.execute(
                "SELECT * FROM personal_task_events WHERE id=? AND owner_id=? AND task_id=?",
                (event_id, owner_id, task_id),
            ).fetchone()
            if row is None:
                return PersonalTaskEventLookup(outcome="EVENT_NOT_FOUND")
            try:
                ev = validate_event_row(row, owner_id)
                return PersonalTaskEventLookup(outcome="FOUND", event=ev)
            except TaskError as exc:
                return PersonalTaskEventLookup(outcome="EVENT_CORRUPT", reason=_corrupt_reason(exc.reason))
        return self._read_tx(op)

    def list_events(self, *, owner_id: str, task_id: str, since: str | None = None,
                    until: str | None = None, event_types=None, actor: str | None = None,
                    limit: int = 20, cursor: str | None = None) -> PersonalTaskEventPage:
        self._validate_owner_task(owner_id, task_id)
        filters = self._filters(since, until, event_types, actor, limit)

        def op(conn):
            decoded = self._decode_cursor(cursor, owner_id, task_id, filters) if cursor is not None else None
            task = conn.execute(
                "SELECT owner_id FROM personal_tasks WHERE id=? AND owner_id=?", (task_id, owner_id)
            ).fetchone()
            if task is None:
                return PersonalTaskEventPage(outcome="TASK_NOT_FOUND", task_exists=False)
            if decoded is not None:
                high_water, last_scanned = decoded
            else:
                row = conn.execute(
                    "SELECT COALESCE(MAX(id), 0) AS m FROM personal_task_events WHERE owner_id=? AND task_id=?",
                    (owner_id, task_id),
                ).fetchone()
                high_water = int(row["m"])
                last_scanned = 0
            rows = conn.execute(
                "SELECT * FROM personal_task_events WHERE owner_id=? AND task_id=? AND id>? AND id<=? ORDER BY id ASC",
                (owner_id, task_id, last_scanned, high_water),
            ).fetchall()
            events = []
            corrupt = []
            scanned = valid = bad = filtered = 0
            scanned_last = last_scanned
            for row in rows:
                scanned += 1
                scanned_last = row["id"]
                try:
                    ev = validate_event_row(row, owner_id)
                except TaskError as exc:
                    bad += 1
                    corrupt.append(CorruptEventRef(row["id"], row["owner_id"], row["task_id"], _corrupt_reason(exc.reason)))
                    continue
                if not self._matches(ev, filters):
                    filtered += 1
                    continue
                events.append(ev)
                valid += 1
                if valid >= limit:
                    break
            if scanned_last >= high_water:
                next_cursor = None
            else:
                next_cursor = self._encode_cursor(owner_id, task_id, filters, high_water, scanned_last) if rows else None
                if rows and valid >= limit and scanned_last < high_water:
                    next_cursor = self._encode_cursor(owner_id, task_id, filters, high_water, scanned_last)
                elif rows and scanned_last < high_water:
                    # 没有更多行可扫描时仍给游标无意义；仅在确实还有剩余时给游标
                    remaining = conn.execute(
                        "SELECT 1 FROM personal_task_events WHERE owner_id=? AND task_id=? AND id>? AND id<=? LIMIT 1",
                        (owner_id, task_id, scanned_last, high_water),
                    ).fetchone()
                    next_cursor = self._encode_cursor(owner_id, task_id, filters, high_water, scanned_last) if remaining else None
            if valid > 0 or bad > 0:
                outcome = "FOUND"
            else:
                outcome = "EVENT_NOT_FOUND"
            return PersonalTaskEventPage(
                outcome=outcome, task_exists=True, events=tuple(events), corrupt=tuple(corrupt),
                next_cursor=next_cursor, scanned_count=scanned, valid_count=valid,
                corrupt_count=bad, filtered_out_count=filtered, readonly=True,
            )
        return self._read_tx(op)
"""D3-B 请求身份、内容哈希与严格 schema 校验。"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from cognitive.canonical import (
    CanonicalError, canonical_json_v1, is_sha256, normalize_utc_timestamp, parse_json_strict_v1,
    sha256_prefixed,
)

REQUEST_SCHEMA_VERSION = "turn-request/2"
CONTENT_SCHEMA_VERSION = "turn-content/1"
PROJECTION_VERSION = "history-projection/1"
DECISIONS = ("ANSWERABLE", "CONFLICT", "INSUFFICIENT_EVIDENCE", "NOT_FOUND", "NOT_ADMITTED")
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")


class SessionError(RuntimeError):
    def __init__(self, code: str, message: str = "", reason: str = ""):
        self.code = code
        self.reason = reason
        text = code if not message else f"{code}: {message}"
        if reason:
            text += f" ({reason})"
        super().__init__(text)


def validate_turn_request_key(request_key: str) -> str:
    if not isinstance(request_key, str) or not _KEY_RE.match(request_key):
        raise SessionError("TURN_VALIDATION_ERROR", "invalid request_key", "REQUEST_KEY_INVALID")
    return request_key


def _require_str(value: Any, name: str, *, nonempty: bool = True, code: str = "TURN_VALIDATION_ERROR") -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise SessionError(code, f"invalid {name}", f"INVALID_FIELD:{name}")
    return value


def _require_int(value: Any, name: str, minimum: int | None = None, code: str = "TURN_VALIDATION_ERROR") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SessionError(code, f"invalid {name}", f"INVALID_FIELD:{name}")
    if minimum is not None and value < minimum:
        raise SessionError(code, f"invalid {name}", f"INVALID_FIELD:{name}")
    return value


@dataclass(frozen=True)
class TurnRequestIdentity:
    hash_version: str
    session_id: str
    owner_id: str
    query: str
    readonly: bool
    history_turns: int
    runtime_contract_version: str
    decision_policy_version: str
    model_id: str
    model_revision: str
    adapter_id: str
    generation_config_version: str
    system_prompt_version: str
    retrieval_policy_version: str
    history_projection_hash: str


IDENTITY_FIELDS = (
    "hash_version", "session_id", "owner_id", "query", "readonly", "history_turns",
    "runtime_contract_version", "decision_policy_version", "model_id", "model_revision",
    "adapter_id", "generation_config_version", "system_prompt_version",
    "retrieval_policy_version", "history_projection_hash",
)


def build_turn_request_identity(**kwargs: Any) -> TurnRequestIdentity:
    missing = [f for f in IDENTITY_FIELDS if f not in kwargs]
    extra = [f for f in kwargs if f not in IDENTITY_FIELDS]
    if missing or extra:
        raise SessionError("TURN_VALIDATION_ERROR", "identity fields mismatch",
                           f"MISSING={missing};EXTRA={extra}")
    obj = TurnRequestIdentity(**{f: kwargs[f] for f in IDENTITY_FIELDS})
    validate_turn_request_identity(obj)
    return obj


def validate_turn_request_identity(identity: TurnRequestIdentity | dict) -> dict:
    if isinstance(identity, TurnRequestIdentity):
        data = asdict(identity)
    elif isinstance(identity, dict):
        if set(identity.keys()) != set(IDENTITY_FIELDS):
            raise SessionError("TURN_VALIDATION_ERROR", "identity fields mismatch", "INVALID_FIELD")
        data = dict(identity)
    else:
        raise SessionError("TURN_VALIDATION_ERROR", "invalid identity type", "INVALID_FIELD")
    if data["hash_version"] != REQUEST_SCHEMA_VERSION:
        raise SessionError("TURN_VALIDATION_ERROR", "unsupported hash_version", "INVALID_FIELD")
    for f in ("session_id", "owner_id", "query", "runtime_contract_version",
              "decision_policy_version", "generation_config_version",
              "system_prompt_version", "retrieval_policy_version"):
        _require_str(data[f], f)
    for f in ("model_id", "model_revision", "adapter_id"):
        _require_str(data[f], f, nonempty=False)
    if not isinstance(data["readonly"], bool):
        raise SessionError("TURN_VALIDATION_ERROR", "readonly must be bool", "INVALID_FIELD")
    _require_int(data["history_turns"], "history_turns", 0)
    if not is_sha256(data["history_projection_hash"]):
        raise SessionError("TURN_VALIDATION_ERROR", "invalid history_projection_hash", "INVALID_FIELD")
    return data


def compute_history_projection_hash(turns: Any) -> str:
    """turns 可为 Turn 对象或含 id/turn_id、turn_index、content_hash 的 dict/对象。"""
    items = []
    for t in turns or ():
        if isinstance(t, dict):
            turn_id = t.get("turn_id", t.get("id"))
            idx = t.get("turn_index")
            ch = t.get("content_hash")
        else:
            turn_id = getattr(t, "turn_id", getattr(t, "id", None))
            idx = getattr(t, "turn_index", None)
            ch = getattr(t, "content_hash", None)
        _require_str(turn_id, "turn_id")
        _require_int(idx, "turn_index", 1)
        if not is_sha256(ch):
            raise SessionError("TURN_VALIDATION_ERROR", "invalid content_hash", "INVALID_FIELD")
        items.append({"turn_id": turn_id, "turn_index": idx, "content_hash": ch})
    items.sort(key=lambda x: x["turn_index"])
    if len({x["turn_index"] for x in items}) != len(items):
        raise SessionError("TURN_VALIDATION_ERROR", "duplicate projection turn_index", "INVALID_FIELD")
    payload = {"projection_version": PROJECTION_VERSION, "turns": items}
    return sha256_prefixed(canonical_json_v1(payload))


def request_hash_from_identity(identity: TurnRequestIdentity | dict) -> str:
    return compute_turn_request_hash(identity)


def compute_turn_request_hash(identity: TurnRequestIdentity | dict) -> str:
    data = validate_turn_request_identity(identity)
    try:
        return sha256_prefixed(canonical_json_v1(data))
    except CanonicalError as exc:
        raise SessionError("TURN_VALIDATION_ERROR", str(exc), exc.code) from exc


CONTENT_FIELDS = (
    "hash_version", "session_id", "owner_id", "turn_id", "turn_index", "request_key",
    "request_hash", "user_text", "assistant_text", "decision", "refusal_reason",
    "model_id", "adapter_id", "readonly", "used_node_ids", "evidence_ids", "conflict_ids",
    "version_map", "created_at",
)


def validate_content_payload(payload: Any) -> dict:
    if not isinstance(payload, dict) or set(payload.keys()) != set(CONTENT_FIELDS):
        raise SessionError("TURN_VALIDATION_ERROR", "content payload fields mismatch", "INVALID_FIELD")
    data = dict(payload)
    if data["hash_version"] != CONTENT_SCHEMA_VERSION:
        raise SessionError("TURN_VALIDATION_ERROR", "invalid hash_version", "INVALID_FIELD")
    for f in ("session_id", "owner_id", "turn_id", "request_key", "user_text", "assistant_text"):
        _require_str(data[f], f, nonempty=(f not in ("user_text", "assistant_text")))
    for f in ("refusal_reason", "model_id", "adapter_id"):
        _require_str(data[f], f, nonempty=False)
    if not is_sha256(data["request_hash"]):
        raise SessionError("TURN_VALIDATION_ERROR", "invalid request_hash", "INVALID_FIELD")
    _require_int(data["turn_index"], "turn_index", 1)
    if data["decision"] not in DECISIONS:
        raise SessionError("TURN_VALIDATION_ERROR", "invalid decision", "INVALID_FIELD")
    if not isinstance(data["readonly"], bool):
        raise SessionError("TURN_VALIDATION_ERROR", "readonly must be bool", "INVALID_FIELD")
    for f in ("used_node_ids", "evidence_ids", "conflict_ids"):
        if not isinstance(data[f], list) or any(not isinstance(x, str) for x in data[f]):
            raise SessionError("TURN_VALIDATION_ERROR", f"invalid {f}", "INVALID_FIELD")
    if not isinstance(data["version_map"], dict):
        raise SessionError("TURN_VALIDATION_ERROR", "invalid version_map", "INVALID_FIELD")
    for k, v in data["version_map"].items():
        _require_str(k, "version_map key")
        _require_int(v, "version_map value", 0)
    try:
        data["created_at"] = normalize_utc_timestamp(data["created_at"])
    except CanonicalError as exc:
        raise SessionError("TURN_VALIDATION_ERROR", str(exc), exc.code) from exc
    return data


def compute_turn_content_hash(payload: Any) -> str:
    data = validate_content_payload(payload)
    try:
        return sha256_prefixed(canonical_json_v1(data))
    except CanonicalError as exc:
        raise SessionError("TURN_VALIDATION_ERROR", str(exc), exc.code) from exc


def parse_strict_value(text: str | bytes):
    try:
        return parse_json_strict_v1(text)
    except CanonicalError as exc:
        raise SessionError("TURN_VALIDATION_ERROR", str(exc), exc.code) from exc
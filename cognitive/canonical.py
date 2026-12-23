"""D3-B canonical JSON v1：确定性序列化、严格解析与 UTC 时间规范化。"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone


class CanonicalError(ValueError):
    def __init__(self, code: str, message: str = ""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code


def _escape_str(value: str) -> bytes:
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in value):
        raise CanonicalError("CANONICAL_ENCODING_ERROR", "unpaired surrogate")
    out = ['"']
    for ch in value:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\r":
            out.append("\\r")
        elif o < 0x20:
            out.append(f"\\u{o:04x}")
        else:
            out.append(ch)
    out.append('"')
    try:
        return "".join(out).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalError("CANONICAL_ENCODING_ERROR", str(exc)) from exc


def _encode(value) -> bytes:
    if value is None:
        return b"null"
    if isinstance(value, bool):
        return b"true" if value else b"false"
    if isinstance(value, int):
        return str(value).encode("ascii")
    if isinstance(value, float):
        raise CanonicalError("CANONICAL_UNSUPPORTED_TYPE", "float forbidden")
    if isinstance(value, str):
        return _escape_str(value)
    if isinstance(value, (list, tuple)):
        return b"[" + b",".join(_encode(v) for v in value) + b"]"
    if isinstance(value, dict):
        keys = list(value.keys())
        if any(not isinstance(k, str) for k in keys):
            raise CanonicalError("CANONICAL_UNSUPPORTED_TYPE", "non-string key")
        if len(set(keys)) != len(keys):
            raise CanonicalError("INVALID_JSON", "duplicate key")
        for k in keys:
            _escape_str(k)  # 校验键本身编码合法性
        parts = []
        for k in sorted(keys):
            parts.append(_escape_str(k) + b":" + _encode(value[k]))
        return b"{" + b",".join(parts) + b"}"
    raise CanonicalError("CANONICAL_UNSUPPORTED_TYPE", type(value).__name__)


def canonical_json_v1(value) -> bytes:
    return _encode(value)


def _pairs_hook(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise CanonicalError("INVALID_JSON", "duplicate key")
        obj[k] = v
    return obj


def _reject_float(_text):
    raise CanonicalError("INVALID_JSON", "float forbidden")


def _reject_constant(text):
    raise CanonicalError("INVALID_JSON", f"constant forbidden: {text}")


def parse_json_strict_v1(text: str | bytes):
    if isinstance(text, bytes):
        try:
            raw = text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CanonicalError("INVALID_JSON", "invalid utf-8") from exc
    elif isinstance(text, str):
        raw = text
    else:
        raise CanonicalError("INVALID_JSON", "text must be str or bytes")
    if raw.startswith("\ufeff"):
        raise CanonicalError("INVALID_JSON", "BOM forbidden")
    try:
        value = json.loads(
            raw, object_pairs_hook=_pairs_hook, parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except CanonicalError:
        raise
    except Exception as exc:
        raise CanonicalError("INVALID_JSON", str(exc)) from exc
    # 统一再走一次编码校验，拒绝代理项、非字符串键等
    canonical_json_v1(value)
    return value


_TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(Z|[+-]\d{2}:\d{2})$")


def normalize_utc_timestamp(value: str) -> str:
    if not isinstance(value, str):
        raise CanonicalError("INVALID_FIELD", "timestamp must be str")
    m = _TS_RE.match(value)
    if not m:
        raise CanonicalError("INVALID_FIELD", "timestamp must be RFC3339 with timezone")
    y, mo, d, h, mi, s, frac, tz = m.groups()
    if int(s) == 60:
        raise CanonicalError("INVALID_FIELD", "leap second forbidden")
    if int(y) < 1:
        raise CanonicalError("INVALID_FIELD", "year out of range")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CanonicalError("INVALID_FIELD", str(exc)) from exc
    if dt.tzinfo is None:
        raise CanonicalError("INVALID_FIELD", "naive timestamp")
    dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond:06d}Z"


def sha256_prefixed(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


_SHA_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def is_sha256(value) -> bool:
    return isinstance(value, str) and bool(_SHA_RE.match(value))
"""盲评评分的密码学签名与批次绑定（Ed25519）。

签名覆盖规范化 envelope 的完整 UTF-8 字节（键排序、无多余空白、ensure_ascii=False）：
format/alg/key_id/reviewer_id/review_session_id/rating_schema_version/rubric_version/
pack_sha256/rating_file_sha256/rating_file_size/signed_at_utc/reviewer_registry_controller。
算法固定 Ed25519，拒绝任何算法降级。
"""
from __future__ import annotations
import base64, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

REVIEW_SIG_FORMAT = "ontomesh-review-signature/1"
REVIEW_SESSION_PREFIX = "rs_"
DEFAULT_RUBRIC_VERSION = "M5-C-blind-rubric-v0.2-frozen"
DEFAULT_RATING_SCHEMA_VERSION = "ontomesh-blind-rubric-ratings/1"


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _key_id(pub) -> str:
    raw = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return _sha256_bytes(raw)[:16]


def review_session_id_for_pack(pack_sha256: str) -> str:
    return REVIEW_SESSION_PREFIX + pack_sha256[:16]


def _parse_ts(value: str, field: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception as exc:
        raise ValueError(f"{field} 非 ISO8601") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field} 必须带时区")
    return dt.astimezone(timezone.utc)


def sign_ratings(*, ratings_path: Path | str, private_key_path: Path | str, out_path: Path | str,
                 pack_sha256: str, reviewer_registry_controller: str | None = None,
                 review_session_id: str | None = None, rubric_version: str = DEFAULT_RUBRIC_VERSION,
                 rating_schema_version: str = DEFAULT_RATING_SCHEMA_VERSION,
                 signed_at: str | None = None) -> dict[str, Any]:
    rp = Path(ratings_path); out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"签名文件已存在，拒绝覆盖: {out}")
    doc = json.loads(rp.read_text(encoding="utf-8"))
    reviewer = doc.get("reviewer")
    if not isinstance(reviewer, dict) or not str(reviewer.get("reviewer_id", "")).strip():
        raise ValueError("评分文件必须包含 reviewer.reviewer_id")
    if reviewer.get("pack_sha256") != pack_sha256:
        raise ValueError("评分文件 pack_sha256 与提供的 pack_sha256 不一致")
    data = rp.read_bytes()
    priv = serialization.load_pem_private_key(Path(private_key_path).read_bytes(), password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise ValueError("私钥不是 Ed25519")
    pub = priv.public_key(); key_id = _key_id(pub)
    ts = _parse_ts(signed_at, "signed_at") if signed_at else datetime.now(timezone.utc)
    env = {
        "format": REVIEW_SIG_FORMAT,
        "alg": "Ed25519",
        "key_id": key_id,
        "reviewer_id": str(reviewer["reviewer_id"]).strip(),
        "review_session_id": review_session_id or review_session_id_for_pack(pack_sha256),
        "rating_schema_version": rating_schema_version,
        "rubric_version": rubric_version,
        "pack_sha256": pack_sha256,
        "rating_file_sha256": _sha256_bytes(data),
        "rating_file_size": len(data),
        "signed_at_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reviewer_registry_controller": reviewer_registry_controller,
    }
    sig = priv.sign(_canonical(env))
    out_doc = {"format": REVIEW_SIG_FORMAT, "envelope": env,
               "signature_b64": base64.b64encode(sig).decode("ascii")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_doc


def verify_ratings_signature(*, ratings_path: Path | str, signature_path: Path | str,
                             registry: dict[str, Any], expected_pack_sha256: str,
                             expected_reviewer_id: str | None = None,
                             expected_review_session_id: str | None = None,
                             expected_rubric_version: str = DEFAULT_RUBRIC_VERSION,
                             expected_rating_schema_version: str = DEFAULT_RATING_SCHEMA_VERSION,
                             now_utc: str | None = None) -> dict[str, Any]:
    rp = Path(ratings_path)
    sig_doc = json.loads(Path(signature_path).read_text(encoding="utf-8"))
    if sig_doc.get("format") != REVIEW_SIG_FORMAT:
        raise ValueError("签名格式必须为 ontomesh-review-signature/1（拒绝旧格式或无批次绑定签名）")
    env = sig_doc.get("envelope")
    if not isinstance(env, dict) or env.get("format") != REVIEW_SIG_FORMAT:
        raise ValueError("签名 envelope 缺失或格式不符")
    if env.get("alg") != "Ed25519":
        raise ValueError("拒绝非 Ed25519 签名算法（防算法降级）")
    # envelope 外不得夹带替换字段
    if sig_doc.get("alg") not in (None, "Ed25519"):
        raise ValueError("签名外层算法字段与 Ed25519 不一致")
    entries = registry.get("trusted_reviewers") if isinstance(registry, dict) else None
    if not isinstance(entries, dict):
        raise ValueError("可信评审公钥清单格式错误")
    key_id = env.get("key_id")
    if key_id not in entries:
        raise ValueError("key_id 未登记在可信评审公钥清单中")
    ent = entries[key_id]
    if not isinstance(ent, dict):
        raise ValueError("公钥登记项格式错误")
    status = ent.get("status")
    if status == "REVOKED":
        raise ValueError("评审公钥已 REVOKED，拒绝后续验签")
    if status == "EXPIRED":
        raise ValueError("评审公钥已 EXPIRED，拒绝验签")
    if status != "ACTIVE":
        raise ValueError(f"评审公钥状态 {status!r} 不可用于验签")
    if ent.get("reviewer_id") != env.get("reviewer_id"):
        raise ValueError("reviewer_id 与可信公钥登记不一致")
    if expected_reviewer_id is not None and env.get("reviewer_id") != expected_reviewer_id:
        raise ValueError("签名 envelope reviewer_id 与评分文件不一致")
    # 时间：signed_at 带时区；过期的 expires_at 即使 status=ACTIVE 也拒绝
    signed_at = _parse_ts(env.get("signed_at_utc"), "envelope.signed_at_utc")
    now = _parse_ts(now_utc, "now_utc") if now_utc else datetime.now(timezone.utc)
    if signed_at > now:
        raise ValueError("签名时间晚于当前验证时间，拒绝未来签名")
    exp = ent.get("expires_at")
    if exp:
        if now > _parse_ts(exp, "registry.expires_at"):
            raise ValueError("评审公钥已过期（expires_at），拒绝验签")
    rev = ent.get("revoked_at")
    if rev and status == "ACTIVE":
        # 状态未更新但已有撤销时间，按撤销处理（保守）
        raise ValueError("公钥登记存在 revoked_at，按撤销拒绝")
    if env.get("pack_sha256") != expected_pack_sha256:
        raise ValueError("签名绑定的 pack_sha256 与当前盲评包不一致（重放/跨批次）")
    exp_session = expected_review_session_id or review_session_id_for_pack(expected_pack_sha256)
    if env.get("review_session_id") != exp_session:
        raise ValueError("review_session_id 与当前评审批次不一致（重放拒绝）")
    if env.get("rubric_version") != expected_rubric_version:
        raise ValueError("rubric_version 不匹配（评分规则版本错误）")
    if env.get("rating_schema_version") != expected_rating_schema_version:
        raise ValueError("rating_schema_version 不匹配")
    data = rp.read_bytes()
    if env.get("rating_file_sha256") != _sha256_bytes(data):
        raise ValueError("评分文件哈希与签名载荷不一致（评分文件被替换/篡改）")
    if env.get("rating_file_size") != len(data):
        raise ValueError("评分文件大小与签名载荷不一致")
    # 公钥材料与 key_id 必须一致
    try:
        pub = serialization.load_pem_public_key(str(ent.get("public_key_pem", "")).encode("utf-8"))
    except Exception as exc:
        raise ValueError("可信清单公钥 PEM 无效") from exc
    if _key_id(pub) != key_id:
        raise ValueError("可信清单公钥与 key_id 不一致")
    # 严格重算规范 envelope 并验签
    try:
        pub.verify(base64.b64decode(sig_doc.get("signature_b64", "")), _canonical(env))
    except (InvalidSignature, Exception) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("评分文件 Ed25519 签名无效") from exc
    return {"ok": True, "key_id": key_id, "reviewer_id": env["reviewer_id"],
            "review_session_id": env["review_session_id"], "rubric_version": env["rubric_version"],
            "envelope": env, "reviewer_registry_sha256": registry.get("_registry_sha256"),
            "key_status_at_verification": status}


def load_reviewer_registry(path: Path | str) -> dict[str, Any]:
    p = Path(path); doc = json.loads(p.read_text(encoding="utf-8"))
    entries = doc.get("trusted_reviewers")
    if not isinstance(entries, dict):
        raise ValueError("trusted_reviewers 必须为对象")
    seen_keys: dict[str, str] = {}
    seen_reviewers: dict[str, str] = {}
    for key_id, ent in entries.items():
        if not isinstance(ent, dict):
            raise ValueError(f"公钥登记项 {key_id} 必须为对象")
        pem = ent.get("public_key_pem")
        try:
            pub = serialization.load_pem_public_key(str(pem).encode("utf-8"))
        except Exception as exc:
            raise ValueError(f"公钥 {key_id} PEM 无效") from exc
        derived = _key_id(pub)
        if derived != key_id:
            raise ValueError(f"公钥 {key_id} 与公钥指纹不一致")
        rid = str(ent.get("reviewer_id", "")).strip()
        if not rid:
            raise ValueError(f"公钥 {key_id} 缺 reviewer_id")
        if derived in seen_keys and seen_keys[derived] != rid:
            raise ValueError("同一公钥不得登记给多个 reviewer（公钥唯一性）")
        if rid in seen_reviewers and seen_reviewers[rid] != derived:
            raise ValueError("同一 reviewer 不得登记多个公钥（身份唯一性）")
        seen_keys[derived] = rid; seen_reviewers[rid] = derived
    doc["_registry_sha256"] = _sha256_bytes(p.read_bytes())
    return doc

"""可选 Ed25519 分离签名：为锚点/审批/证据文件提供密码学完整性绑定。

- 只负责签名/验证；私钥由独立控制器在库外保管，本项目不默认生成或保存生产私钥。
- 签名证明“持有对应私钥者签署了该文件哈希”，不等同于自动完成现实身份认证。
"""
from __future__ import annotations
import base64, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def generate_ed25519_keypair(private_path: Path | str, public_path: Path | str) -> dict[str, str]:
    pp, pubp = Path(private_path), Path(public_path)
    if pp.exists() or pubp.exists():
        raise FileExistsError("密钥文件已存在，拒绝覆盖")
    priv = Ed25519PrivateKey.generate()
    pp.parent.mkdir(parents=True, exist_ok=True); pubp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_bytes(priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    pubp.write_bytes(priv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
    try:
        pp.chmod(0o600)
    except OSError:
        pass
    return {"public_key_sha256": _sha256_bytes(pubp.read_bytes())}


def _public_key_id(public_key) -> str:
    raw = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return _sha256_bytes(raw)[:16]


def sign_file(*, payload_path: Path | str, private_key_path: Path | str, out_path: Path | str,
              signer: str | None = None) -> dict[str, Any]:
    pp = Path(payload_path); out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"签名文件已存在，拒绝覆盖: {out}")
    data = pp.read_bytes()
    priv = serialization.load_pem_private_key(Path(private_key_path).read_bytes(), password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise ValueError("私钥不是 Ed25519")
    pub = priv.public_key()
    sig = priv.sign(data)
    doc = {"format": "ontomesh-ed25519-signature/1", "alg": "Ed25519",
           "key_id": _public_key_id(pub), "payload_path": str(pp),
           "payload_sha256": _sha256_bytes(data), "payload_size": len(data),
           "signature_b64": base64.b64encode(sig).decode("ascii"),
           "signed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "signer": signer}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return doc


def verify_file_signature(*, payload_path: Path | str, signature_path: Path | str,
                          public_key_path: Path | str) -> dict[str, Any]:
    data = Path(payload_path).read_bytes()
    doc = json.loads(Path(signature_path).read_text(encoding="utf-8"))
    if doc.get("format") != "ontomesh-ed25519-signature/1" or doc.get("alg") != "Ed25519":
        return {"ok": False, "reason": "BAD_SIGNATURE_FORMAT"}
    if doc.get("payload_sha256") != _sha256_bytes(data):
        return {"ok": False, "reason": "PAYLOAD_HASH_MISMATCH"}
    pub = serialization.load_pem_public_key(Path(public_key_path).read_bytes())
    if _public_key_id(pub) != doc.get("key_id"):
        return {"ok": False, "reason": "KEY_ID_MISMATCH"}
    try:
        pub.verify(base64.b64decode(doc["signature_b64"]), data)
    except InvalidSignature:
        return {"ok": False, "reason": "INVALID_SIGNATURE"}
    return {"ok": True, "key_id": doc["key_id"], "payload_sha256": doc["payload_sha256"]}

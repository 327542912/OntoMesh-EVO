"""Ed25519 分离签名测试：正确校验、篡改载荷/换密钥/覆盖拒绝；不保存生产私钥。"""
from __future__ import annotations
import json
from pathlib import Path
import pytest
from training.trust_signature import generate_ed25519_keypair, sign_file, verify_file_signature

def test_sign_verify_and_tamper_detection(tmp_path):
    priv=tmp_path/'k.pem'; pub=tmp_path/'k.pub'; generate_ed25519_keypair(priv,pub)
    payload=tmp_path/'anchor.json'; payload.write_text('{"n":0}')
    sig=tmp_path/'anchor.sig.json'
    doc=sign_file(payload_path=payload,private_key_path=priv,out_path=sig,signer='controller:external')
    assert doc['alg']=='Ed25519' and len(doc['key_id'])==16
    assert verify_file_signature(payload_path=payload,signature_path=sig,public_key_path=pub)['ok'] is True
    payload.write_text('{"n":1}')
    r=verify_file_signature(payload_path=payload,signature_path=sig,public_key_path=pub)
    assert r['ok'] is False and r['reason']=='PAYLOAD_HASH_MISMATCH'
    with pytest.raises(FileExistsError):
        sign_file(payload_path=payload,private_key_path=priv,out_path=sig)

def test_wrong_public_key_rejected(tmp_path):
    priv=tmp_path/'k.pem'; pub=tmp_path/'k.pub'; generate_ed25519_keypair(priv,pub)
    priv2=tmp_path/'k2.pem'; pub2=tmp_path/'k2.pub'; generate_ed25519_keypair(priv2,pub2)
    payload=tmp_path/'p.json'; payload.write_text('x'); sig=tmp_path/'p.sig'
    sign_file(payload_path=payload,private_key_path=priv,out_path=sig)
    r=verify_file_signature(payload_path=payload,signature_path=sig,public_key_path=pub2)
    assert r['ok'] is False and r['reason']=='KEY_ID_MISMATCH'

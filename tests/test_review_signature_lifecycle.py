"""评审签名密码学边界与密钥生命周期测试（临时密钥，不写生产清单）。"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization
from training.trust_signature import generate_ed25519_keypair
from training.review_signature import sign_ratings, verify_ratings_signature, load_reviewer_registry, review_session_id_for_pack
from training.blind_rubric import score_blind_ratings, compare_blind_ratings, _validate_reviewer_identity

ROOT=Path(__file__).resolve().parent.parent
D=ROOT/'data/student_eval/m5c_blind_rubric_v0.1/step32_vs_base_v0.2'
PACK=D/'blind_pack.json'; KEY=D/'blind_key.json'; HM=D/'handoff_manifest_v1.1.json'
PACK_SHA=hashlib.sha256(PACK.read_bytes()).hexdigest()

def _ratings(rid='reviewer:r1'):
    pack=json.loads(PACK.read_text())
    return {"format":"ontomesh-blind-rubric-ratings/1","reviewer":{"reviewer_id":rid,"reviewed_at":"2026-12-23T07:25:00Z","pack_sha256":PACK_SHA},"ratings":[{"probe_id":it['probe_id'],"dimension":it['dimension'],"A":0,"B":0,"notes":""} for it in pack['items']]}

def _mk(tmp_path, rid='reviewer:r1', status='ACTIVE', **extra):
    priv=tmp_path/f'{rid.replace(":","_")}.pem'; pub=tmp_path/f'{rid.replace(":","_")}.pub'; generate_ed25519_keypair(priv,pub)
    rp=tmp_path/f'{rid.replace(":","_")}_ratings.json'; rp.write_text(json.dumps(_ratings(rid)))
    sig=tmp_path/f'{rid.replace(":","_")}_sig.json'
    sdoc=sign_ratings(ratings_path=rp,private_key_path=priv,out_path=sig,pack_sha256=PACK_SHA,signed_at='2026-12-23T07:30:00Z')
    kid=sdoc['envelope']['key_id']
    reg={'trusted_reviewers':{kid:{'reviewer_id':rid,'status':status,'public_key_pem':pub.read_text(),**extra}}}
    return rp,sig,kid,reg,priv,pub

def test_active_signature_passes_and_binds_batch(tmp_path):
    rp,sig,kid,reg,_,_=_mk(tmp_path)
    r=verify_ratings_signature(ratings_path=rp,signature_path=sig,registry=reg,expected_pack_sha256=PACK_SHA,now_utc='2026-12-23T10:00:00Z')
    assert r['ok'] and r['key_id']==kid and r['review_session_id']==review_session_id_for_pack(PACK_SHA)
    res=score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=rp,signature_path=sig,
                            reviewer_registry_path=(lambda p: (p.write_text(json.dumps(reg)),p)[1])(tmp_path/'reg.json'),
                            handoff_manifest_path=HM)
    assert res['cryptographic_signature_verified'] is True

def test_unknown_revoked_expired_reviewer_mismatch_rejected(tmp_path):
    rp,sig,kid,reg,_,_=_mk(tmp_path)
    with pytest.raises(ValueError, match='未登记'):
        verify_ratings_signature(ratings_path=rp,signature_path=sig,registry={'trusted_reviewers':{}},expected_pack_sha256=PACK_SHA,now_utc='2026-12-23T10:00:00Z')
    for st in ('REVOKED','EXPIRED','PENDING'):
        r2=json.loads(json.dumps(reg)); r2['trusted_reviewers'][kid]['status']=st
        with pytest.raises(ValueError): verify_ratings_signature(ratings_path=rp,signature_path=sig,registry=r2,expected_pack_sha256=PACK_SHA,now_utc='2026-12-23T10:00:00Z')
    r3=json.loads(json.dumps(reg)); r3['trusted_reviewers'][kid]['reviewer_id']='reviewer:other'
    with pytest.raises(ValueError, match='reviewer_id'): verify_ratings_signature(ratings_path=rp,signature_path=sig,registry=r3,expected_pack_sha256=PACK_SHA,now_utc='2026-12-23T10:00:00Z')
    r4=json.loads(json.dumps(reg)); r4['trusted_reviewers'][kid]['expires_at']='2026-12-23T09:30:00Z'
    with pytest.raises(ValueError, match='过期'): verify_ratings_signature(ratings_path=rp,signature_path=sig,registry=r4,expected_pack_sha256=PACK_SHA,now_utc='2026-12-23T10:00:00Z')

def test_duplicate_key_for_two_reviewers_and_same_key_dual_rating_rejected(tmp_path):
    priv=tmp_path/'k.pem'; pub=tmp_path/'k.pub'; generate_ed25519_keypair(priv,pub); pem=pub.read_text()
    from training.review_signature import _key_id
    kid=_key_id(serialization.load_pem_public_key(pem.encode()))
    regp=tmp_path/'reg_dup.json'; regp.write_text(json.dumps({'trusted_reviewers':{kid:{'reviewer_id':'reviewer:r1','status':'ACTIVE','public_key_pem':pem},'x':{'reviewer_id':'reviewer:r2','status':'ACTIVE','public_key_pem':pem}}}))
    with pytest.raises(ValueError, match='同一公钥|指纹'):
        load_reviewer_registry(regp)
    # same key signs two ratings with different reviewer_id doc; compare detects same key_id via signatures
    rp1=tmp_path/'r1.json'; rp2=tmp_path/'r2.json'
    rp1.write_text(json.dumps(_ratings('reviewer:r1'))); rp2.write_text(json.dumps(_ratings('reviewer:r2')))
    s1=tmp_path/'s1.json'; s2=tmp_path/'s2.json'
    sign_ratings(ratings_path=rp1,private_key_path=priv,out_path=s1,pack_sha256=PACK_SHA,signed_at='2026-12-23T07:30:00Z')
    sign_ratings(ratings_path=rp2,private_key_path=priv,out_path=s2,pack_sha256=PACK_SHA,signed_at='2026-12-23T07:31:00Z')
    with pytest.raises(ValueError, match='同一|公钥'):
        compare_blind_ratings(pack_path=PACK,ratings_a_path=rp1,ratings_b_path=rp2,signature_a_path=s1,signature_b_path=s2)

def test_replay_wrong_session_rubric_pack_tamper_alg_downgrade(tmp_path):
    rp,sig,kid,reg,_,_=_mk(tmp_path)
    # wrong session
    with pytest.raises(ValueError, match='review_session_id'):
        verify_ratings_signature(ratings_path=rp,signature_path=sig,registry=reg,expected_pack_sha256=PACK_SHA,expected_review_session_id='rs_other',now_utc='2026-12-23T10:00:00Z')
    # wrong rubric version
    with pytest.raises(ValueError, match='rubric_version'):
        verify_ratings_signature(ratings_path=rp,signature_path=sig,registry=reg,expected_pack_sha256=PACK_SHA,expected_rubric_version='v9',now_utc='2026-12-23T10:00:00Z')
    # wrong pack (cross batch replay)
    with pytest.raises(ValueError, match='pack_sha256'):
        verify_ratings_signature(ratings_path=rp,signature_path=sig,registry=reg,expected_pack_sha256='0'*64,now_utc='2026-12-23T10:00:00Z')
    # tamper envelope field -> signature invalid
    sd=json.loads(sig.read_text()); sd['envelope']['reviewer_id']='reviewer:other'; sig.write_text(json.dumps(sd))
    with pytest.raises(ValueError): verify_ratings_signature(ratings_path=rp,signature_path=sig,registry=reg,expected_pack_sha256=PACK_SHA,now_utc='2026-12-23T10:00:00Z')
    # alg downgrade
    rp2,sig2,kid2,reg2,_,_=_mk(tmp_path,'reviewer:r9')
    sd=json.loads(sig2.read_text()); sd['envelope']['alg']='RSA'; sig2.write_text(json.dumps(sd))
    with pytest.raises(ValueError, match='Ed25519'):
        verify_ratings_signature(ratings_path=rp2,signature_path=sig2,registry=reg2,expected_pack_sha256=PACK_SHA,now_utc='2026-12-23T10:00:00Z')

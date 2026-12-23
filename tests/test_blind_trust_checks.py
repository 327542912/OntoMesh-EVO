"""盲评可信度专项检查：时区、pack 哈希、同一人多身份、冻结时间前后。"""
from __future__ import annotations
import json
from pathlib import Path
import pytest
from training.blind_rubric import score_blind_ratings, compare_blind_ratings

ROOT=Path(__file__).resolve().parent.parent
D=ROOT/'data/student_eval/m5c_blind_rubric_v0.1/step32_vs_base_v0.2'
PACK=D/'blind_pack.json'; KEY=D/'blind_key.json'; HM=D/'handoff_manifest_v1.1.json'

def _ratings(reviewer_id='r1', ts='2026-12-23T09:00:00+08:00', pack_sha=None):
    pack=json.loads(PACK.read_text())
    return {"format":"ontomesh-blind-rubric-ratings/1","reviewer":{"reviewer_id":reviewer_id,"reviewed_at":ts,"pack_sha256":pack_sha or __import__('hashlib').sha256(PACK.read_bytes()).hexdigest()},"ratings":[{"probe_id":it['probe_id'],"dimension":it['dimension'],"A":0,"B":0,"notes":""} for it in pack['items']]}

def test_wrong_pack_hash_naive_time_and_model_reviewer_rejected(tmp_path):
    p=tmp_path/'r.json'
    p.write_text(json.dumps(_ratings(pack_sha='0'*64)))
    with pytest.raises(ValueError, match='pack_sha256'):
        score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=p)
    p.write_text(json.dumps(_ratings(ts='2026-12-23T09:00:00')))
    with pytest.raises(ValueError, match='时区'):
        score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=p)
    p.write_text(json.dumps(_ratings(reviewer_id='model:qwen')))
    with pytest.raises(ValueError, match='reviewer'):
        score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=p)

def test_frozen_at_and_same_reviewer_double_rating_rejected(tmp_path):
    p=tmp_path/'r.json'; p.write_text(json.dumps(_ratings(ts='2020-01-01T00:00:00Z')))
    with pytest.raises(ValueError, match='早于盲评材料冻结时间'):
        score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=p,handoff_manifest_path=HM)
    a=tmp_path/'a.json'; b=tmp_path/'b.json'
    a.write_text(json.dumps(_ratings('same','2026-12-23T09:00:00Z'))); b.write_text(json.dumps(_ratings('same','2026-12-23T09:05:00Z')))
    with pytest.raises(ValueError, match='同一人多身份'):
        compare_blind_ratings(pack_path=PACK,ratings_a_path=a,ratings_b_path=b)

def test_signed_rating_verifies_and_tamper_or_unregistered_key_rejected(tmp_path):
    import hashlib
    from training.trust_signature import generate_ed25519_keypair
    from training.review_signature import sign_ratings
    from training.blind_rubric import score_blind_ratings
    priv=tmp_path/'r.pem'; pub=tmp_path/'r.pub'; info=generate_ed25519_keypair(priv,pub)
    pack_sha=hashlib.sha256(PACK.read_bytes()).hexdigest()
    doc=_ratings('reviewer:external_1','2026-12-23T07:25:00Z',pack_sha)
    rp=tmp_path/'ratings_signed.json'; rp.write_text(json.dumps(doc))
    sig=tmp_path/'ratings_sig.json'; sdoc=sign_ratings(ratings_path=rp,private_key_path=priv,out_path=sig,pack_sha256=pack_sha,signed_at='2026-12-23T07:30:00Z')
    pub_pem=pub.read_text(); kid=sdoc['envelope']['key_id']
    regp=tmp_path/'registry.json'; regp.write_text(json.dumps({'trusted_reviewers':{kid:{'reviewer_id':'reviewer:external_1','status':'ACTIVE','public_key_pem':pub_pem}}}))
    out=tmp_path/'score.json'
    res=score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=rp,out_path=out,handoff_manifest_path=HM,signature_path=sig,reviewer_registry_path=regp)
    assert res['cryptographic_signature_verified'] is True
    # tamper ratings after signing
    doc['ratings'][0]['A']=1; rp.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='评分文件哈希|签名载荷|签名无效|Ed25519'):
        score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=rp,signature_path=sig,reviewer_registry_path=regp,handoff_manifest_path=HM)
    # unregistered key
    reg2=tmp_path/'registry2.json'; reg2.write_text(json.dumps({'trusted_reviewers':{}}))
    with pytest.raises(ValueError, match='未登记|哈希'):
        score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=rp,signature_path=sig,reviewer_registry_path=reg2)

def test_rule2_retention_exact_one_sixth_drop_passes_without_rounding_bias(tmp_path):
    # 旧知识保留：base 4/6，lora 3/6，恰好下降 1/6，应允许（不能用 0.6667-0.5 误判）
    pack=json.loads(PACK.read_text()); key=json.loads(KEY.read_text())['mapping']
    rows=[{"probe_id":it['probe_id'],"dimension":it['dimension'],"A":0,"B":0,"notes":""} for it in pack['items']]
    rmap={r['probe_id']:r for r in rows}
    base_pass={'zhp_020','zhp_021','zhp_023','zhp_024'}
    lora_pass={'zhp_019','zhp_022','zhp_023'}
    for pid in base_pass|lora_pass:
        r=rmap[pid]; m=key[pid]
        for slot,src in m.items():
            if (src=='base' and pid in base_pass) or (src=='lora' and pid in lora_pass): r[slot]=1
    doc={"format":"ontomesh-blind-rubric-ratings/1","ratings":rows}
    p=tmp_path/'boundary.json'; p.write_text(json.dumps(doc))
    res=score_blind_ratings(pack_path=PACK,key_path=KEY,ratings_path=p)
    g=res['gate_rule_2']
    assert g['old_knowledge_retention']['passed'] is True
    assert g['hallucination_control']['passed'] is True
    assert g['overall_passed'] is True

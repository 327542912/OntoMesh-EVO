"""门禁不可逆审计测试：状态流、分歧裁决门控、授权审批人、终态不可覆盖、哈希链篡改。"""
from __future__ import annotations
import json
from pathlib import Path
import pytest
from training.gate_audit import append_gate_event, derive_gate_state, verify_gate_ledger, _read_events

def _submit(p):
    return append_gate_event(ledger_path=p, event_type="BLIND_RATING_SUBMITTED", actor="reviewer:independent_1",
        payload={"reviewer_id":"r1","ratings_sha256":"a"*64,"pack_sha256":"b"*64,"reviewer_key_id":"key123","reviewer_registry_sha256":"reg"*20,"reviewed_at_utc":"2026-12-23T08:00:00Z"})

def test_state_flow_disagreement_gate_and_terminal_immutable(tmp_path):
    p=tmp_path/'ledger.jsonl'
    r=_submit(p); assert r['state']=='BLIND_RATING_COMPLETE'
    append_gate_event(ledger_path=p,event_type='BLIND_RATINGS_COMPARED',actor='controller:external',payload={'requires_adjudication':True,'disagreement_count':2})
    with pytest.raises(ValueError, match='尚未裁决'):
        append_gate_event(ledger_path=p,event_type='GATE_RULE_2_EVALUATED',actor='controller:external',payload={'gate_rule_2_overall_passed':True,'score_sha256':'c'*64})
    append_gate_event(ledger_path=p,event_type='DISAGREEMENT_ADJUDICATED',actor='adjudicator:senior',payload={'resolved':2})
    append_gate_event(ledger_path=p,event_type='GATE_RULE_2_EVALUATED',actor='controller:external',payload={'gate_rule_2_overall_passed':True,'score_sha256':'c'*64,'ratings_sha256':'a'*64,'reviewer_key_id':'key123','reviewer_registry_sha256':'reg'*20})
    with pytest.raises(ValueError, match='不在授权'):
        append_gate_event(ledger_path=p,event_type='HUMAN_DECISION_RECORDED',actor='user:other',payload={'decision':'RETAIN','cycle_id':'cyc_x','adapter_model_id':'lora_x','decision_sha256':'d'*64},authorized_approvers=['user:qiu'])
    r=append_gate_event(ledger_path=p,event_type='HUMAN_DECISION_RECORDED',actor='user:qiu',payload={'decision':'RETAIN','cycle_id':'cyc_x','adapter_model_id':'lora_x','decision_sha256':'d'*64},authorized_approvers=['user:qiu'])
    assert r['state']=='RETAIN' and verify_gate_ledger(p)['ok'] is True
    with pytest.raises(ValueError, match='终态'):
        append_gate_event(ledger_path=p,event_type='DISAGREEMENT_ADJUDICATED',actor='user:qiu',payload={})
    # tamper detection
    lines=p.read_text().splitlines(); ev=json.loads(lines[2]); ev['payload']['resolved']=99; lines[2]=json.dumps(ev,ensure_ascii=False,separators=(',',':')); p.write_text('\n'.join(lines)+'\n')
    assert verify_gate_ledger(p)['ok'] is False

def test_retain_blocked_when_rule2_failed_and_reject_allowed_without_rating(tmp_path):
    p=tmp_path/'l2.jsonl'; _submit(p)
    append_gate_event(ledger_path=p,event_type='GATE_RULE_2_EVALUATED',actor='controller:external',payload={'gate_rule_2_overall_passed':False,'score_sha256':'c'*64,'ratings_sha256':'a'*64,'reviewer_key_id':'key123','reviewer_registry_sha256':'reg'*20})
    with pytest.raises(ValueError, match='规则2未通过'):
        append_gate_event(ledger_path=p,event_type='HUMAN_DECISION_RECORDED',actor='user:qiu',payload={'decision':'RETAIN','cycle_id':'cyc_x','adapter_model_id':'lora_x','decision_sha256':'d'*64},authorized_approvers=['user:qiu'])
    r=append_gate_event(ledger_path=p,event_type='HUMAN_DECISION_RECORDED',actor='user:qiu',payload={'decision':'REJECT','cycle_id':'cyc_x','adapter_model_id':'lora_x','decision_sha256':'d'*64},authorized_approvers=['user:qiu'])
    assert r['state']=='REJECT'
    p2=tmp_path/'l3.jsonl'
    r2=append_gate_event(ledger_path=p2,event_type='HUMAN_DECISION_RECORDED',actor='user:qiu',payload={'decision':'REJECT','cycle_id':'cyc_y','adapter_model_id':'lora_y','decision_sha256':'e'*64},authorized_approvers=['user:qiu'])
    assert r2['state']=='REJECT'

"""M5-C/M6 门禁对抗测试：哈希链篡改/截断/并发追加、状态机越权、证据包路径与快照边界。"""
from __future__ import annotations
import json, multiprocessing as mp, os
from pathlib import Path
import pytest
from training.gate_audit import (append_gate_event, verify_gate_ledger, verify_against_anchor,
                                 write_ledger_anchor, _read_events, _head_path)
from training.cycle_evidence import build_cycle_evidence_package, verify_cycle_evidence_package

def _submit(p):
    return append_gate_event(ledger_path=p, event_type="BLIND_RATING_SUBMITTED", actor="reviewer:r1",
        payload={"reviewer_id":"r1","ratings_sha256":"a"*64,"pack_sha256":"b"*64,"reviewer_key_id":"key123","reviewer_registry_sha256":"reg"*20,"reviewed_at_utc":"2026-12-23T08:00:00Z"})

def _valid_ledger(tmp_path, name='ledger.jsonl'):
    p=tmp_path/name; _submit(p)
    append_gate_event(ledger_path=p,event_type='BLIND_RATINGS_COMPARED',actor='controller:external',payload={'requires_adjudication':True,'disagreement_count':1})
    append_gate_event(ledger_path=p,event_type='DISAGREEMENT_ADJUDICATED',actor='adjudicator:senior',payload={'resolved':1})
    return p

def _copy_without_head(p, name):
    q=p.with_name(name); q.write_text(p.read_text())
    if _head_path(q).exists(): _head_path(q).unlink()
    return q

def test_hash_chain_tamper_variants_detected(tmp_path):
    p=_valid_ledger(tmp_path); lines=p.read_text().splitlines()
    assert verify_gate_ledger(p)['ok'] is True
    # modify middle
    q=_copy_without_head(p,'mod.jsonl'); ev=json.loads(lines[1]); ev['payload']['disagreement_count']=9; q.write_text('\n'.join([lines[0],json.dumps(ev,separators=(',',':')),lines[2]])+'\n'); assert verify_gate_ledger(q)['ok'] is False
    # delete middle
    q.write_text('\n'.join([lines[0],lines[2]])+'\n'); assert verify_gate_ledger(q)['ok'] is False
    # reorder
    q.write_text('\n'.join([lines[1],lines[0],lines[2]])+'\n'); assert verify_gate_ledger(q)['ok'] is False
    # duplicate insert
    q.write_text('\n'.join(lines+[lines[0]])+'\n'); assert verify_gate_ledger(q)['ok'] is False
    # modify prev_hash
    ev=json.loads(lines[1]); ev['prev_hash']='f'*64; q.write_text('\n'.join([lines[0],json.dumps(ev,separators=(',',':')),lines[2]])+'\n'); assert verify_gate_ledger(q)['ok'] is False
    # old segment append
    q.write_text('\n'.join(lines+[lines[1]])+'\n'); assert verify_gate_ledger(q)['ok'] is False
    # truncate last: head anchor catches
    q=p.with_name('trunc.jsonl'); q.write_text('\n'.join(lines[:-1])+'\n'); _head_path(p).write_text(_head_path(p).read_text()) if False else None
    # simulate same head (n=3) on truncated ledger
    _head_path(q).write_text(json.dumps({"format":"ontomesh-gate-audit-head/1","n_events":3,"last_hash":json.loads(lines[-1])['event_hash']}))
    assert verify_gate_ledger(q)['ok'] is False and verify_gate_ledger(q)['anchor_reason']=='LEDGER_TRUNCATED_VS_HEAD'

def test_external_anchor_detects_rewrite_and_truncation(tmp_path):
    p=_valid_ledger(tmp_path); a=tmp_path/'anchor.json'; write_ledger_anchor(p,a)
    assert verify_against_anchor(p,a)['ok'] is True
    lines=p.read_text().splitlines(); p.write_text('\n'.join(lines[:-1])+'\n')
    v=verify_against_anchor(p,a); assert v['ok'] is False and v['reason']=='TRUNCATED_VS_EXTERNAL_ANCHOR'

def _worker_append(p, q):
    try:
        r=append_gate_event(ledger_path=p,event_type='BLIND_RATINGS_COMPARED',actor='controller:worker',payload={'requires_adjudication':False,'disagreement_count':0})
        q.put(('ok',r['event']['seq'],r['event']['event_id']))
    except Exception as exc:
        q.put(('err',type(exc).__name__,str(exc)))

def test_two_processes_concurrent_append_no_lost_or_fork(tmp_path):
    p=tmp_path/'ledger.jsonl'; _submit(p)
    ctx=mp.get_context('fork'); q=ctx.Queue(); procs=[ctx.Process(target=_worker_append,args=(str(p),q)) for _ in range(2)]
    for x in procs: x.start()
    for x in procs: x.join(20); assert x.exitcode==0
    results=[q.get(timeout=2) for _ in range(2)]
    assert all(r[0]=='ok' for r in results), results
    assert sorted(r[1] for r in results)==[2,3]
    events=_read_events(p); assert len(events)==3 and [e['seq'] for e in events]==[1,2,3]
    assert len({e['event_id'] for e in events})==3 and verify_gate_ledger(p)['ok'] is True

def test_state_machine_privilege_escalation_rejected(tmp_path):
    # no rating -> gate eval
    p=tmp_path/'a.jsonl'
    with pytest.raises(ValueError, match='需盲评完成'):
        append_gate_event(ledger_path=p,event_type='GATE_RULE_2_EVALUATED',actor='controller:x',payload={'gate_rule_2_overall_passed':True,'score_sha256':'c'*64,'ratings_sha256':'a'*64,'reviewer_key_id':'key123','reviewer_registry_sha256':'reg'*20})
    _submit(p)
    # replaced rating hash mismatch
    with pytest.raises(ValueError, match='评分文件哈希'):
        append_gate_event(ledger_path=p,event_type='GATE_RULE_2_EVALUATED',actor='controller:x',payload={'gate_rule_2_overall_passed':True,'score_sha256':'c'*64,'ratings_sha256':'f'*64})
    # rule2 failed -> RETAIN rejected
    append_gate_event(ledger_path=p,event_type='GATE_RULE_2_EVALUATED',actor='controller:x',payload={'gate_rule_2_overall_passed':False,'score_sha256':'c'*64,'ratings_sha256':'a'*64,'reviewer_key_id':'key123','reviewer_registry_sha256':'reg'*20})
    for bad in ('model:qwen','auto','teacher:x'):
        with pytest.raises(ValueError): append_gate_event(ledger_path=p,event_type='HUMAN_DECISION_RECORDED',actor=bad,payload={'decision':'RETAIN','cycle_id':'cyc','adapter_model_id':'a','decision_sha256':'d'*64},authorized_approvers=['user:qiu'])
    with pytest.raises(ValueError, match='规则2未通过'):
        append_gate_event(ledger_path=p,event_type='HUMAN_DECISION_RECORDED',actor='user:qiu',payload={'decision':'RETAIN','cycle_id':'cyc','adapter_model_id':'a','decision_sha256':'d'*64},authorized_approvers=['user:qiu'])
    # unauthorized REJECT rejected
    with pytest.raises(ValueError, match='不在授权'):
        append_gate_event(ledger_path=p,event_type='HUMAN_DECISION_RECORDED',actor='user:other',payload={'decision':'REJECT','cycle_id':'cyc','adapter_model_id':'a','decision_sha256':'d'*64},authorized_approvers=['user:qiu'])
    append_gate_event(ledger_path=p,event_type='HUMAN_DECISION_RECORDED',actor='user:qiu',payload={'decision':'REJECT','cycle_id':'cyc','adapter_model_id':'a','decision_sha256':'d'*64},authorized_approvers=['user:qiu'])
    with pytest.raises(ValueError, match='终态'):
        append_gate_event(ledger_path=p,event_type='BLIND_RATINGS_COMPARED',actor='user:qiu',payload={})

def test_evidence_package_path_symlink_status_and_size_boundary(tmp_path):
    cr=tmp_path/'rec.json'; cr.write_text(json.dumps({'cycle_id':'cyc'})); gr=tmp_path/'gate.json'; gr.write_text(json.dumps({'status':'EVAL_PENDING'}))
    missing=tmp_path/'missing.txt'  # parent exists -> MISSING
    never=tmp_path/'no_dir'/'never.txt'  # parent missing -> NOT_YET_CREATED
    outside=tmp_path.parent/f'outside_{tmp_path.name}.txt'; outside.write_text('secret')
    link=tmp_path/'link.txt'; link.symlink_to(outside)
    out=tmp_path/'evd.json'
    rep=build_cycle_evidence_package(cycle_record=cr,gate_report=gr,out_path=out,allowed_roots=[str(tmp_path)],evidence_paths={'training':[str(missing),str(never),str(link)],'evaluation':[str(link)]})
    entries=rep['sections']['training']['entries']; st={Path(e['path']).name:e.get('status') for e in entries}
    assert st['missing.txt']=='MISSING' and st['never.txt']=='NOT_YET_CREATED' and st['link.txt']=='INVALID'
    assert rep['status']=='INCOMPLETE_EVIDENCE'
    # path traversal outside allowed root -> INVALID, never registered as PRESENT
    outside2=tmp_path.parent/f'outside2_{tmp_path.name}.txt'; outside2.write_text('x')
    out2=tmp_path/'evd2.json'
    rep2=build_cycle_evidence_package(cycle_record=cr,gate_report=gr,out_path=out2,allowed_roots=[str(tmp_path)],evidence_paths={'training':[str(outside2)]})
    assert rep2['sections']['training']['entries'][0]['status']=='INVALID'
    # tamper size/content detected
    good=tmp_path/'good.txt'; good.write_text('abc')
    out3=tmp_path/'evd3.json'; rep3=build_cycle_evidence_package(cycle_record=cr,gate_report=gr,out_path=out3,allowed_roots=[str(tmp_path)],evidence_paths={'training':[str(good)],'evaluation':[str(good)],'decision':[str(good)],'next_state':[str(good)]})
    assert verify_cycle_evidence_package(out3)['ok'] is True
    good.write_text('abcd'); v=verify_cycle_evidence_package(out3); assert v['ok'] is False

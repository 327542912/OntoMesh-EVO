"""M6 周期证据包测试：六段清单、缺失不补造、不可覆盖、篡改可检。"""
from __future__ import annotations
import json
from pathlib import Path
import pytest
from training.cycle_evidence import build_cycle_evidence_package, verify_cycle_evidence_package

def _mk(tmp_path):
    a=tmp_path/'a.txt'; a.write_text('input')
    cr=tmp_path/'rec.json'; cr.write_text(json.dumps({"cycle_id":"cyc_x","base_model_id":"b","adapter_model_id":"a"}))
    gr=tmp_path/'gate.json'; gr.write_text(json.dumps({"status":"EVAL_PENDING"}))
    return a,cr,gr

def test_incomplete_evidence_marks_missing_and_no_overwrite(tmp_path):
    a,cr,gr=_mk(tmp_path); out=tmp_path/'evd.json'
    rep=build_cycle_evidence_package(cycle_record=cr,gate_report=gr,out_path=out,evidence_paths={"input":[str(a)]})
    assert rep['status']=='INCOMPLETE_EVIDENCE'
    assert set(rep['missing_sections'])=={'training','evaluation','decision','next_state'}
    assert rep['human_decision_present'] is False and rep['auto_promotion'] is False
    assert rep['sections']['input']['status']=='PRESENT' and rep['sections']['safety']['status']=='PRESENT'
    assert verify_cycle_evidence_package(out)['ok'] is True
    with pytest.raises(FileExistsError):
        build_cycle_evidence_package(cycle_record=cr,gate_report=gr,out_path=out)

def test_complete_package_and_tamper_detection(tmp_path):
    a,cr,gr=_mk(tmp_path)
    files={}
    for sec in ('training','evaluation','decision','next_state'):
        p=tmp_path/f'{sec}.txt'; p.write_text(sec); files[sec]=[str(p)]
    files['input']=[str(a)]
    out=tmp_path/'evd.json'
    rep=build_cycle_evidence_package(cycle_record=cr,gate_report=gr,out_path=out,evidence_paths=files)
    assert rep['status']=='COMPLETE_EVIDENCE_PACK' and rep['missing_sections']==[]
    assert rep['human_decision_present'] is True and rep['evidence_id'].startswith('evd_')
    (tmp_path/'decision.txt').write_text('tampered')
    v=verify_cycle_evidence_package(out)
    assert v['ok'] is False and any(x['section']=='decision' for x in v['bad_entries'])

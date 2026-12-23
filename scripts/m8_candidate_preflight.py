#!/usr/bin/env python3
"""M8.7 候选基线预检：只核验文件/哈希与可选推理冒烟；不登记生产模型、不修改登记表。"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

def sha256(p: Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidates', default=str(ROOT/'data/product/candidate_baselines_v0.1.json'))
    ap.add_argument('--name', default='qwen3_0.6b_base')
    ap.add_argument('--inference-smoke', action='store_true')
    ap.add_argument('--max-new-tokens', type=int, default=16)
    ap.add_argument('--out', default=None)
    a=ap.parse_args()
    doc=json.loads(Path(a.candidates).read_text(encoding='utf-8'))
    if doc.get('format')!='ontomesh-candidate-baselines/1': raise SystemExit('candidate format mismatch')
    c=doc['candidates'].get(a.name)
    if not c: raise SystemExit('candidate not found')
    mp=(ROOT/c['model_path']).resolve(); wp=(ROOT/c['weights_path']).resolve()
    adapter_kind = c.get('adapter_kind') or ('llamacpp' if wp.suffix.lower()=='.gguf' else 'hf')
    ok_hash = wp.is_file() and sha256(wp)==c['weights_sha256']
    if adapter_kind == 'llamacpp':
        ok_files = wp.is_file() and wp.suffix.lower()=='.gguf' and mp.is_dir()
    else:
        ok_files = mp.is_dir() and (mp/'config.json').is_file() and (mp/'tokenizer_config.json').is_file()
    res={'format':'ontomesh-candidate-preflight/1','candidate':a.name,'adapter_kind':adapter_kind,
         'model_path':str(mp),'weights_path':str(wp),
         'weights_sha256':c['weights_sha256'],'weights_hash_ok':bool(ok_hash),'files_ok':bool(ok_files),
         'production_approved':bool(c.get('production_approved')),
         'admission':'CANDIDATE_ONLY_NOT_APPROVED','eligible_for_production_registry':False,
         'note':'候选预检不等于生产准入；必须由 user:qiu 完成独立部署验收并显式登记。'}
    if a.inference_smoke and ok_hash and ok_files:
        t0=time.time()
        if adapter_kind == 'llamacpp':
            from model.adapter import LlamaCppAdapter
            inference = c.get('inference') or {}
            allowed = {k: inference[k] for k in ('n_ctx','n_threads','n_batch','verbose','disable_thinking','warmup') if k in inference}
            ad=LlamaCppAdapter(str(wp), role='BASE', **allowed)
        else:
            from model.adapter import HuggingFaceAdapter
            ad=HuggingFaceAdapter(str(mp), role='BASE', torch_dtype='bfloat16')
        load_t0=time.time(); ad.load(); load_s=round(time.time()-load_t0,2)
        r=ad.generate([{'role':'user','content':'用一句话说明你是什么模型。'}], max_new_tokens=a.max_new_tokens, temperature=0.0)
        res['inference_smoke']={'ok':True,'text':r.text,'latency_ms':round(r.latency_ms,1),
                                'load_s':load_s,'total_s':round(time.time()-t0,2),'max_new_tokens':a.max_new_tokens}
        ad.unload()
    elif a.inference_smoke:
        res['inference_smoke']={'ok':False,'reason':'PRECHECK_FAILED'}
    if a.out:
        p=Path(a.out)
        if p.exists(): raise SystemExit(f'输出已存在，拒绝覆盖: {p}')
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(res,ensure_ascii=False,indent=2))
    return 0 if ok_hash and ok_files else 2
if __name__=='__main__': raise SystemExit(main())

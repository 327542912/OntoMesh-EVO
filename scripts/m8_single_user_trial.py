#!/usr/bin/env python3
"""M8.5 本地单用户试运行：真实已批准基线 + 真实 HTTP 本地服务 + 产品库会话落盘。

仅在本机回环地址执行；不把 API token 写入报告或仓库；结束后卸载模型并关闭端口。
"""
from __future__ import annotations
import argparse, http.client, json, secrets, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from deployment.runtime_bridge import DeploymentRuntime  # noqa: E402
from deployment.local_service import LocalAPIServer  # noqa: E402
from deployment.backup_restore import sha256_file  # noqa: E402
from deployment.model_admission import select_default_model_id  # noqa: E402

def _request(port, method, path, body=None, token=None, timeout=120):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    headers={}
    if token: headers['Authorization']='Bearer '+token
    data=None
    if body is not None:
        data=json.dumps(body,ensure_ascii=False).encode('utf-8'); headers['Content-Type']='application/json'
    c.request(method,path,body=data,headers=headers)
    r=c.getresponse(); raw=r.read(); c.close()
    return r.status, json.loads(raw)

def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--research-db', default=str(ROOT/'data/ontomesh_evo.db'))
    ap.add_argument('--product-db', default=str(ROOT/'data/product/ontomesh_product_v0.1.db'))
    ap.add_argument('--registry', default=str(ROOT/'data/product/production_model_registry_v0.1.json'))
    ap.add_argument('--model-id', default='')
    ap.add_argument('--out', default=str(ROOT/'data/product/m8_single_user_trial_v0.1.json'))
    a=ap.parse_args()
    model_id = a.model_id or select_default_model_id(a.registry)
    out=Path(a.out)
    if out.exists(): raise SystemExit(f'试运行报告已存在，拒绝覆盖: {out}')
    before=sha256_file(a.research_db)
    token=secrets.token_urlsafe(32)
    bridge=DeploymentRuntime(research_db_path=a.research_db, product_db_path=a.product_db,
                             registry_path=a.registry, model_id=model_id, owner_id='user:qiu', base_dir=ROOT)
    t0=time.time(); info=bridge.start(); load_s=time.time()-t0
    srv=LocalAPIServer(bridge, token=token, host='127.0.0.1', port=0)
    port=srv.start_background()[1]
    try:
        hst, health=_request(port,'GET','/health')
        t1=time.time()
        st, body=_request(port,'POST','/v1/chat',{
            'query':'热启动继续训练（+8000 步）可继续降低验证损失',
            'request_key':'req_m8_trial_0001'}, token=token)
        chat_s=time.time()-t1
        unauth_st,_=_request(port,'POST','/v1/chat',{'query':'x'})
        turns=None
        if body.get('session_id') and bridge.sessions is not None:
            res=bridge.sessions.load_turns(body['session_id'],'user:qiu')
            turns=[{'turn_id':t.id,'turn_index':t.turn_index,'decision':t.decision,
                    'model_id':t.model_id,'adapter_id':t.adapter_id,'user_text':t.user_text}
                   for t in res.turns]
        after=sha256_file(a.research_db)
        report={'format':'ontomesh-m8-single-user-trial/1','status':'PASS' if (hst==200 and st==200 and unauth_st==401 and after==before and turns) else 'FAIL',
                'model_id':model_id,'registry_sha256':sha256_file(a.registry),'host':'127.0.0.1','port':port,
                'model_load_seconds':round(load_s,2),'chat_seconds':round(chat_s,2),
                'health':{'status_code':hst,'body':health},'chat':{'status_code':st,'body':body},
                'unauthenticated_rejected':unauth_st==401,'session_turns':turns,
                'research_db_sha256_before':before,'research_db_sha256_after':after,'research_db_unchanged':after==before,
                'token_recorded':False,'note':'本地单用户试运行；不是 M5-C 晋级，不改变 step32 NOT_PROMOTED 状态。'}
    finally:
        srv.shutdown()
        try: bridge.gateway.unload()
        except Exception: pass
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['status']=='PASS' else 2
if __name__=='__main__': raise SystemExit(main())

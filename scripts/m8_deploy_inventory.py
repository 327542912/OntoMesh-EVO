#!/usr/bin/env python3
"""M8.0 部署资产盘点（只读扫描，只生成清单；不启动服务、不迁移数据库、不改模型状态）。"""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
ASSETS = [
    ("runtime_code","cognitive/service.py"),("runtime_code","assistant/runtime.py"),
    ("product_db_schema","memory/database.py"),("session_store","cognitive/session_store.py"),
    ("personal_task_store","cognitive/personal_task_store.py"),("preference_service","cognitive/preference_service.py"),
    ("recovery_inspector","cognitive/recovery_inspector.py"),("gate_audit","training/gate_audit.py"),
    ("blind_rubric","training/blind_rubric.py"),("review_signature","training/review_signature.py"),
    ("model_artifacts","training/model_artifacts.py"),("continual_cycle","training/continual_cycle.py"),
    ("qwen_adapter","training/qwen_adapter.py"),("base_model_manifest","data/m45_model_artifacts.db"),
    ("research_db_readonly","data/ontomesh_evo.db"),
]
def sha(p: Path):
    if not p.is_file(): return None
    h=hashlib.sha256(); 
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",required=True); a=ap.parse_args()
    out=Path(a.out)
    if out.exists(): raise SystemExit(f"输出已存在: {out}")
    items=[]
    for role,rel in ASSETS:
        p=ROOT/rel
        items.append({"role":role,"path":rel,"exists":p.exists(),"size":p.stat().st_size if p.is_file() else None,"sha256":sha(p)})
    doc={"format":"ontomesh-m8-deploy-inventory/1","generated_at_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "environment":{"platform":platform.platform(),"python":sys.version.split()[0],"cpu_count":__import__('os').cpu_count(),"gpu_required_for_this_inventory":False},
         "assets":items,
         "deployment_boundary":{
             "research_db":"READ_ONLY schema v7; never migrate in M8",
             "product_db":"separate new DB required (not yet created)",
             "production_model":"NOT_SELECTED; step32 is NOT_PROMOTED and must not be wired to production",
             "m5c_gate":"NOT_PROMOTED / PENDING_BLIND_RATING / EVAL_PENDING",
             "network_service_started":False,"db_migrated":False,"training_started":False},
         "note":"M8.0 仅资产盘点与部署边界冻结；M5-C/M6 外部评审线与 M8 产品线并行但互不授权。"}
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"ok":True,"out":str(out),"n_assets":len(items),"missing":[i['role'] for i in items if not i['exists']]},ensure_ascii=False,indent=2))
if __name__=="__main__": main()

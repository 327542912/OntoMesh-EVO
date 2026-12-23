#!/usr/bin/env python3
"""OntoMesh EVO 最小交互入口（M2）。

用法：python3 -m api.cli [--adapter echo] [--model MODEL_PATH] [--db PATH]
默认 echo 垫片，仅验证管线；真实模型：--adapter hf --model <1.5B/3B 本地路径>。
命令：/help /nodes /show <id> /search <q> /remember <标题> | <内容> /evidence <原文> /ingest <.json> /stats /quit
非斜杠开头 → 直接向模型提问（带记忆检索）。
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys

from assistant.runtime import AssistantRuntime
from cognitive.service import OntoMeshMemory
from core.config import Config
from learning.ingest import ingest_experiment, load_record
from model.adapter import make_adapter

HELP = """命令：
  /remember 标题 | 内容     把一句话存成 FACT（先落用户证据 → 提议 → 校验）
  /evidence 原文             存一条用户证据
  /search 关键词             检索已准入知识
  /show 节点id               查看节点 + 校验记录
  /nodes [状态]              列出节点（默认全部）
  /ingest 实验记录.json      沉淀一条实验记录（假设+结论+关系）
  /stats                     计数
  /help /quit
  其他文本 → 提问（自动检索记忆并组装上下文）"""


def run(db_path: str | None = None, adapter_kind: str = "echo", model_path: str = "") -> None:
    cfg = Config(db_path=__import__("pathlib").Path(db_path)) if db_path else Config.from_env()
    mem = OntoMeshMemory(cfg)
    adapter = make_adapter(adapter_kind, model_path) if adapter_kind != "echo" else make_adapter("echo")
    rt = AssistantRuntime(mem, adapter)
    print(f"OntoMesh EVO CLI | db={cfg.db_path} | adapter={adapter.adapter_id}:{adapter.model_id}")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/help":
            print(HELP); continue
        if line == "/stats":
            print(json.dumps(mem.repo.counts(), ensure_ascii=False)); continue
        if line.startswith("/remember"):
            body = line[len("/remember"):].strip()
            if "|" not in body:
                print("格式：/remember 标题 | 内容"); continue
            title, content = [x.strip() for x in body.split("|", 1)]
            ev = rt.record_user_statement(content)
            res = rt.propose_fact(title, content, [ev])
            validation = res.get("validation") or {}
            print(f"proposal {res['proposal_id']} status={res['status']} persisted={res['persisted']} "
                  f"applied={res['applied']} passed={validation.get('passed')}")
            continue
        if line.startswith("/evidence"):
            text = line[len("/evidence"):].strip()
            print("evidence:", rt.record_user_statement(text)); continue
        if line.startswith("/search"):
            q = line[len("/search"):].strip()
            result = rt.retrieve(q)
            print(f"  decision={result.decision.value} hits={len(result.hits)}")
            for h in result.hits:
                print(f"  {h.score:.3f} [{h.node_id}] {h.title}：{h.content}")
            continue
        if line.startswith("/show"):
            nid = line[len("/show"):].strip()
            try:
                print(json.dumps(mem.structure.analyze(nid), ensure_ascii=False, indent=2))
            except KeyError as e:
                print(e)
            continue
        if line.startswith("/nodes"):
            parts = line.split()
            nodes = mem.repo.find_nodes(status=parts[1] if len(parts) > 1 else None)
            for n in nodes:
                print(f"  {n.id} [{n.status}] ({n.node_type}) {n.title}")
            continue
        if line.startswith("/ingest"):
            path = line[len("/ingest"):].strip()
            try:
                print(json.dumps(ingest_experiment(mem, load_record(path)), ensure_ascii=False))
            except Exception as e:
                print("ingest 失败:", e)
            continue
        res = rt.answer(line)
        print(f"evo> {res.answer}")
        print(f"  decision={res.status} refusal_reason={res.refusal_reason or '-'}")
        if res.used_hits:
            print("  引用:", ", ".join(f"{h.node_id}({h.title})" for h in res.used_hits))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--adapter", default="echo", choices=["echo", "hf", "llamacpp", "ontomesh"])
    ap.add_argument("--model", default="")
    a = ap.parse_args()
    run(a.db, a.adapter, a.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
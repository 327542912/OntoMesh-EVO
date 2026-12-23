#!/usr/bin/env python3
"""CPU 认知记忆原型 CLI：只读查询 answer/lookup/history（用 --demo 在临时库演示修订）。"""
from __future__ import annotations
import argparse, json, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cognitive.memory_reader import MemoryReader
from cognitive.service import OntoMeshMemory
from core.config import Config
from memory.database import Database
from memory.repository import Repository


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["answer", "lookup", "history", "demo"])
    ap.add_argument("query", nargs="?", default="")
    ap.add_argument("--db", default=None)
    ap.add_argument("--top-k", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "demo":
        cfg = Config(db_path=Path(tempfile.mkdtemp(prefix="ontomesh_mem_")) / "demo.db")
    else:
        cfg = None
    if a.cmd != "demo":
        db_path = Path(a.db).expanduser() if a.db else Config.from_env().db_path
        db = Database(db_path, readonly=True)
        class _ReadOnlyMem:
            def __init__(self, db):
                self.db = db
                self.repo = Repository(db)
        r = MemoryReader(_ReadOnlyMem(db))
    else:
        mem = OntoMeshMemory(cfg)
        r = MemoryReader(mem)
    if a.cmd == "demo":
        ev1 = mem.nodes.add_evidence("DOCUMENT", "demo://v1", excerpt="2025 年版：结转周期为 7 天", license="internal")
        n = mem.nodes.create_node("FACT", "退货结转周期", "退货结转周期为 7 天", 0.9, [ev1.id])
        before = r.answer("退货结转周期是几天")
        ev2 = mem.nodes.add_evidence("DOCUMENT", "demo://v2", excerpt="2026 修订：结转周期为 10 天", license="internal")
        h = r.revision_history(n.id)
        proposal = r.record_revision(n.id, {"content": "退货结转周期为 10 天"}, "政策修订", [ev2.id], actor="user")
        # demo 临时库中模拟独立批准后的受治理修订；record_revision 本身只返回 PROPOSED，不落库
        mem.nodes.revise(n.id, {"content": "退货结转周期为 10 天"}, "政策修订", evidence_ids=[ev2.id], actor="user")
        mem.nodes.validate(n.id, actor="user")
        after = r.answer("退货结转周期是几天")
        out = {"before": before, "revision_proposal": proposal,
               "history_before": len(h["revisions"]), "after": after,
               "history_after": r.revision_history(n.id)["revisions"]}
        print(json.dumps(out, ensure_ascii=False, indent=2)); return 0
    if a.cmd == "answer": obj = r.answer(a.query, top_k=a.top_k)
    elif a.cmd == "lookup": obj = r.lookup(a.query, top_k=a.top_k, include_history=True)
    else: obj = r.revision_history(a.query)
    print(json.dumps(obj, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""批量导入知识节点 JSON：[{node_type,title,content,confidence,evidence_ids,tags}]。
用法：python3 scripts/import_data.py nodes.json
走 create_node（带校验）：不合格的保留 CANDIDATE 并打印原因，不会静默丢弃。"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cognitive.service import OntoMeshMemory  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__); return 1
    items = json.load(open(sys.argv[1], encoding="utf-8"))
    mem = OntoMeshMemory()
    ok = bad = 0
    for it in items:
        n = mem.nodes.create_node(
            node_type=it.get("node_type", "FACT"), title=it.get("title", ""), content=it.get("content", ""),
            confidence=it.get("confidence", 0.0), evidence_ids=it.get("evidence_ids", []),
            tags=it.get("tags", []), actor="import")
        flag = n.status == "VALIDATED"
        ok += flag; bad += (not flag)
        print(("OK  " if flag else "CAND") , n.id, n.title)
    print(f"imported validated={ok} candidate={bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

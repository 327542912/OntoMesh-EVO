#!/usr/bin/env python3
"""把真实研究资料批量灌入 OntoMesh EVO 知识库（A 阶段）。

用法：
  python3 scripts/load_research_corpus.py                 # 用默认库 data/ontomesh_evo.db
  python3 scripts/load_research_corpus.py --db X.db --fresh
读 data/experiments/*.json（ExperimentRecord 列表或单条）和 data/facts.json（带 evidence_refs 的事实）。
幂等：重复运行会复用已存在的节点/关系，只补新增证据。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cognitive.service import OntoMeshMemory  # noqa: E402
from cognitive.structure_manager import content_fingerprint  # noqa: E402
from core.config import Config  # noqa: E402
from learning.ingest import ExperimentRecord, ingest_experiment  # noqa: E402


def ingest_fact(mem: OntoMeshMemory, item: dict) -> dict:
    """幂等：同类型+标题+正文指纹的节点已存在则复用；证据按 (type, ref, excerpt) 去重。"""
    ntype = item.get("node_type", "FACT")
    fp = content_fingerprint(item["title"], item["content"])
    for n in mem.repo.find_nodes(node_type=ntype, title=item["title"], content_hash=fp):
        if n.status != "DEPRECATED":
            return {"id": n.id, "status": n.status + " (existing)", "title": n.title}
    # 修订后旧文本重跑：同类型+标题已有活跃节点则复用，避免把修订前内容重新建成重复节点
    for n in mem.repo.find_nodes(node_type=ntype, title=item["title"]):
        if n.status != "DEPRECATED":
            return {"id": n.id, "status": n.status + " (existing title; revised content kept)", "title": n.title}
    ev_ids = []
    for ref in item.get("evidence_refs", []):
        ev = mem.repo.find_evidence(ref.get("source_type", "DOCUMENT"), ref.get("source_ref", ""), ref.get("excerpt", ""))
        if ev is None:
            ev = mem.nodes.add_evidence(ref.get("source_type", "DOCUMENT"), ref.get("source_ref", ""),
                                        excerpt=ref.get("excerpt", ""), license=ref.get("license", "internal"))
        ev_ids.append(ev.id)
    n = mem.nodes.create_node(node_type=ntype, title=item["title"], content=item["content"],
                              confidence=item.get("confidence", 0.0), evidence_ids=ev_ids,
                              tags=item.get("tags", []), actor="corpus_loader")
    return {"id": n.id, "status": n.status, "title": n.title}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--fresh", action="store_true", help="删除现有库后重建")
    ap.add_argument("--experiments", default=str(ROOT / "data" / "experiments"))
    ap.add_argument("--facts", default=str(ROOT / "data" / "facts.json"))
    ap.add_argument("--revisions", default=str(ROOT / "data" / "revisions_batch2.json"))
    ap.add_argument("--concepts", default=str(ROOT / "data" / "concepts_batch3.json"))
    ap.add_argument("--extra-relations", default=str(ROOT / "data" / "relations_batch3.json"))
    a = ap.parse_args()
    cfg = Config(db_path=Path(a.db)) if a.db else Config.from_env()
    if a.fresh and cfg.db_path.exists():
        cfg.db_path.unlink()
    mem = OntoMeshMemory(cfg)

    exp_files = sorted(glob.glob(str(Path(a.experiments) / "*.json")))
    for fp in exp_files:
        data = json.load(open(fp, encoding="utf-8"))
        records = data if isinstance(data, list) else [data]
        print(f"== {Path(fp).name}: {len(records)} experiment records")
        for d in records:
            out = ingest_experiment(mem, ExperimentRecord(**d), actor="corpus_loader")
            print(f"  {d['experiment_id']:>6}  hyp={out['statuses']['hypothesis']:<9} exp={out['statuses']['experiment']:<9} "
                  f"rel={out['statuses']['relation']:<9} ({d.get('relation')})")

    if Path(a.facts).exists():
        facts = json.load(open(a.facts, encoding="utf-8"))
        print(f"== {Path(a.facts).name}: {len(facts)} facts")
        for it in facts:
            r = ingest_fact(mem, it)
            print(f"  [{r['status']:<9}] {r['title']}")

    # ---- 假设修订（P2）：走 revise → 重新校验；修订历史保留旧快照，关系挂起后还原 ----
    if Path(a.revisions).exists():
        revs = json.load(open(a.revisions, encoding="utf-8"))
        print(f"== {Path(a.revisions).name}: {len(revs)} revisions")
        for rv in revs:
            cands = [n for n in mem.repo.find_nodes(title=rv["node_title"], node_type=rv.get("expected_type"))
                     if n.status != "DEPRECATED"]
            if not cands:
                print("  [skip] 目标节点不存在:", rv["node_title"]); continue
            node = cands[0]
            if node.content == rv["changes"].get("content") and all(
                    getattr(node, k) == v for k, v in rv["changes"].items() if k in ("title", "node_type")):
                print(f"  [existing] {node.title} (v{node.version}, {node.status})"); continue
            ev_ids = []
            for ref in rv.get("evidence_refs", []):
                ev = mem.repo.find_evidence(ref.get("source_type", "DOCUMENT"), ref.get("source_ref", ""), ref.get("excerpt", ""))
                if ev is None:
                    ev = mem.nodes.add_evidence(ref.get("source_type", "DOCUMENT"), ref.get("source_ref", ""),
                                                excerpt=ref.get("excerpt", ""), license=ref.get("license", "internal"))
                ev_ids.append(ev.id)
            mem.nodes.revise(node.id, rv["changes"], reason=rv.get("reason", ""), evidence_ids=ev_ids, actor="corpus_loader")
            rep = mem.nodes.validate(node.id)          # REVISED → VALIDATED（关系自动还原）
            after = mem.repo.get_node(node.id)
            print(f"  revised {after.title}: v{node.version}→v{after.version} status={after.status} revalidated={rep.passed}")

    # ---- M4.1-B1 第三批：真实 CONCEPT 节点（定义 + 边界 + 证据） ----
    if Path(a.concepts).exists():
        concepts = json.load(open(a.concepts, encoding="utf-8"))
        print(f"== {Path(a.concepts).name}: {len(concepts)} concepts")
        for it in concepts:
            r = ingest_fact(mem, it)
            print(f"  [{r['status']:<9}] {r['title']}")
        # 结构校验：所有概念必须 VALIDATED 且有证据
        for n in mem.repo.find_nodes(node_type="CONCEPT"):
            if n.status != "VALIDATED" or not n.evidence_ids:
                raise RuntimeError(f"CONCEPT 节点未通过校验或缺证据: {n.id} {n.title} status={n.status}")
            print(f"  checked CONCEPT {n.id} {n.title} status={n.status} evidence={len(n.evidence_ids)}")

    # ---- M4.1-B1 第三批：真实关系（支撑两跳路径） ----
    if Path(a.extra_relations).exists():
        rels = json.load(open(a.extra_relations, encoding="utf-8"))
        print(f"== {Path(a.extra_relations).name}: {len(rels)} extra relations")
        for rel in rels:
            src = [n for n in mem.repo.find_nodes(node_type=rel.get("source_type"), title=rel["source_title"])
                   if n.status != "DEPRECATED"]
            tgt = [n for n in mem.repo.find_nodes(node_type=rel.get("target_type"), title=rel["target_title"])
                   if n.status != "DEPRECATED"]
            if not src or not tgt:
                raise RuntimeError(f"关系端点不存在: {rel['source_title']} -> {rel['target_title']}")
            ev_ids = []
            for ref in rel.get("evidence_refs", []):
                ev = mem.repo.find_evidence(ref.get("source_type", "DOCUMENT"), ref.get("source_ref", ""), ref.get("excerpt", ""))
                if ev is None:
                    ev = mem.nodes.add_evidence(ref.get("source_type", "DOCUMENT"), ref.get("source_ref", ""),
                                                excerpt=ref.get("excerpt", ""), license=ref.get("license", "internal"))
                ev_ids.append(ev.id)
            existing = [r for r in mem.repo.list_relations(source_id=src[0].id, target_id=tgt[0].id,
                                                          relation_type=rel["relation_type"])
                        if r.status != "RETIRED"]
            if existing:
                print(f"  [existing] {rel['source_title']} -{rel['relation_type']}-> {rel['target_title']} ({existing[0].status})")
                continue
            out = mem.relations.add_relation(src[0].id, tgt[0].id, rel["relation_type"], ev_ids,
                                            confidence=rel.get("confidence", 0.8), actor="corpus_loader")
            if out.status != "ACTIVE":
                raise RuntimeError(f"关系校验未通过: {rel['source_title']} -> {rel['target_title']} status={out.status}")
            print(f"  [ACTIVE] {rel['source_title']} -{rel['relation_type']}-> {rel['target_title']} ({out.id})")

    print("counts:", json.dumps(mem.repo.counts(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
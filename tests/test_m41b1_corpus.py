"""M4.1-B1：CONCEPT 扩充、概念层级链与 v0.3.0 数据质量回归。"""
import json
import subprocess
import sys
from pathlib import Path

from cognitive.service import OntoMeshMemory
from core.config import Config

ROOT = Path(__file__).resolve().parent.parent


def _load_fresh(tmp_path):
    db = tmp_path / "b1.db"
    subprocess.run([sys.executable, str(ROOT / "scripts/load_research_corpus.py"),
                    "--db", str(db), "--fresh"], check=True, cwd=str(ROOT),
                   capture_output=True, text=True, timeout=180)
    return db, OntoMeshMemory(Config(db_path=db))


def test_concepts_batch3_file_schema_and_evidence():
    concepts = json.loads((ROOT / "data/concepts_batch3.json").read_text(encoding="utf-8"))
    assert len(concepts) == 12
    titles = {c["title"] for c in concepts}
    assert len(titles) == 12
    for c in concepts:
        assert c["node_type"] == "CONCEPT"
        assert len(c["content"]) >= 40
        assert len(c.get("evidence_refs", [])) >= 2
        for ref in c["evidence_refs"]:
            assert ref.get("source_type") and ref.get("source_ref") and ref.get("excerpt")


def test_load_concepts_and_chains_into_fresh_db(tmp_path):
    db, mem = _load_fresh(tmp_path)
    nodes = mem.repo.find_nodes(node_type="CONCEPT")
    assert len(nodes) == 12 and all(n.status == "VALIDATED" and n.evidence_ids for n in nodes)
    rels = json.loads((ROOT / "data/relations_batch3.json").read_text(encoding="utf-8"))
    assert len(rels) == 12
    by_title = {n.title: n for n in nodes}
    for r in rels:
        s = by_title[r["source_title"]] if r["source_title"] in by_title else None
        t = by_title[r["target_title"]]
        found = [x for x in mem.repo.list_relations(source_id=(s.id if s else None), target_id=t.id)
                 if x.status == "ACTIVE"] if s else []
        # 非 CONCEPT 源节点需要按标题另查
        if s is None:
            src_nodes = [n for n in mem.repo.find_nodes(title=r["source_title"])]
            assert src_nodes
            found = [x for x in mem.repo.list_relations(source_id=src_nodes[0].id, target_id=t.id)
                     if x.status == "ACTIVE" and x.relation_type == r["relation_type"]]
        assert found, r
    # 防止最大来源组膨胀：不得存在「假设→架构概念」的活跃中心边
    arch = by_title["三通道 OntoMesh 架构"]
    incoming = [x for x in mem.repo.list_relations(target_id=arch.id) if x.status == "ACTIVE"]
    assert all(mem.repo.get_node(x.source_id).node_type != "HYPOTHESIS" for x in incoming)


def test_build_v030_dataset_stats_and_verify(tmp_path):
    db, _ = _load_fresh(tmp_path)
    out = tmp_path / "v030.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/build_dataset.py"), "--db", str(db),
                        "--name", "ontomesh-research", "--version", "v0.3.0", "--approve",
                        "--out", str(out)], check=True, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert "verify: OK" in r.stdout
    d = json.loads(out.read_text(encoding="utf-8"))
    st = d["dataset"]["stats"]
    assert st["total"] == 81 and st["groups"] == 15
    assert st["train"] == 64 and st["val"] == 8 and st["test"] == 9
    assert st["by_type"]["concept_classify"] == 12
    assert st["by_type"]["multi_step"] == 9
    all_items = [x for k in ("train", "val", "test") for x in d["splits"][k]]
    assert len(all_items) == 81
    from collections import Counter
    gc = Counter(x["source_group_id"] for x in all_items)
    assert max(gc.values()) / len(all_items) < 0.2


def test_multi_step_answers_are_middle_nodes(tmp_path):
    db, mem = _load_fresh(tmp_path)
    out = tmp_path / "v030.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/build_dataset.py"), "--db", str(db),
                    "--name", "ontomesh-research", "--version", "v0.3.0", "--approve",
                    "--out", str(out)], check=True, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    d = json.loads(out.read_text(encoding="utf-8"))
    titles = {n.title: n.id for n in mem.repo.find_nodes()}
    ms = [x for k in ("train", "val", "test") for x in d["splits"][k] if x["sample_type"] == "multi_step"]
    assert len(ms) == 9
    for x in ms:
        ans = titles[x["messages"][1]["content"].strip()]
        rels = [mem.repo.get_relation(i) for i in x.get("source_ids", [])]
        rels = [r for r in rels if r and r.status == "ACTIVE"]
        assert len(rels) >= 2
        assert ans in {r.source_id for r in rels} and ans in {r.target_id for r in rels}, x


def test_loader_rerun_is_idempotent_after_revision(tmp_path):
    db, mem = _load_fresh(tmp_path)
    before = mem.repo.counts()
    subprocess.run([sys.executable, str(ROOT / "scripts/load_research_corpus.py"),
                    "--db", str(db)], check=True, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    after = mem.repo.counts()
    assert after["knowledge_nodes"] == before["knowledge_nodes"] == 40
    assert after["knowledge_relations"] == before["knowledge_relations"]

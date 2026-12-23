"""CPU 认知记忆原型：证据引用、冲突展示、修订历史、修订后回答、只读真实库。"""
import hashlib, json, subprocess, sys
from pathlib import Path

import pytest

from cognitive.memory_reader import MemoryReader
from cognitive.service import OntoMeshMemory
from core.config import Config

ROOT = Path(__file__).resolve().parent.parent


def _mem(tmp_path):
    return OntoMeshMemory(Config(db_path=tmp_path / "m.db", confidence_threshold=0.60))


def test_answer_cites_evidence_and_governed_revision_updates_answer(tmp_path):
    mem = _mem(tmp_path); r = MemoryReader(mem)
    ev1 = mem.nodes.add_evidence("DOCUMENT", "policy://v1", excerpt="周期 7 天", license="internal")
    n = mem.nodes.create_node("FACT", "退货结转周期", "退货结转周期为 7 天", 0.9, [ev1.id])
    a1 = r.answer("退货结转周期是几天")
    assert a1["status"] == "answered" and "7 天" in a1["answer"] and n.id in a1["answer"]
    assert a1["citations"][0]["id"] == ev1.id and a1["citations"][0]["source_ref"] == "policy://v1"
    with pytest.raises(PermissionError):
        r.record_revision(n.id, {"content": "退货结转周期为 10 天"}, "x", [ev1.id], actor="model:self")
    ev2 = mem.nodes.add_evidence("DOCUMENT", "policy://v2", excerpt="周期 10 天", license="internal")
    # M6-A2: record_revision 只返回 PROPOSED，不直接修改节点
    with pytest.warns(DeprecationWarning):
        proposal = r.record_revision(n.id, {"content": "退货结转周期为 10 天"}, "政策修订", [ev2.id], actor="user")
    assert proposal["status"] == "PROPOSED" and proposal["persisted"] is False
    assert mem.repo.get_node(n.id).version == 1
    assert mem.repo.get_node(n.id).content == "退货结转周期为 7 天"
    assert r.revision_history(n.id)["revisions"] == []
    # 临时库测试中模拟独立批准后的受治理修订（不是 MemoryReader 的写行为）
    mem.nodes.revise(n.id, {"content": "退货结转周期为 10 天"}, "政策修订", evidence_ids=[ev2.id], actor="user")
    mem.nodes.validate(n.id, actor="user")
    a2 = r.answer("退货结转周期是几天")
    assert a2["status"] == "answered" and "10 天" in a2["answer"] and "7 天" not in a2["answer"]
    assert {c["id"] for c in a2["citations"]} == {ev1.id, ev2.id}  # 修订合并保留旧证据
    hist = r.revision_history(n.id)
    assert len(hist["revisions"]) >= 1
    assert hist["revisions"][0]["snapshot"]["content"] == "退货结转周期为 7 天"  # 旧版本可追溯


def test_conflict_is_shown_not_resolved_and_unknown_refuses(tmp_path):
    mem = _mem(tmp_path); r = MemoryReader(mem)
    ev1 = mem.nodes.add_evidence("DOCUMENT", "doc://a", excerpt="支持 A", license="internal")
    ev2 = mem.nodes.add_evidence("DOCUMENT", "doc://b", excerpt="支持 B", license="internal")
    a = mem.nodes.create_node("FACT", "缓存上限方案甲", "缓存上限为 100MB", 0.9, [ev1.id])
    b = mem.nodes.create_node("FACT", "缓存上限方案乙", "缓存上限为 256MB", 0.9, [ev2.id])
    rel = mem.relations.add_relation(a.id, b.id, "CONTRADICTS", [ev1.id, ev2.id])
    assert rel.status == "ACTIVE"
    res = r.answer("缓存上限是多少")
    assert res["status"] == "conflict" and res["conflict"] is True
    assert a.id in res["answer"] and b.id in res["answer"] and "不能单一断言" in res["answer"]
    assert r.answer("完全不存在的量子共识通道")["status"] == "unknown"
    mem.nodes.deprecate(a.id, "废弃"); mem.relations.retract_relation(rel.id, "撤回冲突")
    mem.nodes.deprecate(b.id, "废弃")
    assert r.answer("缓存上限是多少")["status"] == "inactive_only"


def test_readonly_cli_does_not_modify_db(tmp_path):
    mem = _mem(tmp_path)
    ev = mem.nodes.add_evidence("DOCUMENT", "doc://x", excerpt="e", license="internal")
    mem.nodes.create_node("FACT", "唯一测试事实", "内容是只读查询", 0.9, [ev.id])
    db = tmp_path / "m.db"; before = hashlib.sha256(db.read_bytes()).hexdigest()
    r = subprocess.run([sys.executable, "scripts/memory_reader_cli.py", "answer", "唯一测试事实",
                        "--db", str(db)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["status"] == "answered"
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before

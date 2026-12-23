"""M6-A1：MemoryReadPort 契约与结果类型测试（不涉及读取实现或数据库写入）。"""
import ast
import dataclasses
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from cognitive.memory_port import (
    AnswerDecision,
    ConflictRef,
    EvidenceRef,
    LineageEntry,
    MemoryHit,
    MemoryQueryRequest,
    MemoryQueryResult,
    MemoryReadPort,
    NodeHistory,
    RevisionRecord,
)
from core.types import ADMITTED_STATUSES, NodeStatus

ROOT = Path(__file__).resolve().parent.parent


def test_answer_decision_has_exactly_five_states():
    assert {d.name: d.value for d in AnswerDecision} == {
        "ANSWERABLE": "ANSWERABLE",
        "CONFLICT": "CONFLICT",
        "INSUFFICIENT_EVIDENCE": "INSUFFICIENT_EVIDENCE",
        "NOT_FOUND": "NOT_FOUND",
        "NOT_ADMITTED": "NOT_ADMITTED",
    }
    assert not isinstance(AnswerDecision.ANSWERABLE, bool)


def test_memory_hit_admitted_uses_canonical_status_set():
    assert ADMITTED_STATUSES == {"VALIDATED", "CONSOLIDATION_READY", "CONSOLIDATED"}
    for status in NodeStatus:
        hit = MemoryHit(node_id="n1", node_type="FACT", title="t", content="c", status=status.value)
        assert hit.admitted is (status.value in ADMITTED_STATUSES)
    # 传入 Enum 值时也能正确派生
    hit = MemoryHit(node_id="n1", node_type="FACT", title="t", content="c", status=NodeStatus.VALIDATED)
    assert hit.admitted is True
    assert hit.to_dict()["status"] == "VALIDATED"
    assert hit.to_dict()["admitted"] is True


def test_result_types_are_frozen_and_serialize_nested_enums():
    ev = EvidenceRef(evidence_id="e1", source_type="DOCUMENT", source_ref="doc://a", content_hash="h1")
    missing = EvidenceRef.missing_ref("e2")
    assert missing.missing is True and missing.source_ref == ""
    conflict = ConflictRef(
        relation_id="kr1", node_id="n1", other_node_id="n2", other_title="另一条",
        other_status="VALIDATED", other_version=2, relation_evidence=[ev], other_evidence=[missing],
    )
    hit = MemoryHit(
        node_id="n1", node_type="FACT", title="标题", content="正文", status="VALIDATED",
        version=2, score=1.5, evidence=[ev], conflicts=[conflict],
    )
    result = MemoryQueryResult(
        query="q", decision=AnswerDecision.ANSWERABLE, reason="admitted_match",
        hits=[hit], citations=[ev], conflicts=[conflict], evidence_complete=True,
    )
    assert isinstance(conflict.relation_evidence, tuple)
    assert isinstance(hit.evidence, tuple)
    assert isinstance(result.hits, tuple) and isinstance(result.conflicts, tuple)
    payload = result.to_dict()
    assert payload["decision"] == "ANSWERABLE"
    assert payload["hits"][0]["admitted"] is True
    assert payload["hits"][0]["evidence"][0]["evidence_id"] == "e1"
    assert payload["conflicts"][0]["relation_evidence"][0]["source_type"] == "DOCUMENT"
    assert payload["conflicts"][0]["other_evidence"][0]["missing"] is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        hit.title = "改标题"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.decision = AnswerDecision.CONFLICT  # type: ignore[misc]


def test_query_request_validation_and_defaults():
    req = MemoryQueryRequest(query="缓存上限")
    assert req.top_k == 3 and req.include_history is False
    with pytest.raises(ValueError):
        MemoryQueryRequest(query="q", top_k=0)
    with pytest.raises(ValueError):
        MemoryQueryRequest(query="q", top_k=True)  # bool 不是合法 top_k
    with pytest.raises(TypeError):
        MemoryQueryRequest(query="q", include_history="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MemoryQueryRequest(query=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MemoryQueryResult(query="q", decision="ANSWERABLE")  # type: ignore[arg-type]


def test_revision_history_contract_preserves_snapshot_and_lineage():
    node = MemoryHit(node_id="n2", node_type="FACT", title="新标题", content="新正文",
                     status="REVISED", version=2, lineage_id="n1")
    rev = RevisionRecord(revision_id=1, node_id="n2", version=1, change_type="REVISE",
                         snapshot={"title": "旧标题"}, reason="政策修订",
                         evidence_ids=["e1"], actor="user")
    hist = NodeHistory(
        node=node,
        revisions=[rev],
        lineage=[LineageEntry(node_id="n1", status="VALIDATED", version=1, title="旧标题")],
    )
    assert isinstance(hist.revisions, tuple) and isinstance(hist.lineage, tuple)
    assert hist.node.admitted is False
    assert hist.to_dict()["revisions"][0]["snapshot"]["title"] == "旧标题"
    assert hist.to_dict()["revisions"][0]["evidence_ids"] == ["e1"]
    assert hist.to_dict()["lineage"][0]["node_id"] == "n1"


def test_memory_read_port_is_read_only_protocol():
    assert MemoryReadPort._is_protocol is True  # type: ignore[attr-defined]
    methods = {name for name, value in MemoryReadPort.__dict__.items()
               if callable(value) and not name.startswith("_")}
    assert methods == {"lookup", "get_node", "revision_history", "find_conflicts", "get_evidence"}
    assert list(inspect.signature(MemoryReadPort.lookup).parameters) == ["self", "request"]
    assert list(inspect.signature(MemoryReadPort.get_node).parameters) == ["self", "node_id"]
    assert list(inspect.signature(MemoryReadPort.find_conflicts).parameters) == ["self", "node_id"]
    assert list(inspect.signature(MemoryReadPort.get_evidence).parameters) == ["self", "evidence_ids"]
    # 不允许通过协议暴露写入方法名
    for forbidden in ("write", "save", "insert", "update", "delete", "apply", "propose", "record_revision"):
        assert not hasattr(MemoryReadPort, forbidden)


def test_contract_module_does_not_import_assistant_or_database():
    source = (ROOT / "cognitive" / "memory_port.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(name.startswith("assistant") for name in imported)
    assert not any(name.startswith("memory") for name in imported)
    assert "core.types" in imported

    # 干净解释器导入后不能把 assistant / memory.database 带入模块图
    script = (
        "import sys; import cognitive.memory_port; "
        "assert 'assistant.runtime' not in sys.modules; "
        "assert 'assistant' not in sys.modules; "
        "assert 'memory.database' not in sys.modules; "
        "assert 'memory.repository' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
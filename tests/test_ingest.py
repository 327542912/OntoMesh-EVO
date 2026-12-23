import json

from core.types import NodeStatus, RelationStatus
from learning.ingest import ExperimentRecord, ingest_experiment, load_record


def _rec(**kw):
    base = dict(
        experiment_id="v14a",
        hypothesis_title="理通道读象数可提升表征",
        hypothesis_content="Q_r 来自 h_r，K/V 来自 concat(h_o,h_n)",
        conclusion_title="v14-A 结果",
        conclusion_content="val 5.9543，比 v11 差 1.2%，假设未获支持",
        config={"D": 64, "NL": 3, "seed": 7},
        metrics={"val_loss": 5.9543, "bits_per_char": 5.920},
        evidence_ref=[{"source_type": "EXPERIMENT_LOG", "source_ref": "ontomesh/v14a.log",
                       "excerpt": "val 5.9543", "license": "internal"}],
        relation="CONTRADICTS", tags=["ontomesh"],
    )
    base.update(kw)
    return ExperimentRecord(**base)


def test_ingest_experiment_creates_traceable_objects(mem):
    out = ingest_experiment(mem, _rec())
    assert out["statuses"] == {"hypothesis": "VALIDATED", "experiment": "VALIDATED",
                               "relation": RelationStatus.ACTIVE.value}
    exp = mem.repo.get_node(out["experiment_id"])
    assert "配置：" in exp.content and "指标：" in exp.content and "假设未获支持" in exp.content
    assert exp.meta["metrics"]["val_loss"] == 5.9543
    assert mem.repo.list_validations(out["experiment_id"])[-1]["passed"] is True
    # 证据可反查
    assert mem.repo.get_evidence(out["evidence_ids"][0]).source_ref == "ontomesh/v14a.log"


def test_ingest_requires_evidence(mem):
    try:
        ingest_experiment(mem, _rec(evidence_ref=[]))
    except ValueError as e:
        assert "证据" in str(e)
    else:
        raise AssertionError("缺证据应拒绝")


def test_ingest_low_confidence_stays_candidate(mem):
    out = ingest_experiment(mem, _rec(hypothesis_confidence=0.4, relation="SUPPORTS"))
    assert out["statuses"]["hypothesis"] == "CANDIDATE"
    assert out["statuses"]["relation"] == "CANDIDATE"   # 指向上限未获准入的假设，关系也不晋级
    assert mem.nodes.history(out["hypothesis_id"]) == []


def test_load_record_roundtrip(tmp_path):
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(_rec().__dict__, ensure_ascii=False), encoding="utf-8")
    rec = load_record(str(p))
    assert rec.experiment_id == "v14a" and rec.relation == "CONTRADICTS"
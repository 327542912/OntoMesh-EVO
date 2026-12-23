"""CPU 优先路线：容量探针报告结构与“不作认知宣称”边界。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_capacity_probe_report_marks_engineering_only():
    d = json.loads((ROOT / "data/cpu_pilot/cpu-capacity-v0.1.json").read_text(encoding="utf-8"))
    assert len(d["results"]) == 3
    for r in d["results"]:
        assert r["purpose"] == "engineering_capacity_only"
        assert r["cognitive_learning_claim"] == "none"
        assert r["params"] > 0 and r["tokens_per_second"] > 0
    assert any("不用于任何能力" in n for n in d["notes"])
    assert (ROOT / "CPU优先路线_v1.0.md").exists()

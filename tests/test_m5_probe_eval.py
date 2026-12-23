"""M5-B/M5-C 中文探针评估执行器测试（仅确定性桩与临时目录；不是模型基线）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from training.probe_eval import (DeterministicStubAdapter, ProbeEvalError, run_probe_eval,
                                 verify_probe_eval)

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "data/m5_plan/chinese-probe-v0.1.json"


def test_stub_run_36_rows_mechanical_metrics_and_no_total(tmp_path):
    rep = run_probe_eval(probe_path=PROBE, adapter=DeterministicStubAdapter(),
                         out_dir=tmp_path, run_name="unit_stub", model_id="stub:test")
    assert rep["status"] == "COMPLETED_MECHANICAL_ONLY"
    assert rep["adapter_is_real_model"] is False and rep["baseline_valid"] is False
    assert rep["no_single_total_score"] is True and rep["human_rubric_pending"] is True
    assert len(rep["per_dimension"]) == 6
    assert all(v["n"] == 6 for v in rep["per_dimension"].values())
    assert all(v["human_rubric_scoring"] == "PENDING_BLIND_RATING" for v in rep["per_dimension"].values())
    assert rep["stability"]["pairs"] == 3 and rep["stability"]["normalized_agree_count"] == 3
    # 不得出现跨维度合成总分
    assert "total_score" not in rep and "overall_score" not in rep
    rows = (tmp_path / "unit_stub" / "raw_outputs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 36
    v = verify_probe_eval(tmp_path / "unit_stub")
    assert v["ok"] is True and v["adapter_is_real_model"] is False


def test_non_deterministic_outputs_mark_stability_unstable(tmp_path):
    class Varying(DeterministicStubAdapter):
        adapter_id = "varying-test"
        def __init__(self): self.i = 0
        def generate(self, prompt, *, enable_thinking, do_sample, max_new_tokens):
            self.i += 1
            return f"答案{self.i}"
    rep = run_probe_eval(probe_path=PROBE, adapter=Varying(), out_dir=tmp_path,
                         run_name="vary", model_id="test:vary")
    assert rep["stability"]["normalized_agree_count"] == 0
    assert rep["stability"]["normalized_agree_rate"] == 0.0


def test_overwrite_and_bad_probe_or_adapter_rejected(tmp_path):
    stub = DeterministicStubAdapter()
    run_probe_eval(probe_path=PROBE, adapter=stub, out_dir=tmp_path, run_name="once", model_id="m")
    with pytest.raises(FileExistsError):
        run_probe_eval(probe_path=PROBE, adapter=stub, out_dir=tmp_path, run_name="once", model_id="m")
    bad = tmp_path / "bad_probe.json"
    bad.write_text('{"status":"DRAFT","probes":[]}', encoding="utf-8")
    with pytest.raises(ProbeEvalError):
        run_probe_eval(probe_path=bad, adapter=stub, out_dir=tmp_path, run_name="bad", model_id="m")

    class BadOut(DeterministicStubAdapter):
        adapter_id = "bad-out"
        def generate(self, *a, **k): return 123
    with pytest.raises(ProbeEvalError, match="非字符串"):
        run_probe_eval(probe_path=PROBE, adapter=BadOut(), out_dir=tmp_path, run_name="badout", model_id="m")


def test_verify_detects_tampered_raw_outputs(tmp_path):
    run_probe_eval(probe_path=PROBE, adapter=DeterministicStubAdapter(), out_dir=tmp_path,
                   run_name="tamper", model_id="m")
    d = tmp_path / "tamper"
    p = d / "raw_outputs.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")
    v = verify_probe_eval(d)
    assert v["ok"] is False and any("SHA256" in r for r in v["reasons"])

def test_protocol_metrics_record_tokens_latency_truncation_repetition_and_mixed(tmp_path):
    class MetricsAdapter(DeterministicStubAdapter):
        adapter_id = "metrics-test"
        def __init__(self): self.last_generation_info = None
        def generate(self, prompt, *, enable_thinking, do_sample, max_new_tokens):
            self.last_generation_info = {"generated_token_count": max_new_tokens, "truncated": True}
            return "这是 OntoMesh 重复重复重复重复的结果"

    rep = run_probe_eval(probe_path=PROBE, adapter=MetricsAdapter(), out_dir=tmp_path,
                         run_name="metrics", model_id="test:metrics")
    pm = rep["protocol_metrics"]
    assert pm["avg_output_tokens"] == 256.0
    assert pm["truncated_rate"] == 1.0
    assert pm["avg_latency_ms"] > 0 and pm["repetition_rate"] > 0 and pm["mixed_language_rate"] == 1.0
    for d in rep["per_dimension"].values():
        assert d["truncated_rate"] == 1.0 and d["avg_output_tokens"] == 256.0
        assert d["mixed_language_rate"] == 1.0 and "avg_latency_ms" in d
    rows = [__import__("json").loads(x) for x in (tmp_path / "metrics" / "raw_outputs.jsonl").read_text().splitlines()]
    assert all(r["output_tokens"] == 256 and r["truncated"] is True and r["latency_ms"] > 0 for r in rows)

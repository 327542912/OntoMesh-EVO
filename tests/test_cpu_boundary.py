"""CPU 低资源边界测量 v0.1 报告结构、四组覆盖与指标完整性。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "data/cpu_pilot/cpu-boundary-v0.1.json"


def test_boundary_report_covers_four_groups_and_metrics():
    d = json.loads(REPORT.read_text(encoding="utf-8"))
    for g in ("long_run", "seq_len", "batch_size", "model_scale"):
        assert d["groups"][g], g
        assert all(r["status"] == "OK" and r["exceptions"] == 0 for r in d["groups"][g])
    # 四组规定变量覆盖
    assert [r["seq_len"] for r in d["groups"]["seq_len"]] == [64, 128, 256, 512]
    assert [r["batch_size"] for r in d["groups"]["batch_size"]] == [1, 2, 4, 8]
    assert len(d["groups"]["long_run"]) == 2
    assert {r["params"] for r in d["groups"]["model_scale"]} >= {149184, 694400, 2028864}
    for rows in d["groups"].values():
        for r in rows:
            for k in ("total_training_tokens", "train_seconds", "pipeline_seconds_with_val_ckpt",
                      "train_tokens_per_second", "effective_tokens_per_second_with_val_ckpt",
                      "peak_rss_mb", "memory_safety_margin_mb", "other_process_mem_estimate_mb",
                      "p95_step_ms", "step_time_drift_first10_to_last10_pct", "rss_growth_sampled_mb"):
                assert k in r and r[k] is not None, (r["name"], k)
            assert r["effective_tokens_per_second_with_val_ckpt"] <= r["train_tokens_per_second"] + 1e-6
    ck = d["checkpoint_group"]
    assert ck["smoke_149k"]["params"] == 149184 and ck["small_694k"]["params"] == 694400
    assert all(t["resumed_step"] == 40 for v in ck.values() for t in v["trials"])
    assert ck["smoke_149k"]["checkpoint_size_mb"] > 0 and ck["small_694k"]["checkpoint_size_mb"] > ck["smoke_149k"]["checkpoint_size_mb"]
    assert (ROOT / "CPU低资源边界测量_v0.1.md").exists()

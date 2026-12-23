"""CPU 持续运行与真实数据验证准备：预注册三类能力探针、不混入 v0.1 结论。"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent


def test_capability_probes_preregistered_not_run():
    d = json.loads((ROOT / "data/param_learning_v0.1/capability-probes-prereg-v0.1.json").read_text(encoding="utf-8"))
    assert d["status"] == "PREREGISTERED_NOT_RUN"
    groups = {}
    for p in d["probes"]:
        groups.setdefault(p["group"], []).append(p)
    assert set(groups) == {"rewrite", "composition", "interference"}
    assert all(len(v) == 6 for v in groups.values())
    assert len({p["id"] for p in d["probes"]}) == 18
    assert d["reporting"]["separate_per_group"] and d["reporting"]["no_single_total_score"]
    assert d["reporting"]["status"] == "not_run_no_results"
    assert all("basis" in p and "expected" in p for p in d["probes"])
    assert any("不得出现在训练集" in v for v in d["planned_training"].values())


def test_continuity_real_data_and_frozen_config_reports():
    root = ROOT / "data/cpu_pilot"
    c = json.loads((root / "cpu-recommended-config-v0.1.json").read_text(encoding="utf-8"))
    assert c["status"] == "FROZEN"
    assert c["defaults"]["149k"]["batch_size"] == [4, 8] and c["defaults"]["149k"]["seq_len"] == [128, 256]
    assert c["defaults"]["694k"]["batch_size"] == [2, 4]
    s = json.loads((root / "continuity_v0.1/report.json").read_text(encoding="utf-8"))
    assert s["elapsed_seconds"] >= 600 and s["steps_completed"] > 40000 and s["exceptions"] == 0
    assert len(s["minute_log"]) == 9  # 9 个完整分钟日志 + 600s 终态汇总
    assert s["resume_check"]["ok"] is True and s["resume_check"]["checkpoint_step"] == 44000
    assert s["rss_last_minute_mb"] - s["rss_first_minute_mb"] < 20
    assert s["min_mem_available_mb"] > 2000
    assert s["checkpoint_dir_disk_mb"] < 50 and s["checkpoint_total_written_mb"] > 500
    assert all(m["exceptions"] == 0 for m in s["minute_log"])
    r = json.loads((root / "real-data-overhead-v0.1.json").read_text(encoding="utf-8"))
    assert r["dataset"]["splits"] == {"train": 64, "val": 8, "test": 9}
    assert r["dataset"]["sha256"] == "adbd957d26f0e1296c8c14ced49e98852ec5c603e3d39920b1e1b8d970e73b90"
    for k in ("data_prepare", "train", "validation_loss", "generation_eval", "checkpoint_save", "total_pipeline"):
        assert r["phase_seconds"][k] > 0
    assert r["training"]["effective_tokens_per_second_with_all_overhead"] < r["training"]["train_tokens_per_second"]
    assert r["validation"]["generated_samples"] == 8
    assert (ROOT / "CPU持续运行与真实数据验证_v0.1.md").exists()

"""M4.5 实验追踪元数据层测试（只使用临时库/临时 run 目录）。"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from memory.database import Database
from training.experiment_tracker import ExperimentError, ExperimentTracker

ROOT = Path(__file__).resolve().parent.parent


def _db(tmp_path: Path) -> Database:
    db = Database(tmp_path / "meta.db")
    db.init_schema()
    return db


def _run_dir(tmp_path: Path, *, status="completed", step=12, val_exact=0.2, test_exact=0.0) -> Path:
    rd = tmp_path / "run"
    (rd / "checkpoints").mkdir(parents=True)
    ckpt = rd / "checkpoints" / "latest.pt"
    ckpt.write_bytes(b"fake-checkpoint-bytes-for-metadata-test")
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    manifest = {
        "run_name": "unit_run_seed7", "status": status, "preset": "smoke", "steps_done": step,
        "n_params": 149184, "final_loss": 0.5, "elapsed_s": 1.25,
        "latest_checkpoint": "checkpoints/latest.pt", "latest_checkpoint_sha256": sha,
        "dataset": {"name": "unit", "dataset_file_sha256": "a" * 64},
        "model_config": {"d_model": 64, "n_layers": 2},
        "train_config": {"seed": 7, "steps": step, "batch_size": 4, "lr": 0.003},
        "resume_history": [],
    }
    (rd / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    report = {
        "checkpoint": str(ckpt), "step": step,
        "val": {"metrics": {"n": 5, "exact_match": val_exact, "non_empty_rate": 1.0}},
        "test": {"metrics": {"n": 4, "exact_match": test_exact, "non_empty_rate": 1.0}},
        "note": "unit",
    }
    (rd / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return rd


def _counts(db: Database) -> dict:
    with db.cursor() as conn:
        return {t: conn.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
                for t in ("model_versions", "model_version_events", "training_jobs",
                          "training_job_events", "evaluation_results")}


def test_import_run_registers_artifact_job_and_holdout(tmp_path):
    db = _db(tmp_path)
    rd = _run_dir(tmp_path)
    out = ExperimentTracker(db).import_run(rd / "run_manifest.json")
    assert out["artifact"]["kind"] == "CHECKPOINT"
    assert out["verification"]["ok"] is True
    assert out["job"]["status"] == "SUCCEEDED"
    assert out["job"]["metrics"]["val_exact_match"] == 0.2
    assert out["already_imported"] is False and out["already_registered"] is False
    # 仅有 holdout 评估，缺 regression，且指标不达门禁：不得通过
    assert out["evaluation"]["suite"] == "m41_holdout"
    assert out["evaluation"]["passed"] is False
    assert out["evaluation"]["metrics"]["test_exact_match"] == 0.0
    assert [e["event_type"] for e in out["job_events"]] == ["CREATED", "STARTED", "FINISHED"]
    with db.cursor() as conn:
        suites = [r["suite"] for r in conn.execute("SELECT suite FROM evaluation_results")]
    assert suites == ["m41_holdout"]
    listed = ExperimentTracker(db).list_experiments()
    assert len(listed) == 1 and listed[0]["run_name"] == "unit_run_seed7"


def test_import_run_idempotent_no_duplicate_rows(tmp_path):
    db = _db(tmp_path)
    rd = _run_dir(tmp_path)
    t = ExperimentTracker(db)
    first = t.import_run(rd / "run_manifest.json")
    c1 = _counts(db)
    second = t.import_run(rd / "run_manifest.json")
    assert second["job"]["id"] == first["job"]["id"]
    assert second["already_imported"] is True and second["already_registered"] is True
    assert second["evaluation"]["replayed"] is True
    assert _counts(db) == c1
    got = t.get_experiment(first["job"]["id"])
    assert got["verification"]["ok"] is True
    assert [e["event_type"] for e in got["events"]] == ["CREATED", "STARTED", "FINISHED"]


def test_import_rejects_bad_manifest_or_eval_without_writes(tmp_path):
    db = _db(tmp_path)
    rd = _run_dir(tmp_path)
    base = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
    t = ExperimentTracker(db)

    bad = dict(base, status="running")
    (rd / "run_manifest.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ExperimentError, match="completed"):
        t.import_run(rd / "run_manifest.json")

    bad = dict(base, latest_checkpoint_sha256="0" * 64)
    (rd / "run_manifest.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ExperimentError, match="SHA256"):
        t.import_run(rd / "run_manifest.json")

    (rd / "run_manifest.json").write_text(json.dumps(base), encoding="utf-8")
    rep = json.loads((rd / "eval_report.json").read_text(encoding="utf-8"))
    rep["step"] = 999
    (rd / "eval_report.json").write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(ExperimentError, match="step"):
        t.import_run(rd / "run_manifest.json")

    assert _counts(db) == {"model_versions": 0, "model_version_events": 0, "training_jobs": 0,
                           "training_job_events": 0, "evaluation_results": 0}


def test_import_resumes_from_queued_job_after_interruption(tmp_path, monkeypatch):
    db = _db(tmp_path)
    rd = _run_dir(tmp_path)
    t = ExperimentTracker(db)

    def boom(job_id, actor="trainer"):
        raise RuntimeError("simulated crash before start")

    monkeypatch.setattr(t.jobs, "start", boom)
    with pytest.raises(RuntimeError):
        t.import_run(rd / "run_manifest.json")
    c = _counts(db)
    assert c["training_jobs"] == 1 and c["evaluation_results"] == 1
    with db.cursor() as conn:
        job_row = conn.execute("SELECT status FROM training_jobs").fetchone()
        assert job_row["status"] == "QUEUED"
    monkeypatch.undo()

    out = t.import_run(rd / "run_manifest.json")
    assert out["job"]["status"] == "SUCCEEDED"
    assert [e["event_type"] for e in out["job_events"]] == ["CREATED", "STARTED", "FINISHED"]
    assert _counts(db)["training_jobs"] == 1 and _counts(db)["evaluation_results"] == 1


def test_cli_requires_existing_explicit_db_and_roundtrips(tmp_path):
    missing = tmp_path / "missing.db"
    rd = _run_dir(tmp_path)
    cmd = [sys.executable, str(ROOT / "scripts/m45_experiment_cli.py"), "--db", str(missing),
           "import-run", "--manifest", str(rd / "run_manifest.json")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 2 and "不存在" in r.stdout and not missing.exists()

    dbp = tmp_path / "meta.db"
    Database(dbp).init_schema()
    r = subprocess.run([sys.executable, str(ROOT / "scripts/m45_experiment_cli.py"), "--db", str(dbp),
                        "import-run", "--manifest", str(rd / "run_manifest.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(r.stdout)
    assert out["ok"] is True and out["job"]["status"] == "SUCCEEDED"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/m45_experiment_cli.py"), "--db", str(dbp),
                        "list"], capture_output=True, text=True)
    assert json.loads(r.stdout)["experiments"][0]["job_id"] == out["job"]["id"]
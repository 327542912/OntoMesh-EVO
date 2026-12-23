"""M4.5 训练实验追踪元数据层：导入既有 CPU run_manifest / eval_report 到统一登记表。

边界：
- 仅元数据导入：读取已存在的 run 目录/checkpoint/eval JSON，不启动训练、不加载模型、不改权重；
- 复用 `TrainingJobQueue`（training_jobs/training_job_events）、`ArtifactRegistry`（model_versions）
  与 `ModelRegistry`（evaluation_results/model_version_events），不新增 schema；
- 检查点内容 SHA256 必须与 manifest 一致；评估 JSON 必须与 step 对应；
- 导入的训练 SUCCEEDED 仅表示记录完成，不自动晋级；门禁仍由 ModelRegistry 人工主体独立决定。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from learning.job_queue import JobQueueError, TrainingJobQueue
from memory.database import Database
from memory.repository import utc_now
from training.model_artifacts import ArtifactError, ArtifactRegistry, ArtifactVerificationError
from training.registry import ModelRegistry


class ExperimentError(ValueError):
    """实验清单/评估报告不合法或导入状态冲突。"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise ExperimentError(f"{label} 不存在或不是文件: {path}")
    return path


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExperimentError(f"{label} 不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ExperimentError(f"{label} 顶层必须是对象")
    return data


def _validate_eval_report(report: dict[str, Any], *, expected_step: int, checkpoint_sha: str) -> dict[str, Any]:
    if report.get("step") != expected_step:
        raise ExperimentError(f"评估报告的 step={report.get('step')} 与运行 steps_done={expected_step} 不一致")
    for split in ("val", "test"):
        block = report.get(split)
        if not isinstance(block, dict) or not isinstance(block.get("metrics"), dict):
            raise ExperimentError(f"评估报告缺少 {split}.metrics")
        m = block["metrics"]
        for key in ("n", "exact_match", "non_empty_rate"):
            if key not in m:
                raise ExperimentError(f"评估报告 {split}.metrics 缺少 {key}")
    return {
        "val": report["val"]["metrics"], "test": report["test"]["metrics"],
        "note": str(report.get("note", "")), "checkpoint": str(report.get("checkpoint", "")),
        "step": expected_step,
    }


class ExperimentTracker:
    """把既有 run_manifest/eval_report 导入统一审计与制品治理元数据层。"""

    def __init__(self, db: Database):
        self.db = db
        self.models = ModelRegistry(db)
        self.artifacts = ArtifactRegistry(db)
        self.jobs = TrainingJobQueue(db)

    def import_run(self, manifest_path: Path | str, *, eval_report_path: Path | str | None = None,
                   actor: str = "user:qiu", role: str = "STUDENT", base_model: str = "tinygpt-smoke",
                   license: str = "internal-project") -> dict[str, Any]:
        mp = _require_file(Path(manifest_path), "run_manifest.json")
        manifest = _load_json(mp, "run_manifest")
        manifest_sha = _sha256_file(mp)
        if manifest.get("status") != "completed":
            raise ExperimentError("只允许导入 status=completed 的运行清单")
        run_name = manifest.get("run_name")
        if not isinstance(run_name, str) or not run_name.strip():
            raise ExperimentError("清单缺少 run_name")
        steps_done = manifest.get("steps_done")
        if isinstance(steps_done, bool) or not isinstance(steps_done, int) or steps_done < 0:
            raise ExperimentError("清单 steps_done 非法")
        rel_ckpt = manifest.get("latest_checkpoint")
        if not isinstance(rel_ckpt, str) or not rel_ckpt:
            raise ExperimentError("清单缺少 latest_checkpoint")
        ckpt_path = (mp.parent / rel_ckpt).resolve()
        _require_file(ckpt_path, "latest_checkpoint")
        manifest_ckpt_sha = manifest.get("latest_checkpoint_sha256")
        if not isinstance(manifest_ckpt_sha, str) or len(manifest_ckpt_sha) not in (64, 71):
            raise ExperimentError("清单 latest_checkpoint_sha256 非法")
        actual_sha = _sha256_file(ckpt_path)
        expected_hex = manifest_ckpt_sha[7:] if manifest_ckpt_sha.startswith("sha256:") else manifest_ckpt_sha
        if actual_sha != expected_hex:
            raise ExperimentError("checkpoint 实际 SHA256 与运行清单不一致")
        ds = manifest.get("dataset")
        if not isinstance(ds, dict) or not isinstance(ds.get("dataset_file_sha256"), str):
            raise ExperimentError("清单缺少 dataset.dataset_file_sha256")
        train_cfg = manifest.get("train_config")
        model_cfg = manifest.get("model_config")
        if not isinstance(train_cfg, dict) or not isinstance(model_cfg, dict):
            raise ExperimentError("清单缺少 train_config/model_config")

        # 可选评估报告：默认读取 run 目录下 eval_report.json
        report_data = None
        erp = Path(eval_report_path) if eval_report_path is not None else mp.parent / "eval_report.json"
        if erp.exists():
            report = _load_json(erp, "eval_report")
            report_data = _validate_eval_report(
                report, expected_step=steps_done, checkpoint_sha="sha256:" + actual_sha,
            )

        training_config = {
            "run_name": run_name, "preset": manifest.get("preset"),
            "model_config": model_cfg, "train_config": train_cfg,
            "steps_done": steps_done, "n_params": manifest.get("n_params"),
            "resume_history": manifest.get("resume_history", []),
        }
        # 注意：评估指标单独写入 evaluation_results，不混入制品清单，保证制品标识只由训练配置与权重内容决定
        try:
            art = self.artifacts.register_checkpoint(
                path=ckpt_path, name=f"{run_name} @ step-{steps_done}", role=role,
                base_model=base_model, license=license,
                dataset_sha256="sha256:" + ds["dataset_file_sha256"],
                training_config=training_config, metrics=None, actor=actor,
            )
        except (ArtifactError, ArtifactVerificationError) as exc:
            raise ExperimentError(f"检查点制品登记失败: {exc}") from exc
        model_id = art["model"]["id"]

        # 评估结果登记（仅 holdout；regression suite 仍需独立人工执行，不能伪造）
        eval_result = None
        if report_data is not None:
            existing_eval = self.models.latest_evaluations(model_id).get("m41_holdout")
            if existing_eval is None:
                holdout_metrics = {
                    "val_exact_match": report_data["val"].get("exact_match"),
                    "test_exact_match": report_data["test"].get("exact_match"),
                    "val_non_empty_rate": report_data["val"].get("non_empty_rate"),
                    "test_non_empty_rate": report_data["test"].get("non_empty_rate"),
                    "val_n": report_data["val"].get("n"), "test_n": report_data["test"].get("n"),
                    "source": "imported_eval_report",
                }
                eval_result = self.models.record_evaluation(
                    model_id, "m41_holdout", holdout_metrics, actor=actor,
                )
                eval_result = dict(eval_result, metrics=holdout_metrics, replayed=False)
            else:
                eval_result = {"id": existing_eval["id"], "model_version_id": model_id,
                               "suite": "m41_holdout", "passed": existing_eval["passed"],
                               "metrics": existing_eval["metrics"], "replayed": True}

        # 实验任务记录：幂等键 = 运行清单文件 SHA256；运行已结束，状态按 QUEUED→RUNNING→SUCCEEDED 补齐
        job_config = {"source": "run_manifest", "run_name": run_name, "manifest_sha256": manifest_sha,
                      "preset": manifest.get("preset"), "model_config": model_cfg,
                      "train_config": train_cfg, "steps_done": steps_done}
        idem = "manifest:" + manifest_sha
        enq = self.jobs.enqueue(
            model_version_id=model_id, config=job_config, authorized_by=actor,
            requested_by=actor, priority=50, timeout_seconds=0, idempotency_key=idem,
            actor="experiment_importer",
        )
        job = enq["job"]
        if job["status"] == "QUEUED":
            job = self.jobs.start(job["id"], actor=actor)
        if job["status"] == "RUNNING":
            metrics = {"final_loss": manifest.get("final_loss"), "elapsed_s": manifest.get("elapsed_s"),
                       "steps_done": steps_done}
            if report_data is not None:
                metrics["val_exact_match"] = report_data["val"].get("exact_match")
                metrics["test_exact_match"] = report_data["test"].get("exact_match")
            job = self.jobs.finish(job["id"], status="SUCCEEDED", metrics=metrics, actor=actor)
        elif job["status"] != "SUCCEEDED":
            raise ExperimentError(f"实验任务当前状态 {job['status']} 不允许导入完成记录")
        return {
            "run_name": run_name, "manifest_sha256": manifest_sha, "job": job,
            "model": art["model"], "artifact": art["artifact"],
            "verification": art["verification"],
            "already_registered": art["already_registered"],
            "already_imported": enq["action"] == "existing" and job["status"] == "SUCCEEDED",
            "evaluation": eval_result,
            "job_events": self.jobs.events(job["id"]),
        }

    def get_experiment(self, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        return {
            "job": job, "events": self.jobs.events(job_id),
            "artifact": self.artifacts.get_artifact(job["model_version_id"]),
            "verification": self.artifacts.verify_artifact(job["model_version_id"]),
        }

    def list_experiments(self) -> list[dict[str, Any]]:
        out = []
        for job in self.jobs.list_jobs():
            if str(job.get("idempotency_key", "")).startswith("manifest:"):
                out.append({
                    "job_id": job["id"], "model_version_id": job["model_version_id"],
                    "status": job["status"], "run_name": job["config"].get("run_name", ""),
                    "metrics": job["metrics"], "created_at": job["created_at"],
                    "finished_at": job["finished_at"],
                })
        return out
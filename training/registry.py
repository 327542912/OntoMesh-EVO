"""M4.1 模型版本登记、评估门禁、晋级与回滚（CPU 元数据层）。

纪律：
- 单看 loss 下降不构成晋级理由：必须同时有 holdout 与 regression 两套评估均 passed；
- 晋级不删除旧版本：旧 ACTIVE 同角色版本降为 ROLLED_BACK，随时可回滚；
- 所有状态变化写 model_version_events 审计；
- 当前 smoke 模型必然过不了门禁（exact_match 0），这是预期行为，不是 bug。
"""
from __future__ import annotations

import json
from typing import Any

from memory.database import Database
from memory.repository import utc_now

ROLES = ("BASE", "STUDENT", "ONTOMESH_STUDENT", "TEACHER_EVAL_ONLY")
REQUIRED_SUITES = ("m41_holdout", "m41_regression")
# 多指标门槛（预注册；针对 M4.1 极小样本管线，阈值故意保守）
POLICY = {
    "min_val_exact_match": 0.20,
    "min_test_exact_match": 0.20,
    "min_val_non_empty_rate": 1.0,
    "min_test_non_empty_rate": 1.0,
}


def evaluate_gate(metrics: dict[str, Any], policy: dict[str, float] | None = None) -> tuple[bool, list[str]]:
    p = policy or POLICY
    failures: list[str] = []
    for key, min_key in (("val_exact_match", "min_val_exact_match"),
                         ("test_exact_match", "min_test_exact_match"),
                         ("val_non_empty_rate", "min_val_non_empty_rate"),
                         ("test_non_empty_rate", "min_test_non_empty_rate")):
        val = metrics.get(key)
        if val is None:
            failures.append(f"缺少指标 {key}")
        elif float(val) < p[min_key]:
            failures.append(f"{key}={val} < {p[min_key]}")
    return (not failures), failures


def _reject_self_governance(actor: str, action: str) -> None:
    a = (actor or "").strip().lower()
    if a in {"model", "teacher", "auto", ""} or a.startswith("model:") or a.startswith("teacher:") or a.startswith("auto:"):
        raise ValueError(f"{action} 必须由人工/授权控制器执行，{actor!r} 不得自行覆盖模型状态")


class ModelRegistry:
    def __init__(self, db: Database):
        self.db = db

    def _event(self, conn, model_id: str, event_type: str, actor: str, detail: str = "") -> None:
        conn.execute("INSERT INTO model_version_events (model_version_id, event_type, actor, detail, created_at) VALUES (?,?,?,?,?)",
                     (model_id, event_type, actor, detail[:1000], utc_now()))

    @staticmethod
    def _row(r) -> dict[str, Any]:
        return {"id": r["id"], "name": r["name"], "role": r["role"], "base_model": r["base_model"],
                "path": r["path"], "license": r["license"], "metrics": json.loads(r["metrics"]),
                "status": r["status"], "created_at": r["created_at"]}

    def get(self, model_id: str) -> dict[str, Any] | None:
        with self.db.cursor() as conn:
            r = conn.execute("SELECT * FROM model_versions WHERE id=?", (model_id,)).fetchone()
        return self._row(r) if r else None

    def list_models(self, role: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM model_versions WHERE 1=1", []
        if role:
            sql += " AND role=?"; params.append(role)
        if status:
            sql += " AND status=?"; params.append(status)
        sql += " ORDER BY created_at, id"
        with self.db.cursor() as conn:
            return [self._row(r) for r in conn.execute(sql, params).fetchall()]

    def register(self, *, model_id: str, name: str, role: str, base_model: str = "",
                 path: str = "", license: str = "", metrics: dict[str, Any] | None = None,
                 actor: str = "user") -> dict[str, Any]:
        if role not in ROLES:
            raise ValueError(f"未知角色 {role!r}（可选 {ROLES}）")
        if self.get(model_id) is not None:
            raise ValueError(f"模型版本已存在，禁止覆盖: {model_id}")
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO model_versions (id, name, role, base_model, path, license, metrics, status, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (model_id, name, role, base_model, path, license,
                 json.dumps(metrics or {}, ensure_ascii=False), "REGISTERED", utc_now()))
            self._event(conn, model_id, "REGISTERED", actor, f"role={role} path={path}")
        return self.get(model_id)

    def record_job(self, *, job_id: str, model_version_id: str, config: dict[str, Any],
                   status: str = "RUNNING", metrics: dict[str, Any] | None = None,
                   actor: str = "trainer") -> dict[str, Any]:
        if self.get(model_version_id) is None:
            raise KeyError(f"模型版本不存在: {model_version_id}")
        now = utc_now()
        finished = now if status in ("SUCCEEDED", "FAILED") else ""
        with self.db.transaction() as conn:
            conn.execute("INSERT INTO training_jobs (id, model_version_id, config, status, metrics, created_at, finished_at)"
                         " VALUES (?,?,?,?,?,?,?)",
                         (job_id, model_version_id, json.dumps(config, ensure_ascii=False), status,
                          json.dumps(metrics or {}, ensure_ascii=False), now, finished))
            if finished:
                self._event(conn, model_version_id, "JOB_FINISHED", actor, f"{job_id}:{status}")
        return {"id": job_id, "model_version_id": model_version_id, "status": status}

    def record_evaluation(self, model_version_id: str, suite: str, metrics: dict[str, Any],
                          actor: str = "evaluator", passed: bool | None = None) -> dict[str, Any]:
        if self.get(model_version_id) is None:
            raise KeyError(f"模型版本不存在: {model_version_id}")
        reasons: list[str] = []
        if suite == "m41_holdout":
            gate_ok, reasons = evaluate_gate(metrics)
            passed_bool = gate_ok if passed is None else bool(passed)
        else:
            passed_bool = bool(metrics.get("passed")) if passed is None else bool(passed)
            if not passed_bool:
                reasons = ["regression suite 未通过"]
        with self.db.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO evaluation_results (model_version_id, suite, metrics, passed, created_at) VALUES (?,?,?,?,?)",
                (model_version_id, suite, json.dumps(metrics, ensure_ascii=False), int(passed_bool), utc_now()))
            eid = cur.lastrowid
            self._event(conn, model_version_id, "EVALUATED", actor,
                        f"{suite} passed={passed_bool} " + ("; ".join(reasons)))
        return {"id": eid, "model_version_id": model_version_id, "suite": suite, "passed": passed_bool, "reasons": reasons}

    def latest_evaluations(self, model_version_id: str) -> dict[str, dict[str, Any]]:
        out = {}
        with self.db.cursor() as conn:
            for suite in REQUIRED_SUITES:
                r = conn.execute("SELECT * FROM evaluation_results WHERE model_version_id=? AND suite=? ORDER BY id DESC LIMIT 1",
                                 (model_version_id, suite)).fetchone()
                if r:
                    out[suite] = {"id": r["id"], "passed": bool(r["passed"]), "metrics": json.loads(r["metrics"]),
                                  "created_at": r["created_at"]}
        return out

    def _check_passed(self, model_version_id: str) -> None:
        evals = self.latest_evaluations(model_version_id)
        missing = [s for s in REQUIRED_SUITES if s not in evals]
        failed = [s for s in REQUIRED_SUITES if s in evals and not evals[s]["passed"]]
        if missing or failed:
            raise ValueError(f"模型 {model_version_id} 评估门禁未通过：缺少={missing} 未通过={failed}；不得晋级/回滚使用")

    def promote(self, model_version_id: str, actor: str = "user", note: str = "") -> dict[str, Any]:
        _reject_self_governance(actor, "promote")
        m = self.get(model_version_id)
        if m is None:
            raise KeyError(f"模型版本不存在: {model_version_id}")
        if m["role"] not in ("STUDENT", "ONTOMESH_STUDENT"):
            raise ValueError("只有 STUDENT / ONTOMESH_STUDENT 可晋级为 ACTIVE")
        if m["status"] == "ACTIVE":
            raise ValueError("该版本已是 ACTIVE")
        self._check_passed(model_version_id)
        with self.db.transaction() as conn:
            prev = conn.execute("SELECT id FROM model_versions WHERE role=? AND status='ACTIVE' AND id<>?",
                                (m["role"], model_version_id)).fetchall()
            for r in prev:
                conn.execute("UPDATE model_versions SET status='ROLLED_BACK' WHERE id=?", (r["id"],))
                self._event(conn, r["id"], "ROLLED_BACK", actor, f"被 {model_version_id} 取代；{note}")
            conn.execute("UPDATE model_versions SET status='ACTIVE' WHERE id=?", (model_version_id,))
            self._event(conn, model_version_id, "PROMOTED", actor, note)
        return self.get(model_version_id)

    def rollback(self, target_model_id: str, actor: str = "user", note: str = "") -> dict[str, Any]:
        _reject_self_governance(actor, "rollback")
        target = self.get(target_model_id)
        if target is None:
            raise KeyError(f"模型版本不存在: {target_model_id}")
        if target["status"] == "ACTIVE":
            raise ValueError("目标版本已是 ACTIVE，无需回滚")
        if target["role"] not in ("STUDENT", "ONTOMESH_STUDENT"):
            raise ValueError("只有 STUDENT / ONTOMESH_STUDENT 支持回滚")
        self._check_passed(target_model_id)
        with self.db.transaction() as conn:
            cur = conn.execute("SELECT id FROM model_versions WHERE role=? AND status='ACTIVE'",
                               (target["role"],)).fetchall()
            for r in cur:
                conn.execute("UPDATE model_versions SET status='ROLLED_BACK' WHERE id=?", (r["id"],))
                self._event(conn, r["id"], "ROLLED_BACK", actor, f"回滚到 {target_model_id}；{note}")
            conn.execute("UPDATE model_versions SET status='ACTIVE' WHERE id=?", (target_model_id,))
            self._event(conn, target_model_id, "ROLLED_BACK_TO", actor, note)
        return self.get(target_model_id)

    def events(self, model_version_id: str) -> list[dict[str, Any]]:
        with self.db.cursor() as conn:
            rows = conn.execute("SELECT * FROM model_version_events WHERE model_version_id=? ORDER BY id",
                                (model_version_id,)).fetchall()
        return [{"id": r["id"], "model_version_id": r["model_version_id"], "event_type": r["event_type"],
                 "actor": r["actor"], "detail": r["detail"], "created_at": r["created_at"]} for r in rows]
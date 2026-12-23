"""M4 v0.3 训练任务队列治理（CPU 元数据层，不启动训练）。

状态：QUEUED → RUNNING → SUCCEEDED / FAILED；QUEUED ↔ BLOCKED_RESOURCE；任意非终态 → CANCELLED；RUNNING 超时 → TIMED_OUT。
治理规则：
- enqueue 必须带外部授权主体 authorized_by，模型/Teacher 不能给自己授权训练；
- 幂等：同 idempotency_key 返回同一任务，不重复排队；配置冲突则拒绝；
- 取消/重试/超时/完成全部写 training_job_events 审计；
- 训练 SUCCEEDED 不等于模型晋级：晋级由 ModelRegistry 独立门禁与授权主体决定。
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from memory.database import Database
from memory.repository import utc_now

STATUSES = ("QUEUED", "BLOCKED_RESOURCE", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT")
TERMINAL = ("SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT")
_FORBIDDEN_ACTORS = {"model", "teacher", "auto", ""}


def _forbidden(actor: str) -> bool:
    a = (actor or "").strip().lower()
    return a in _FORBIDDEN_ACTORS or a.startswith("model:") or a.startswith("teacher:") or a.startswith("auto:")


def _parse_iso(s: str) -> datetime:
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class JobQueueError(ValueError):
    pass


class TrainingJobQueue:
    def __init__(self, db: Database):
        self.db = db

    def _event(self, conn, job_id: str, event_type: str, actor: str, detail: str = "") -> None:
        conn.execute("INSERT INTO training_job_events (job_id, event_type, actor, detail, created_at) VALUES (?,?,?,?,?)",
                     (job_id, event_type, actor, detail[:1000], utc_now()))

    @staticmethod
    def _row(r) -> dict[str, Any]:
        return {
            "id": r["id"], "model_version_id": r["model_version_id"], "config": json.loads(r["config"]),
            "status": r["status"], "metrics": json.loads(r["metrics"]), "priority": int(r["priority"]),
            "timeout_seconds": int(r["timeout_seconds"]), "attempts": int(r["attempts"]),
            "blocked_reason": r["blocked_reason"] or "", "error": r["error"] or "",
            "requested_by": r["requested_by"] or "", "authorized_by": r["authorized_by"] or "",
            "idempotency_key": r["idempotency_key"] or "", "created_at": r["created_at"],
            "updated_at": r["updated_at"] or r["created_at"], "finished_at": r["finished_at"],
            "cancelled_at": r["cancelled_at"] or "",
        }

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self.db.cursor() as conn:
            r = conn.execute("SELECT * FROM training_jobs WHERE id=?", (job_id,)).fetchone()
        return self._row(r) if r else None

    def enqueue(self, *, model_version_id: str, config: dict[str, Any], authorized_by: str = "user",
                requested_by: str = "scheduler", priority: int = 50, timeout_seconds: int = 0,
                idempotency_key: str = "", blocked_reason: str = "", actor: str = "job_queue") -> dict[str, Any]:
        if _forbidden(authorized_by):
            raise JobQueueError("authorized_by 必须是外部人工/授权控制器，模型/Teacher 不能给自己授权训练")
        if timeout_seconds < 0:
            raise JobQueueError("timeout_seconds 不能为负")
        with self.db.cursor() as conn:
            if conn.execute("SELECT 1 FROM model_versions WHERE id=?", (model_version_id,)).fetchone() is None:
                raise KeyError(f"模型版本不存在: {model_version_id}")
            existing = None
            if idempotency_key:
                existing = conn.execute("SELECT * FROM training_jobs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
        if existing is not None:
            row = self._row(existing)
            if row["model_version_id"] != model_version_id or row["config"] != config:
                raise JobQueueError(f"幂等键 {idempotency_key!r} 已存在但模型或配置不同，拒绝覆盖")
            return {"job": row, "action": "existing"}
        job_id = "job_" + (hashlib.sha256(idempotency_key.encode()).hexdigest()[:12] if idempotency_key else uuid.uuid4().hex[:12])
        now = utc_now()
        status = "BLOCKED_RESOURCE" if blocked_reason else "QUEUED"
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO training_jobs (id, model_version_id, config, status, metrics, created_at, finished_at,"
                " priority, timeout_seconds, attempts, updated_at, blocked_reason, error, requested_by, authorized_by,"
                " idempotency_key, cancelled_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (job_id, model_version_id, json.dumps(config, ensure_ascii=False), status, "{}", now, "",
                 int(priority), int(timeout_seconds), 0, now, blocked_reason, "", requested_by, authorized_by,
                 idempotency_key, ""))
            self._event(conn, job_id, "CREATED", actor, f"authorized_by={authorized_by} priority={priority}")
            if blocked_reason:
                self._event(conn, job_id, "BLOCKED", actor, blocked_reason)
            r = conn.execute("SELECT * FROM training_jobs WHERE id=?", (job_id,)).fetchone()
        return {"job": self._row(r), "action": "created"}

    def _transition(self, job_id: str, allowed_from: tuple[str, ...], new_status: str, actor: str,
                    updates: dict[str, Any], event_type: str, detail: str = "") -> dict[str, Any]:
        with self.db.transaction() as conn:
            r = conn.execute("SELECT * FROM training_jobs WHERE id=?", (job_id,)).fetchone()
            if r is None:
                raise KeyError(f"训练任务不存在: {job_id}")
            if r["status"] not in allowed_from:
                raise JobQueueError(f"任务 {job_id} 当前状态 {r['status']} 不允许转为 {new_status}")
            now = utc_now()
            sets = ["status=?", "updated_at=?"] + [f"{k}=?" for k in updates]
            vals = [new_status, now] + list(updates.values()) + [job_id]
            conn.execute(f"UPDATE training_jobs SET {', '.join(sets)} WHERE id=?", vals)
            self._event(conn, job_id, event_type, actor, detail)
            out = conn.execute("SELECT * FROM training_jobs WHERE id=?", (job_id,)).fetchone()
        return self._row(out)

    def mark_blocked(self, job_id: str, reason: str, actor: str = "scheduler") -> dict[str, Any]:
        if not reason.strip():
            raise JobQueueError("blocked reason 不能为空")
        return self._transition(job_id, ("QUEUED",), "BLOCKED_RESOURCE", actor,
                                {"blocked_reason": reason}, "BLOCKED", reason)

    def release(self, job_id: str, actor: str = "scheduler") -> dict[str, Any]:
        return self._transition(job_id, ("BLOCKED_RESOURCE",), "QUEUED", actor,
                                {"blocked_reason": ""}, "RELEASED", "resource ready")

    def start(self, job_id: str, actor: str = "trainer") -> dict[str, Any]:
        if _forbidden(actor):
            raise JobQueueError("模型/Teacher 不能自行启动训练任务")
        job = self.get(job_id)
        if job is None:
            raise KeyError(f"训练任务不存在: {job_id}")
        return self._transition(job_id, ("QUEUED",), "RUNNING", actor,
                                {"attempts": job["attempts"] + 1}, "STARTED", f"attempt={job['attempts'] + 1}")

    def finish(self, job_id: str, *, status: str, metrics: dict[str, Any] | None = None,
               error: str = "", actor: str = "trainer") -> dict[str, Any]:
        if status not in ("SUCCEEDED", "FAILED"):
            raise JobQueueError("finish 只能到 SUCCEEDED 或 FAILED")
        return self._transition(job_id, ("RUNNING",), status, actor,
                                {"metrics": json.dumps(metrics or {}, ensure_ascii=False), "error": error,
                                 "finished_at": utc_now()}, "FINISHED", f"{status} {error}"[:500])

    def cancel(self, job_id: str, actor: str = "user", note: str = "") -> dict[str, Any]:
        now = utc_now()
        return self._transition(job_id, ("QUEUED", "BLOCKED_RESOURCE", "RUNNING"), "CANCELLED", actor,
                                {"finished_at": now, "cancelled_at": now}, "CANCELLED", note)

    def retry(self, job_id: str, actor: str = "user", note: str = "") -> dict[str, Any]:
        return self._transition(job_id, ("FAILED", "TIMED_OUT", "CANCELLED"), "QUEUED", actor,
                                {"metrics": "{}", "error": "", "finished_at": "", "cancelled_at": "",
                                 "blocked_reason": ""}, "RETRIED", note)

    def check_timeouts(self, now_iso: str | None = None, actor: str = "timeout_monitor") -> list[dict[str, Any]]:
        now = _parse_iso(now_iso) if now_iso else datetime.now(timezone.utc)
        timed = []
        for job in self.list_jobs("RUNNING"):
            if job["timeout_seconds"] <= 0:
                continue
            elapsed = (now - _parse_iso(job["updated_at"])).total_seconds()
            if elapsed > job["timeout_seconds"]:
                timed.append(self._transition(job["id"], ("RUNNING",), "TIMED_OUT", actor,
                                              {"error": f"timeout > {job['timeout_seconds']}s", "finished_at": utc_now()},
                                              "TIMED_OUT", f"elapsed={elapsed:.1f}s > {job['timeout_seconds']}s"))
        return timed

    def next_runnable(self) -> dict[str, Any] | None:
        with self.db.cursor() as conn:
            r = conn.execute("SELECT * FROM training_jobs WHERE status='QUEUED' ORDER BY priority DESC, created_at, id LIMIT 1").fetchone()
        return self._row(r) if r else None

    def list_jobs(self, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM training_jobs", []
        if status:
            if status not in STATUSES:
                raise JobQueueError(f"未知任务状态: {status}")
            sql += " WHERE status=?"; params.append(status)
        sql += " ORDER BY priority DESC, created_at, id"
        with self.db.cursor() as conn:
            return [self._row(r) for r in conn.execute(sql, params).fetchall()]

    def events(self, job_id: str) -> list[dict[str, Any]]:
        with self.db.cursor() as conn:
            rows = conn.execute("SELECT * FROM training_job_events WHERE job_id=? ORDER BY id", (job_id,)).fetchall()
        return [{"id": r["id"], "job_id": r["job_id"], "event_type": r["event_type"], "actor": r["actor"],
                 "detail": r["detail"], "created_at": r["created_at"]} for r in rows]

    def summary(self) -> dict[str, Any]:
        with self.db.cursor() as conn:
            by_status = {r[0]: int(r[1]) for r in conn.execute("SELECT status, COUNT(*) FROM training_jobs GROUP BY status").fetchall()}
        return {"total": sum(by_status.values()), "by_status": by_status}

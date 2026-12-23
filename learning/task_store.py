"""M4 学习任务持久化（SQLite 表 learning_tasks / learning_task_events）。

状态机：QUEUED → IN_PROGRESS → WAITING_HUMAN → DONE / REJECTED；同一 fingerprint 幂等：
- 不存在 → CREATED；
- 已存在于非终态 → 原样返回（不重复排队）；
- 已 DONE/REJECTED 但缺口仍被检测到 → 重新排队（REOPENED，保留事件历史）。
任何真实知识变更都不由任务自动执行：任务结果先进入 WAITING_HUMAN，由人工 resolve。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from memory.database import Database
from memory.repository import utc_now

TASK_STATUSES = ("QUEUED", "IN_PROGRESS", "WAITING_HUMAN", "DONE", "REJECTED", "CANCELLED")
TERMINAL = ("DONE", "REJECTED", "CANCELLED")


def task_fingerprint(gap_type: str, target_type: str, target_ids: list[str], discriminator: str = "") -> str:
    raw = "|".join([gap_type, target_type, *sorted(target_ids), discriminator])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class TaskStore:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _row(r) -> dict[str, Any]:
        return {
            "id": r["id"], "gap_type": r["gap_type"], "task_type": r["task_type"],
            "target_type": r["target_type"], "target_ids": json.loads(r["target_ids"]),
            "title": r["title"], "description": r["description"], "priority": int(r["priority"]),
            "status": r["status"], "payload": json.loads(r["payload"]), "fingerprint": r["fingerprint"],
            "created_at": r["created_at"], "updated_at": r["updated_at"],
            "claimed_at": r["claimed_at"], "finished_at": r["finished_at"], "result": json.loads(r["result"]),
        }

    def _event(self, conn, task_id: str, event_type: str, actor: str, detail: str = "") -> None:
        conn.execute(
            "INSERT INTO learning_task_events (task_id, event_type, actor, detail, created_at) VALUES (?,?,?,?,?)",
            (task_id, event_type, actor, detail, utc_now()),
        )

    def enqueue(self, *, gap_type: str, task_type: str, target_type: str, target_ids: list[str],
                title: str, description: str = "", priority: int = 50, payload: dict[str, Any] | None = None,
                actor: str = "gap_detector") -> tuple[dict[str, Any], str]:
        """幂等入队。返回 (task, action)，action ∈ created / reopened / existing。"""
        fp = task_fingerprint(gap_type, target_type, target_ids, str((payload or {}).get("discriminator", "")))
        tid = "lt_" + fp[:12]
        now = utc_now()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM learning_tasks WHERE fingerprint=?", (fp,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO learning_tasks (id, gap_type, task_type, target_type, target_ids, title, description,"
                    " priority, status, payload, fingerprint, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (tid, gap_type, task_type, target_type, json.dumps(target_ids, ensure_ascii=False), title,
                     description, priority, "QUEUED", json.dumps(payload or {}, ensure_ascii=False), fp, now, now),
                )
                self._event(conn, tid, "CREATED", actor, gap_type)
                action = "created"
            elif row["status"] in TERMINAL:
                conn.execute(
                    "UPDATE learning_tasks SET status='QUEUED', updated_at=?, finished_at='', result='{}' WHERE id=?",
                    (now, row["id"]),
                )
                self._event(conn, row["id"], "REOPENED", actor, f"gap still present; previous={row['status']}")
                action = "reopened"
            else:
                return self._row(row), "existing"
            row = conn.execute("SELECT * FROM learning_tasks WHERE id=?", (tid,)).fetchone()
            return self._row(row), action

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self.db.cursor() as conn:
            row = conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone()
        return self._row(row) if row else None

    def list_tasks(self, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM learning_tasks", []
        if status:
            if status not in TASK_STATUSES:
                raise ValueError(f"未知任务状态: {status}")
            sql += " WHERE status=?"
            params.append(status)
        sql += " ORDER BY priority DESC, created_at, id"
        with self.db.cursor() as conn:
            return [self._row(r) for r in conn.execute(sql, params).fetchall()]

    def next_queued(self) -> dict[str, Any] | None:
        with self.db.cursor() as conn:
            row = conn.execute(
                "SELECT * FROM learning_tasks WHERE status='QUEUED' ORDER BY priority DESC, created_at, id LIMIT 1"
            ).fetchone()
        return self._row(row) if row else None

    def claim(self, task_id: str, actor: str = "scheduler") -> dict[str, Any]:
        now = utc_now()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"任务不存在: {task_id}")
            if row["status"] != "QUEUED":
                raise ValueError(f"只有 QUEUED 任务可领取，当前状态 {row['status']}")
            conn.execute("UPDATE learning_tasks SET status='IN_PROGRESS', claimed_at=?, updated_at=? WHERE id=?",
                         (now, now, task_id))
            self._event(conn, task_id, "CLAIMED", actor)
            return self._row(conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone())

    def submit_result(self, task_id: str, result: dict[str, Any], actor: str = "executor") -> dict[str, Any]:
        """执行结果只进入 WAITING_HUMAN，绝不自动改动知识库/数据集。"""
        now = utc_now()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"任务不存在: {task_id}")
            if row["status"] != "IN_PROGRESS":
                raise ValueError(f"只有 IN_PROGRESS 任务可提交结果，当前状态 {row['status']}")
            conn.execute("UPDATE learning_tasks SET status='WAITING_HUMAN', result=?, updated_at=? WHERE id=?",
                         (json.dumps(result, ensure_ascii=False), now, task_id))
            self._event(conn, task_id, "RESULT_SUBMITTED", actor, str(result.get("summary", ""))[:200])
            return self._row(conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone())

    def resolve(self, task_id: str, decision: str, note: str = "", actor: str = "user") -> dict[str, Any]:
        """人工裁决 WAITING_HUMAN 任务：decision ∈ {DONE, REJECTED}。"""
        if decision not in TERMINAL:
            raise ValueError(f"decision 只能是 {TERMINAL}")
        now = utc_now()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"任务不存在: {task_id}")
            if row["status"] != "WAITING_HUMAN":
                raise ValueError(f"只有 WAITING_HUMAN 任务可裁决，当前状态 {row['status']}")
            conn.execute("UPDATE learning_tasks SET status=?, finished_at=?, updated_at=? WHERE id=?",
                         (decision, now, now, task_id))
            self._event(conn, task_id, "RESOLVED", actor, f"{decision}: {note}"[:500])
            return self._row(conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone())

    def cancel(self, task_id: str, note: str = "", actor: str = "user") -> dict[str, Any]:
        """取消非终态任务（人工/调度器显式操作），保留事件历史。"""
        now = utc_now()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"任务不存在: {task_id}")
            if row["status"] in TERMINAL:
                raise ValueError(f"终态任务不可取消，当前状态 {row['status']}")
            conn.execute("UPDATE learning_tasks SET status='CANCELLED', finished_at=?, updated_at=? WHERE id=?",
                         (now, now, task_id))
            self._event(conn, task_id, "CANCELLED", actor, note[:500])
            return self._row(conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone())

    def retry(self, task_id: str, note: str = "", actor: str = "user") -> dict[str, Any]:
        """重试 REJECTED/CANCELLED 任务：回到 QUEUED，清空领取与结果，保留事件历史。"""
        now = utc_now()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"任务不存在: {task_id}")
            if row["status"] not in ("REJECTED", "CANCELLED"):
                raise ValueError(f"只有 REJECTED/CANCELLED 可重试，当前状态 {row['status']}")
            conn.execute("UPDATE learning_tasks SET status='QUEUED', claimed_at='', finished_at='', result='{}',"
                         " updated_at=? WHERE id=?", (now, task_id))
            self._event(conn, task_id, "RETRIED", actor, note[:500])
            return self._row(conn.execute("SELECT * FROM learning_tasks WHERE id=?", (task_id,)).fetchone())

    def events(self, task_id: str) -> list[dict[str, Any]]:
        with self.db.cursor() as conn:
            rows = conn.execute("SELECT * FROM learning_task_events WHERE task_id=? ORDER BY id", (task_id,)).fetchall()
        return [{"id": r["id"], "task_id": r["task_id"], "event_type": r["event_type"], "actor": r["actor"],
                 "detail": r["detail"], "created_at": r["created_at"]} for r in rows]

    def summary(self) -> dict[str, Any]:
        with self.db.cursor() as conn:
            by_status = {r[0]: int(r[1]) for r in conn.execute(
                "SELECT status, COUNT(*) FROM learning_tasks GROUP BY status").fetchall()}
            by_gap = {r[0]: int(r[1]) for r in conn.execute(
                "SELECT gap_type, COUNT(*) FROM learning_tasks GROUP BY gap_type").fetchall()}
        return {"total": sum(by_status.values()), "by_status": by_status, "by_gap_type": by_gap}
"""M4 v0.3 Teacher 数据审核包（CPU / SQLite，不加载模型）。

硬边界：
- Teacher/模型输出默认只进入审核库，绝不直接进入正式训练集；
- 必须经过独立验证器验证 + 人工（user）批准，状态到 APPROVED 才可导出为训练候选；
- 生产者（teacher/model）、验证器、批准者角色分离：模型/教师不能自验证或自批准；
- 所有动作写 teacher_review_events 审计，不修改知识库/数据集。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from memory.database import Database
from memory.repository import utc_now

STATUSES = ("RECEIVED", "VERIFIED", "VERIFY_FAILED", "WAITING_HUMAN", "APPROVED", "REJECTED", "REVOKED")
_FORBIDDEN_APPROVERS = {"model", "teacher", "auto", "system", ""}
_UNCLEAR_LICENSES = {"", "unknown", "none", "unclear", "tbd"}


def _is_forbidden_actor(actor: str) -> bool:
    a = (actor or "").strip().lower()
    return a in _FORBIDDEN_APPROVERS or a.startswith("model:") or a.startswith("teacher:") or a.startswith("auto:")


class TeacherReviewError(ValueError):
    pass


class TeacherReviewStore:
    def __init__(self, db: Database):
        self.db = db

    def _event(self, conn, item_id: str, event_type: str, actor: str, detail: str = "") -> None:
        conn.execute("INSERT INTO teacher_review_events (item_id, event_type, actor, detail, created_at) VALUES (?,?,?,?,?)",
                     (item_id, event_type, actor, detail[:1000], utc_now()))

    @staticmethod
    def _row(r) -> dict[str, Any]:
        return {
            "id": r["id"], "producer": r["producer"], "model_repo": r["model_repo"],
            "model_revision": r["model_revision"], "prompt": r["prompt"], "raw_response": r["raw_response"],
            "source_type": r["source_type"], "source_ref": r["source_ref"], "license": r["license"],
            "sample_type": r["sample_type"], "verification_records": json.loads(r["verification_records"]),
            "failure_reasons": json.loads(r["failure_reasons"]), "status": r["status"],
            "approved_by": r["approved_by"], "approval_note": r["approval_note"],
            "created_at": r["created_at"], "updated_at": r["updated_at"], "approved_at": r["approved_at"],
        }

    def get(self, item_id: str) -> dict[str, Any] | None:
        with self.db.cursor() as conn:
            r = conn.execute("SELECT * FROM teacher_review_items WHERE id=?", (item_id,)).fetchone()
        return self._row(r) if r else None

    def create_item(self, *, prompt: str, raw_response: str, producer: str, model_repo: str = "",
                    model_revision: str = "", source_ref: str = "", license: str = "",
                    sample_type: str = "", source_type: str = "TEACHER_OUTPUT") -> dict[str, Any]:
        if not prompt.strip() or not raw_response.strip():
            raise TeacherReviewError("prompt 与 raw_response 不能为空")
        if not producer.strip():
            raise TeacherReviewError("producer 不能为空")
        if not license.strip():
            raise TeacherReviewError("license 不能为空（未记录许可证的模型输出不得进入审核）")
        raw = json.dumps([producer, model_repo, model_revision, prompt, raw_response, source_ref, sample_type], ensure_ascii=False)
        item_id = "tr_" + hashlib.sha256(raw.encode()).hexdigest()[:12]
        now = utc_now()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM teacher_review_items WHERE id=?", (item_id,)).fetchone()
            if row is not None:
                return self._row(row)  # 幂等：同内容同来源复用，不重复建
            conn.execute(
                "INSERT INTO teacher_review_items (id, producer, model_repo, model_revision, prompt, raw_response,"
                " source_type, source_ref, license, sample_type, status, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (item_id, producer, model_repo, model_revision, prompt, raw_response, source_type, source_ref,
                 license, sample_type, "RECEIVED", now, now))
            self._event(conn, item_id, "CREATED", producer, f"source_ref={source_ref} license={license}")
            row = conn.execute("SELECT * FROM teacher_review_items WHERE id=?", (item_id,)).fetchone()
        return self._row(row)

    def record_verification(self, item_id: str, *, verifier: str, checks: dict[str, Any],
                            passed: bool, failure_reason: str = "") -> dict[str, Any]:
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"审核条目不存在: {item_id}")
        if _is_forbidden_actor(verifier):
            raise TeacherReviewError("验证器必须是独立人工/程序主体，不能是 model/teacher/auto")
        if verifier == item["producer"]:
            raise TeacherReviewError("生产者不能验证自己的输出")
        if not checks:
            raise TeacherReviewError("验证记录不能为空（需要可追溯的检查项）")
        if item["status"] != "RECEIVED":
            raise TeacherReviewError(f"只有 RECEIVED 可验证，当前状态 {item['status']}")
        rec = {"verifier": verifier, "checks": checks, "passed": bool(passed),
               "failure_reason": failure_reason, "at": utc_now()}
        reasons = list(item["failure_reasons"])
        if failure_reason:
            reasons.append(failure_reason)
        new_status = "VERIFIED" if passed else "VERIFY_FAILED"
        with self.db.transaction() as conn:
            conn.execute("UPDATE teacher_review_items SET verification_records=?, failure_reasons=?, status=?, updated_at=? WHERE id=?",
                         (json.dumps([rec], ensure_ascii=False), json.dumps(reasons, ensure_ascii=False),
                          new_status, utc_now(), item_id))
            self._event(conn, item_id, "VERIFIED" if passed else "VERIFY_FAILED", verifier,
                        json.dumps(checks, ensure_ascii=False)[:500])
        return self.get(item_id)

    def submit_for_review(self, item_id: str, actor: str = "verifier") -> dict[str, Any]:
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"审核条目不存在: {item_id}")
        if item["status"] != "VERIFIED":
            raise TeacherReviewError(f"只有独立验证通过的 VERIFIED 条目可提交人工审批，当前状态 {item['status']}")
        with self.db.transaction() as conn:
            conn.execute("UPDATE teacher_review_items SET status='WAITING_HUMAN', updated_at=? WHERE id=?", (utc_now(), item_id))
            self._event(conn, item_id, "SUBMITTED", actor, "waiting_human")
        return self.get(item_id)

    def review_packet(self, item_id: str) -> dict[str, Any]:
        """只读审核包：原始回答、来源、许可证、验证记录、失败原因、人工审批状态。"""
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"审核条目不存在: {item_id}")
        verified = any(r.get("passed") for r in item["verification_records"])
        return {
            "packet_version": "v0.1", "generated_at": utc_now(), "mutations_applied": False,
            "item": item, "raw_response": item["raw_response"], "source": {
                "source_type": item["source_type"], "source_ref": item["source_ref"],
                "model_repo": item["model_repo"], "model_revision": item["model_revision"],
                "license": item["license"],
            },
            "verification_records": item["verification_records"],
            "failure_reasons": item["failure_reasons"],
            "approval": {"status": item["status"], "approved_by": item["approved_by"],
                         "approved_at": item["approved_at"], "note": item["approval_note"]},
            "eligible_for_training": item["status"] == "APPROVED" and verified and not _is_forbidden_actor(item["approved_by"]),
            "safety": "模型/Teacher 输出未完成独立验证与人工批准前，不得进入正式训练集。",
        }

    def approve(self, item_id: str, *, reviewer: str = "user", note: str = "") -> dict[str, Any]:
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"审核条目不存在: {item_id}")
        if _is_forbidden_actor(reviewer):
            raise TeacherReviewError("批准者必须是人工/授权主体，不能是 model/teacher/auto")
        if reviewer == item["producer"] or any(reviewer == r.get("verifier") for r in item["verification_records"]):
            raise TeacherReviewError("批准者不能与生产者或验证器为同一主体（角色分离）")
        if item["status"] != "WAITING_HUMAN":
            raise TeacherReviewError(f"只有 WAITING_HUMAN 条目可批准，当前状态 {item['status']}")
        if not any(r.get("passed") for r in item["verification_records"]):
            raise TeacherReviewError("没有独立验证通过的记录，不得批准进入训练候选")
        now = utc_now()
        with self.db.transaction() as conn:
            conn.execute("UPDATE teacher_review_items SET status='APPROVED', approved_by=?, approval_note=?, approved_at=?, updated_at=? WHERE id=?",
                         (reviewer, note[:500], now, now, item_id))
            self._event(conn, item_id, "APPROVED", reviewer, note[:500])
        return self.get(item_id)

    def reject(self, item_id: str, *, reviewer: str = "user", note: str = "") -> dict[str, Any]:
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"审核条目不存在: {item_id}")
        if _is_forbidden_actor(reviewer):
            raise TeacherReviewError("驳回者必须是人工/授权主体，不能是 model/teacher/auto")
        if item["status"] in ("APPROVED", "REJECTED"):
            raise TeacherReviewError(f"条目已是终态 {item['status']}，不可重复裁决")
        with self.db.transaction() as conn:
            conn.execute("UPDATE teacher_review_items SET status='REJECTED', approval_note=?, updated_at=? WHERE id=?",
                         (note[:500], utc_now(), item_id))
            self._event(conn, item_id, "REJECTED", reviewer, note[:500])
        return self.get(item_id)

    def list_items(self, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM teacher_review_items", []
        if status:
            if status not in STATUSES:
                raise TeacherReviewError(f"未知状态: {status}")
            sql += " WHERE status=?"; params.append(status)
        sql += " ORDER BY created_at, id"
        with self.db.cursor() as conn:
            return [self._row(r) for r in conn.execute(sql, params).fetchall()]

    def approved_training_candidates(self) -> list[dict[str, Any]]:
        """只有 APPROVED + 独立验证通过 + 人工批准 的条目可被正式训练数据管线消费。"""
        out = []
        for item in self.list_items("APPROVED"):
            verified = any(r.get("passed") for r in item["verification_records"])
            if verified and not _is_forbidden_actor(item["approved_by"]):
                out.append({"id": item["id"], "sample_type": item["sample_type"], "prompt": item["prompt"],
                            "raw_response": item["raw_response"], "source_type": item["source_type"],
                            "source_ref": item["source_ref"], "license": item["license"],
                            "verification_records": item["verification_records"],
                            "approved_by": item["approved_by"], "approved_at": item["approved_at"]})
        return out

    def revoke(self, item_id: str, *, actor: str = "user", reason: str = "") -> dict[str, Any]:
        """撤销已批准条目（许可证/验证记录失效）：后续导入必须重新检查并拒绝。"""
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"审核条目不存在: {item_id}")
        if _is_forbidden_actor(actor):
            raise TeacherReviewError("撤销者必须是人工/授权主体")
        if item["status"] != "APPROVED":
            raise TeacherReviewError(f"只有 APPROVED 可撤销，当前状态 {item['status']}")
        with self.db.transaction() as conn:
            conn.execute("UPDATE teacher_review_items SET status='REVOKED', approval_note=?, updated_at=? WHERE id=?",
                         (reason[:500], utc_now(), item_id))
            self._event(conn, item_id, "REVOKED", actor, reason[:500])
        return self.get(item_id)

    def is_importable(self, item_id: str) -> tuple[bool, list[str]]:
        """导入前重新检查准入：不信任历史 APPROVED 状态。"""
        item = self.get(item_id)
        if item is None:
            return False, ["item_not_found"]
        reasons: list[str] = []
        if item["status"] != "APPROVED":
            reasons.append(f"status_not_approved:{item['status']}")
        if (item["license"] or "").strip().lower() in _UNCLEAR_LICENSES:
            reasons.append("license_unclear")
        if not any(r.get("passed") is True and r.get("checks") for r in item["verification_records"]):
            reasons.append("missing_independent_verification")
        if _is_forbidden_actor(item["approved_by"]):
            reasons.append("approved_by_not_human")
        if not (item["prompt"] or "").strip() or not (item["raw_response"] or "").strip():
            reasons.append("empty_prompt_or_response")
        return (not reasons), reasons

    def events(self, item_id: str) -> list[dict[str, Any]]:
        with self.db.cursor() as conn:
            rows = conn.execute("SELECT * FROM teacher_review_events WHERE item_id=? ORDER BY id", (item_id,)).fetchall()
        return [{"id": r["id"], "item_id": r["item_id"], "event_type": r["event_type"], "actor": r["actor"],
                 "detail": r["detail"], "created_at": r["created_at"]} for r in rows]

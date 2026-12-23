"""M5-C/M6 门禁决策不可逆审计账本：append-only、哈希链、状态由事件派生。

状态：PENDING_BLIND_RATING → BLIND_RATING_COMPLETE → GATE_RULE_2_EVALUATED → RETAIN / REJECT。
- 旧事件不覆盖/不删除；任何自动化/模型不得把前两种状态自动转成 RETAIN/REJECT。
- 账本只记录审计事实，不自动晋级、不修改模型/知识状态。
"""
from __future__ import annotations
import fcntl, hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVENT_FORMAT = "ontomesh-gate-audit-event/1"
GENESIS = "0" * 64
TERMINAL = ("RETAIN", "REJECT")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_ts(value: str, field: str = "timestamp") -> str:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception as exc:
        raise ValueError(f"{field} 非 ISO8601: {value!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field} 必须带时区")
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _event_hash(event: dict[str, Any]) -> str:
    body = {k: v for k, v in event.items() if k not in ("event_hash", "event_id")}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _head_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".head.json")


def _write_head(path: Path, events: list[dict[str, Any]]) -> None:
    hp = _head_path(path)
    doc = {"format": "ontomesh-gate-audit-head/1", "n_events": len(events),
           "last_hash": events[-1]["event_hash"] if events else GENESIS,
           "ledger_sha256": _sha256_file(path) if path.exists() else None,
           "updated_at_utc": _now_utc()}
    tmp = hp.with_suffix(hp.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(hp)


def verify_gate_ledger(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    events = _read_events(p)
    prev = GENESIS
    seen_ids: set[str] = set()
    for i, ev in enumerate(events):
        if ev.get("format") != EVENT_FORMAT:
            return {"ok": False, "bad_index": i, "reason": "bad_format"}
        if ev.get("seq") != i + 1:
            return {"ok": False, "bad_index": i, "reason": "seq_mismatch"}
        if ev.get("prev_hash") != prev:
            return {"ok": False, "bad_index": i, "reason": "prev_hash_mismatch"}
        h = _event_hash(ev)
        if ev.get("event_hash") != h:
            return {"ok": False, "bad_index": i, "reason": "event_hash_mismatch"}
        eid = f"gae_{h[:16]}"
        if ev.get("event_id") != eid:
            return {"ok": False, "bad_index": i, "reason": "event_id_mismatch"}
        if eid in seen_ids:
            return {"ok": False, "bad_index": i, "reason": "duplicate_event_id"}
        seen_ids.add(eid)
        prev = h
    anchor_ok = True
    anchor_reason = None
    hp = _head_path(p)
    if hp.exists():
        hd = json.loads(hp.read_text(encoding="utf-8"))
        an = int(hd.get("n_events", 0))
        if len(events) < an:
            anchor_ok = False; anchor_reason = "LEDGER_TRUNCATED_VS_HEAD"
        elif an > 0 and events[an - 1]["event_hash"] != hd.get("last_hash"):
            anchor_ok = False; anchor_reason = "HEAD_LAST_HASH_MISMATCH"
        elif an == 0 and hd.get("last_hash") != GENESIS:
            anchor_ok = False; anchor_reason = "HEAD_GENESIS_MISMATCH"
    return {"ok": anchor_ok, "n_events": len(events), "last_hash": prev if events else None,
            "manifest_file_sha256": _sha256_file(p) if p.exists() else None,
            "anchor_ok": anchor_ok, "anchor_reason": anchor_reason,
            "bad_index": None if anchor_ok else len(events), "reason": anchor_reason}


def derive_gate_state(events: list[dict[str, Any]]) -> str:
    state = "PENDING_BLIND_RATING"
    for ev in events:
        et = ev.get("event_type")
        if et == "BLIND_RATING_SUBMITTED" and state == "PENDING_BLIND_RATING":
            state = "BLIND_RATING_COMPLETE"
        elif et == "GATE_RULE_2_EVALUATED" and state in ("BLIND_RATING_COMPLETE", "GATE_RULE_2_EVALUATED"):
            state = "GATE_RULE_2_EVALUATED"
        elif et == "HUMAN_DECISION_RECORDED":
            decision = (ev.get("payload") or {}).get("decision")
            if decision in TERMINAL:
                state = decision
    return state


def append_gate_event(*, ledger_path: Path | str, event_type: str, actor: str, payload: dict[str, Any],
                      timestamp: str | None = None, authorized_approvers: list[str] | None = None) -> dict[str, Any]:
    p = Path(ledger_path); p.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("actor 不能为空")
    actor = actor.strip(); payload = dict(payload or {})
    ts = _validate_ts(timestamp) if timestamp else _now_utc()
    lock_path = p.with_suffix(p.suffix + ".lock")
    with open(lock_path, "a+") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            events = _read_events(p)
            v = verify_gate_ledger(p)
            if not v["ok"]:
                raise ValueError(f"账本哈希链损坏，拒绝追加: {v}")
            state = derive_gate_state(events)
            if state in TERMINAL:
                raise ValueError(f"门禁已进入终态 {state}，历史决定不可覆盖/不可追加状态变更")
            if event_type == "BLIND_RATING_SUBMITTED":
                if state != "PENDING_BLIND_RATING":
                    raise ValueError("当前状态不允许提交首份盲评")
                for k in ("reviewer_id", "reviewer_key_id", "reviewer_registry_sha256", "ratings_sha256", "pack_sha256", "reviewed_at_utc"):
                    if not payload.get(k):
                        raise ValueError(f"BLIND_RATING_SUBMITTED 缺字段 {k}")
            elif event_type == "BLIND_RATINGS_COMPARED":
                if state != "BLIND_RATING_COMPLETE":
                    raise ValueError("需先提交盲评再记录比较")
            elif event_type == "DISAGREEMENT_ADJUDICATED":
                if state != "BLIND_RATING_COMPLETE":
                    raise ValueError("需在盲评完成阶段裁决分歧")
            elif event_type == "GATE_RULE_2_EVALUATED":
                if state != "BLIND_RATING_COMPLETE":
                    raise ValueError("需盲评完成且分歧已裁决后才能执行门禁规则2")
                last_cmp = [e for e in events if e["event_type"] == "BLIND_RATINGS_COMPARED"]
                if last_cmp and (last_cmp[-1].get("payload") or {}).get("requires_adjudication"):
                    adj = [e for e in events if e["event_type"] == "DISAGREEMENT_ADJUDICATED" and e["seq"] > last_cmp[-1]["seq"]]
                    if not adj:
                        raise ValueError("双评审存在分歧但尚未裁决，不得执行门禁规则2")
                if not isinstance(payload.get("gate_rule_2_overall_passed"), bool):
                    raise ValueError("GATE_RULE_2_EVALUATED 必须包含 bool gate_rule_2_overall_passed")
                if not payload.get("score_sha256"):
                    raise ValueError("GATE_RULE_2_EVALUATED 必须包含 score_sha256")
                if not payload.get("ratings_sha256"):
                    raise ValueError("GATE_RULE_2_EVALUATED 必须绑定 ratings_sha256")
                subs = [e for e in events if e["event_type"] == "BLIND_RATING_SUBMITTED"]
                if not subs or subs[-1]["payload"].get("ratings_sha256") != payload.get("ratings_sha256"):
                    raise ValueError("GATE_RULE_2_EVALUATED 的评分文件哈希与已提交评分不一致（拒绝旧/替换评分）")
                for k in ("reviewer_key_id", "reviewer_registry_sha256"):
                    if not payload.get(k) or payload.get(k) != subs[-1]["payload"].get(k):
                        raise ValueError(f"GATE_RULE_2_EVALUATED 缺少或错配签名验证依据 {k}（必须与已提交评分一致）")
            elif event_type == "HUMAN_DECISION_RECORDED":
                decision = payload.get("decision")
                if decision not in ("RETAIN", "REJECT"):
                    raise ValueError("decision 仅支持 RETAIN/REJECT")
                if not actor.startswith("user:") or actor.lower().startswith(("model", "teacher", "auto")):
                    raise ValueError("人工决定必须由 user:<id> 提交")
                if authorized_approvers is None:
                    raise ValueError("HUMAN_DECISION_RECORDED 必须提供授权审批人清单（不能默认任何人可审批/提前终止）")
                if actor not in set(authorized_approvers):
                    raise ValueError(f"approver {actor} 不在授权审批人清单中")
                if decision == "RETAIN":
                    if state != "GATE_RULE_2_EVALUATED":
                        raise ValueError("RETAIN 前必须完成 GATE_RULE_2_EVALUATED")
                    last_eval = [e for e in events if e["event_type"] == "GATE_RULE_2_EVALUATED"][-1]
                    if not (last_eval.get("payload") or {}).get("gate_rule_2_overall_passed"):
                        raise ValueError("规则2未通过，不允许 RETAIN")
                for k in ("cycle_id", "adapter_model_id", "decision_sha256"):
                    if not payload.get(k):
                        raise ValueError(f"HUMAN_DECISION_RECORDED 缺字段 {k}")
            else:
                raise ValueError(f"未知事件类型: {event_type}")
            prev_hash = events[-1]["event_hash"] if events else GENESIS
            ev = {"format": EVENT_FORMAT, "seq": len(events) + 1, "event_type": event_type,
                  "actor": actor, "timestamp_utc": ts, "payload": payload, "prev_hash": prev_hash}
            h = _event_hash(ev); ev["event_hash"] = h; ev["event_id"] = f"gae_{h[:16]}"
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush(); os.fsync(f.fileno())
            _write_head(p, events + [ev])
            return {"ok": True, "event": ev, "state": derive_gate_state(events + [ev])}
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def authorized_approvers_from_file(path: Path | str) -> list[str]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    vals = doc.get("authorized_principals")
    if not isinstance(vals, list) or not all(isinstance(x, str) and x.startswith("user:") for x in vals) or not vals:
        raise ValueError("授权审批人清单必须为非空 user:<id> 列表")
    return sorted(set(vals))


def write_ledger_anchor(ledger_path: Path | str, anchor_path: Path | str, *, timestamp: str | None = None) -> dict[str, Any]:
    """生成外部锚定快照（n_events / last_hash / ledger_file_sha256 / 锚定时间）。"""
    p = Path(ledger_path); v = verify_gate_ledger(p)
    if not v["ok"]:
        raise ValueError(f"账本校验失败，拒绝锚定: {v}")
    ts = _validate_ts(timestamp) if timestamp else _now_utc()
    anchor = {"format": "ontomesh-gate-audit-anchor/1", "n_events": v["n_events"],
              "last_hash": v["last_hash"] if v["last_hash"] is not None else GENESIS,
              "ledger_file_sha256": v["manifest_file_sha256"] if v["manifest_file_sha256"] is not None else _sha256_file(p) if p.exists() else hashlib.sha256(b"").hexdigest(),
              "anchored_at_utc": ts}
    ap = Path(anchor_path); ap.parent.mkdir(parents=True, exist_ok=True)
    ap.write_text(json.dumps(anchor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return anchor


def verify_against_anchor(ledger_path: Path | str, anchor_path: Path | str) -> dict[str, Any]:
    p = Path(ledger_path); a = json.loads(Path(anchor_path).read_text(encoding="utf-8"))
    events = _read_events(p); n = int(a.get("n_events", -1))
    if n < 0 or len(events) < n:
        return {"ok": False, "reason": "TRUNCATED_VS_EXTERNAL_ANCHOR"}
    if n > 0 and events[n - 1]["event_hash"] != a.get("last_hash"):
        return {"ok": False, "reason": "ANCHOR_LAST_HASH_MISMATCH"}
    if n == 0 and a.get("last_hash") != GENESIS:
        return {"ok": False, "reason": "ANCHOR_GENESIS_MISMATCH"}
    return {"ok": True, "n_events": len(events), "anchored_n": n}

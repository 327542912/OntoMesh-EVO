"""M6 学习周期证据包：输入/训练/评估/安全/决策/后续状态 六段证据清单（只读归档，不自动审批）。

- 只记录证据文件路径、SHA256、大小与缺失状态；不生成评分/审批，不修改模型或知识库。
- 缺少任何一段证据时状态为 INCOMPLETE_EVIDENCE，不得称完整周期。
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any

SECTIONS = ("input", "training", "evaluation", "safety", "decision", "next_state")
_OPTIONAL_SECTIONS = ("decision", "next_state")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))



def _has_symlink_component(p: Path) -> bool:
    try:
        if p.is_symlink():
            return True
        cur = p.absolute()
        while str(cur) not in ("/", ""):
            if cur.is_symlink():
                return True
            cur = cur.parent
        return p.resolve() != p.absolute()
    except OSError:
        return True


def _check_allowed(p: Path, allowed_roots: list[Path] | None) -> Path:
    if _has_symlink_component(p):
        raise ValueError(f"拒绝符号链接路径: {p}")
    ap = p.absolute()
    if allowed_roots is not None:
        ok = False
        for r in allowed_roots:
            try:
                ap.resolve(strict=False).relative_to(Path(r).resolve())
                ok = True; break
            except Exception:
                pass
        if not ok:
            raise ValueError(f"证据路径越界（不在允许根目录）: {p}")
    return ap


def _stable_read(p: Path) -> tuple[bytes, str, int]:
    """稳定读取：stat 前后一致、字节长度=stat 大小、二次读取哈希一致；最多重试 3 次。"""
    last_err = None
    for _ in range(3):
        b0 = p.stat(); data = p.read_bytes(); b1 = p.stat()
        if b0.st_size != b1.st_size or b0.st_mtime_ns != b1.st_mtime_ns or len(data) != b1.st_size:
            last_err = "FILE_CHANGED_DURING_READ"; continue
        data2 = p.read_bytes(); b2 = p.stat()
        if b1.st_size != b2.st_size or b1.st_mtime_ns != b2.st_mtime_ns or len(data2) != b2.st_size or hashlib.sha256(data2).hexdigest() != hashlib.sha256(data).hexdigest():
            last_err = "FILE_CHANGED_DURING_READ"; continue
        return data, hashlib.sha256(data).hexdigest(), len(data)
    raise RuntimeError(last_err or "FILE_UNSTABLE")


def build_cycle_evidence_package(*, cycle_record: Path | str, gate_report: Path | str, out_path: Path | str,
                                 evidence_paths: dict[str, list[str]] | None = None,
                                 allowed_roots: list[str] | None = None) -> dict[str, Any]:
    roots = [Path(x) for x in allowed_roots] if allowed_roots is not None else None
    cr = Path(cycle_record); gr = Path(gate_report)
    _check_allowed(cr, roots); _check_allowed(gr, roots)
    if not cr.is_file() or not gr.is_file():
        raise FileNotFoundError("cycle_record 或 gate_report 不存在")
    record = json.loads(cr.read_text(encoding="utf-8"))
    gate = json.loads(gr.read_text(encoding="utf-8"))
    evidence_paths = evidence_paths or {}
    sections: dict[str, Any] = {}
    missing = []
    for sec in SECTIONS:
        paths = [str(cr)] if sec == "input" else []
        paths += list(evidence_paths.get(sec, []))
        if sec == "safety":
            paths = [str(gr)] + paths
        entries = []
        for raw in paths:
            p = Path(raw)
            try:
                p = _check_allowed(p, roots)
            except ValueError as exc:
                entries.append({"path": str(p), "status": "INVALID", "reason": str(exc)})
                continue
            if p.is_dir():
                # 目录证据按文件逐个登记
                for f in sorted(x for x in p.rglob("*") if x.is_file()):
                    try:
                        _check_allowed(f, roots)
                        _, h, sz = _stable_read(f)
                    except Exception as exc:
                        entries.append({"path": str(f), "status": "INVALID", "reason": str(exc)})
                        continue
                    entries.append({"path": str(f), "status": "PRESENT", "sha256": h, "size": sz})
                continue
            if not p.exists():
                # 区分从未创建（父目录也不存在）与缺失
                st = "NOT_YET_CREATED" if not p.parent.exists() else "MISSING"
                entries.append({"path": str(p), "status": st})
                continue
            if not p.is_file():
                entries.append({"path": str(p), "status": "INVALID", "reason": "NOT_REGULAR_FILE"})
                continue
            try:
                _, h, sz = _stable_read(p)
            except Exception as exc:
                entries.append({"path": str(p), "status": "INVALID", "reason": str(exc)})
                continue
            entries.append({"path": str(p), "status": "PRESENT", "sha256": h, "size": sz})
        present = [e for e in entries if e.get("status") == "PRESENT"]
        if not present:
            missing.append(sec)
        sections[sec] = {"status": "PRESENT" if present else "MISSING", "entries": entries}

    # 决策证据是否存在：以 decision 段实际文件为准；未审批不得伪造
    human_decision_present = sections["decision"]["status"] == "PRESENT"
    status = "INCOMPLETE_EVIDENCE" if missing else "COMPLETE_EVIDENCE_PACK"
    body = {
        "format": "ontomesh-cycle-evidence-package/1",
        "cycle_id": record.get("cycle_id"),
        "base_model_id": record.get("base_model_id"),
        "adapter_model_id": record.get("adapter_model_id"),
        "cycle_record_sha256": _sha256_file(cr),
        "gate_report_sha256": _sha256_file(gr),
        "gate_status": gate.get("status"),
        "human_decision_present": human_decision_present,
        "sections": sections,
        "missing_sections": missing,
        "status": status,
        "auto_promotion": False,
        "note": "证据包只归档可核验哈希；缺失段不补造，不自动晋级/审批/合并知识。",
    }
    pkg_sha = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
    body["package_sha256"] = f"sha256:{pkg_sha}"
    body["evidence_id"] = f"evd_{pkg_sha[:16]}"
    p = Path(out_path)
    if p.exists():
        raise FileExistsError(f"证据包已存在，拒绝覆盖: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return body


def verify_cycle_evidence_package(manifest_path: Path | str) -> dict[str, Any]:
    mp = Path(manifest_path)
    m = json.loads(mp.read_text(encoding="utf-8"))
    bad = []
    for sec in SECTIONS:
        for e in m.get("sections", {}).get(sec, {}).get("entries", []):
            if "sha256" not in e:
                continue
            p = Path(e["path"])
            try:
                if not p.is_file() or _has_symlink_component(p):
                    bad.append({"section": sec, "path": e["path"]}); continue
                _, h, sz = _stable_read(p)
                if h != e["sha256"] or ("size" in e and sz != e["size"]):
                    bad.append({"section": sec, "path": e["path"]})
            except Exception:
                bad.append({"section": sec, "path": e["path"]})
    # 校验清单自身规范内容哈希（依赖文件哈希之外再绑 manifests 自身）
    body = {k: v for k, v in m.items() if k not in ("package_sha256", "evidence_id")}
    expected = "sha256:" + hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
    self_ok = m.get("package_sha256") == expected
    return {"ok": (not bad) and self_ok, "bad_entries": bad, "self_hash_ok": self_ok,
            "manifest_file_sha256": _sha256_file(mp), "package_sha256": m.get("package_sha256"),
            "evidence_id": m.get("evidence_id"), "status": m.get("status")}

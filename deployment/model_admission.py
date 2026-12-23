"""M8.2 固定基线模型准入边界。

只有独立部署验收后由授权人显式登记的生产基线才可被推理网关加载；
实验 adapter（如 step32 LoRA）绝不因存在于仓库而自动可用。
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json

REGISTRY_FORMAT = "ontomesh-production-model-registry/1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_aware_utc(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("时间字段不能为空")
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        raise ValueError("时间必须带时区")
    return dt.astimezone(timezone.utc)


def load_production_registry(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"生产模型登记表不存在: {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("format") != REGISTRY_FORMAT:
        raise ValueError("生产模型登记表 format 不匹配")
    am = doc.get("approved_models")
    if not isinstance(am, dict):
        raise ValueError("approved_models 必须为对象")
    return doc


def select_default_model_id(registry_path: Path | str) -> str:
    """选择默认生产模型：优先 default_production=true 的已批准模型，否则字典序第一个。"""
    doc = load_production_registry(registry_path)
    approved = doc.get("approved_models") or {}
    for mid, entry in approved.items():
        if isinstance(entry, dict) and entry.get("default_production") is True and entry.get("status") == "APPROVED":
            return mid
    return sorted(approved)[0] if approved else ""


def evaluate_model_admission(registry_path: Path | str, requested_model_id: str,
                             *, base_dir: Path | str | None = None) -> dict[str, Any]:
    """返回准入判定；不加载模型、不修改登记表。"""
    if not isinstance(requested_model_id, str) or not requested_model_id.strip():
        return {"admitted": False, "code": "MODEL_ID_REQUIRED", "message": "必须显式指定 model_id"}
    doc = load_production_registry(registry_path)
    approved = doc["approved_models"]
    if not approved:
        return {"admitted": False, "code": "NO_PRODUCTION_MODEL_SELECTED",
                "message": "生产模型尚未选定；实验模型（含 step32）不得自动接入",
                "requested_model_id": requested_model_id}
    if requested_model_id not in approved:
        return {"admitted": False, "code": "MODEL_NOT_APPROVED",
                "message": "该模型未列入生产准入清单",
                "requested_model_id": requested_model_id}
    entry = approved[requested_model_id]
    if not isinstance(entry, dict):
        return {"admitted": False, "code": "INVALID_ENTRY", "message": "准入记录必须为对象"}
    if entry.get("status") != "APPROVED":
        return {"admitted": False, "code": "MODEL_NOT_APPROVED", "message": f"status={entry.get('status')!r}"}
    if entry.get("promotion_state") == "NOT_PROMOTED" or entry.get("adapter_id"):
        return {"admitted": False, "code": "EXPERIMENT_ADAPTER_FORBIDDEN",
                "message": "实验 adapter / NOT_PROMOTED 模型不得作为生产基线"}
    approval = entry.get("approval") or {}
    approver = str(approval.get("approved_by", "")).strip()
    if not approver.startswith("user:"):
        return {"admitted": False, "code": "APPROVAL_NOT_AUTHORIZED",
                "message": "必须由授权 user: 主体显式批准"}
    try:
        _parse_aware_utc(approval.get("approved_at"))
    except Exception as exc:
        return {"admitted": False, "code": "INVALID_APPROVAL_TIME", "message": str(exc)}
    weights_rel = entry.get("weights_path")
    weights_sha = str(entry.get("weights_sha256", ""))
    if not isinstance(weights_rel, str) or not weights_rel or not SHA256_RE.fullmatch(weights_sha):
        return {"admitted": False, "code": "INVALID_WEIGHTS_BINDING",
                "message": "必须绑定本地模型权重文件路径与 SHA256"}
    root = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
    wp = (root / weights_rel).resolve()
    try:
        wp.relative_to(root)
    except ValueError:
        return {"admitted": False, "code": "WEIGHTS_PATH_ESCAPE", "message": "权重路径越界"}
    if not wp.is_file():
        return {"admitted": False, "code": "WEIGHTS_FILE_MISSING", "message": "权重文件不存在"}
    actual = _sha256_file(wp)
    if actual != weights_sha:
        return {"admitted": False, "code": "WEIGHTS_HASH_MISMATCH",
                "message": "权重文件 SHA256 与登记不一致"}
    model_rel = entry.get("model_path") or str(Path(weights_rel).parent)
    mp = (root / model_rel).resolve()
    try:
        mp.relative_to(root)
    except ValueError:
        return {"admitted": False, "code": "MODEL_PATH_ESCAPE", "message": "模型目录越界"}
    if not mp.is_dir():
        return {"admitted": False, "code": "MODEL_DIR_MISSING", "message": "模型目录不存在"}
    adapter_kind = entry.get("adapter_kind")
    if not adapter_kind:
        adapter_kind = "llamacpp" if wp.suffix.lower() == ".gguf" else "hf"
    inference = entry.get("inference") if isinstance(entry.get("inference"), dict) else {}
    return {"admitted": True, "code": "ADMITTED", "requested_model_id": requested_model_id,
            "weights_path": str(wp), "weights_sha256": actual, "model_path": str(mp),
            "adapter_kind": adapter_kind, "inference": inference,
            "approved_by": approver, "registry_sha256": _sha256_file(Path(registry_path))}

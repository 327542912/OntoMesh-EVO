"""M4.5 CPU 侧 Checkpoint / LoRA Adapter 版本登记、校验与回滚元数据层。

边界：
- 只做元数据层：读取/哈希已有权重文件或 LoRA 目录，不加载模型、不推理、不训练、不改变权重；
- 复用既有 ``model_versions`` / ``model_version_events`` / ``training_jobs`` 表与 ``ModelRegistry``，
  不新增 schema，不改变 M4 冻结的登记/评估门禁/晋级/回滚语义；
- 制品身份基于内容摘要 + 规范清单哈希；同一制品重复登记幂等，禁止覆盖已有版本；
- 回滚前必须验证制品内容完整性，且仍需通过既有评估门禁与人工授权主体。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from memory.database import Database
from training.registry import ModelRegistry, ROLES

ARTIFACT_SCHEMA = 1
KINDS = ("CHECKPOINT", "LORA_ADAPTER")
_ID_PREFIX = {"CHECKPOINT": "ckpt_", "LORA_ADAPTER": "lora_"}


class ArtifactError(ValueError):
    """制品登记或校验失败。"""


class ArtifactVerificationError(ArtifactError):
    """制品完整性校验失败。"""


def _canonical_json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"无法规范序列化: {exc}") from exc


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _require_sha256(value: Any, field: str, *, allow_empty: bool = False) -> str:
    if value == "" and allow_empty:
        return ""
    if not isinstance(value, str) or not value.startswith("sha256:") or len(value) != 71:
        raise ArtifactError(f"{field} 必须是 sha256:<64hex>")
    try:
        int(value[7:], 16)
    except ValueError as exc:
        raise ArtifactError(f"{field} 必须是 sha256:<64hex>") from exc
    return value


def digest_artifact_path(path: Path | str) -> dict[str, Any]:
    """计算文件或目录的内容摘要（目录按相对路径排序的 Merkle 列表摘要）。"""
    p = Path(path)
    if not p.exists():
        raise ArtifactError(f"制品路径不存在: {p}")
    if p.is_file():
        return {"entry_type": "file", "content_sha256": _sha256_file(p),
                "size_bytes": p.stat().st_size, "file_count": 1}
    if p.is_dir():
        files = sorted([f for f in p.rglob("*") if f.is_file()], key=lambda f: f.relative_to(p).as_posix())
        if not files:
            raise ArtifactError(f"制品目录为空: {p}")
        entries = []
        total = 0
        for f in files:
            rel = f.relative_to(p).as_posix()
            size = f.stat().st_size
            total += size
            entries.append(_canonical_json({"path": rel, "size": size, "sha256": _sha256_file(f)}))
        digest = _sha256_bytes("\n".join(entries).encode("utf-8"))
        return {"entry_type": "directory", "content_sha256": digest, "size_bytes": total,
                "file_count": len(files)}
    raise ArtifactError(f"制品路径既不是文件也不是目录: {p}")


def _validate_role(role: str) -> str:
    if role not in ROLES:
        raise ArtifactError(f"未知角色 {role!r}（可选 {ROLES}）")
    return role


def _validate_config(config: Any) -> tuple[dict[str, Any], str]:
    if not isinstance(config, dict):
        raise ArtifactError("training_config 必须是 dict")
    canon = _canonical_json(config)
    return config, _sha256_bytes(canon.encode("utf-8"))


def make_artifact_manifest(*, kind: str, role: str, path: Path | str, base_model: str = "",
                           license: str = "", dataset_sha256: str = "",
                           training_config: dict[str, Any] | None = None,
                           adapter: dict[str, Any] | None = None) -> dict[str, Any]:
    if kind not in KINDS:
        raise ArtifactError(f"未知制品类型 {kind!r}（可选 {KINDS}）")
    _validate_role(role)
    if not isinstance(base_model, str) or not base_model.strip():
        if kind == "LORA_ADAPTER":
            raise ArtifactError("LoRA Adapter 必须提供非空 base_model")
        base_model = base_model.strip() if isinstance(base_model, str) else ""
    if not isinstance(license, str) or (kind == "LORA_ADAPTER" and not license.strip()):
        raise ArtifactError("LoRA Adapter 必须归档非空 license 标识")
    license = license.strip() if isinstance(license, str) else ""
    dataset_sha256 = _require_sha256(dataset_sha256, "dataset_sha256", allow_empty=True)
    cfg, cfg_sha = _validate_config(training_config if training_config is not None else {})
    adapter_payload: dict[str, Any] = {}
    if kind == "LORA_ADAPTER":
        if not isinstance(adapter, dict):
            raise ArtifactError("LoRA Adapter 必须提供 adapter 元数据（method/rank/target_modules）")
        method = adapter.get("method", "LORA")
        if method != "LORA":
            raise ArtifactError("adapter.method 仅支持 'LORA'")
        rank = adapter.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ArtifactError("adapter.rank 必须是正整数")
        targets = adapter.get("target_modules")
        if not isinstance(targets, (list, tuple)) or not targets or \
                any(not isinstance(t, str) or not t.strip() for t in targets):
            raise ArtifactError("adapter.target_modules 必须是非空字符串列表")
        alpha = adapter.get("alpha", rank * 2)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
            raise ArtifactError("adapter.alpha 必须是正数")
        adapter_payload = {"method": "LORA", "rank": rank, "alpha": alpha,
                           "target_modules": sorted(dict.fromkeys(t.strip() for t in targets))}
    elif adapter not in (None, {}):
        raise ArtifactError("CHECKPOINT 不接受 adapter 元数据")

    digest = digest_artifact_path(path)
    manifest = {
        "schema_version": ARTIFACT_SCHEMA,
        "kind": kind,
        "role": role,
        "base_model": base_model.strip(),
        "license": license,
        "dataset_sha256": dataset_sha256,
        "training_config": cfg,
        "training_config_sha256": cfg_sha,
        "adapter": adapter_payload,
        "entry_type": digest["entry_type"],
        "size_bytes": digest["size_bytes"],
        "file_count": digest["file_count"],
        "content_sha256": digest["content_sha256"],
    }
    manifest_hash = _sha256_bytes(_canonical_json(manifest).encode("utf-8"))
    return manifest, manifest_hash


class ArtifactRegistry:
    """Checkpoint/LoRA 不可变版本登记与回滚接口（复用 ModelRegistry 元数据表）。"""

    def __init__(self, db: Database):
        self.db = db
        self.models = ModelRegistry(db)

    # ---------------- 登记 ----------------
    def _register(self, *, kind: str, path: Path | str, name: str, role: str,
                  base_model: str, license: str, dataset_sha256: str,
                  training_config: dict[str, Any] | None, adapter: dict[str, Any] | None,
                  metrics: dict[str, Any] | None, actor: str) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip():
            raise ArtifactError("name 必须是非空字符串")
        if metrics is not None and not isinstance(metrics, dict):
            raise ArtifactError("metrics 必须是 dict")
        p = Path(path)
        manifest, manifest_hash = make_artifact_manifest(
            kind=kind, role=role, path=p, base_model=base_model, license=license,
            dataset_sha256=dataset_sha256, training_config=training_config, adapter=adapter,
        )
        model_id = _ID_PREFIX[kind] + manifest_hash.split(":", 1)[1][:16]
        artifact_meta = {
            "schema_version": ARTIFACT_SCHEMA, "kind": kind, "manifest": manifest,
            "manifest_hash": manifest_hash, "content_sha256": manifest["content_sha256"],
            "training_config_sha256": manifest["training_config_sha256"],
            "entry_type": manifest["entry_type"], "size_bytes": manifest["size_bytes"],
        }
        stored_metrics = dict(metrics or {})
        stored_metrics["artifact"] = artifact_meta
        existing = self.models.get(model_id)
        if existing is not None:
            stored_artifact = (existing.get("metrics") or {}).get("artifact")
            if stored_artifact != artifact_meta:
                raise ArtifactError(f"制品版本已存在但清单不同，拒绝覆盖: {model_id}")
            check = self.verify_artifact(model_id)
            if not check["ok"]:
                raise ArtifactVerificationError(f"已登记制品校验失败: {model_id}: {check['reasons']}")
            return {"model": existing, "artifact": artifact_meta, "already_registered": True,
                    "verification": check}
        created = self.models.register(
            model_id=model_id, name=name.strip(), role=role, base_model=manifest["base_model"],
            path=str(p.resolve()), license=manifest["license"], metrics=stored_metrics, actor=actor,
        )
        return {"model": created, "artifact": artifact_meta, "already_registered": False,
                "verification": self.verify_artifact(model_id)}

    def register_checkpoint(self, *, path: Path | str, name: str | None = None,
                            role: str = "STUDENT", base_model: str = "", license: str = "",
                            dataset_sha256: str = "", training_config: dict[str, Any] | None = None,
                            metrics: dict[str, Any] | None = None, actor: str = "user") -> dict[str, Any]:
        p = Path(path)
        if not p.is_file():
            raise ArtifactError(f"checkpoint 必须是文件: {p}")
        return self._register(
            kind="CHECKPOINT", path=p, name=name or f"checkpoint:{p.name}", role=role,
            base_model=base_model, license=license, dataset_sha256=dataset_sha256,
            training_config=training_config, adapter=None, metrics=metrics, actor=actor,
        )

    def register_lora_adapter(self, *, path: Path | str, name: str | None = None,
                              base_model: str, license: str, adapter: dict[str, Any],
                              role: str = "STUDENT", dataset_sha256: str = "",
                              training_config: dict[str, Any] | None = None,
                              metrics: dict[str, Any] | None = None,
                              actor: str = "user") -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise ArtifactError(f"LoRA Adapter 路径不存在: {p}")
        return self._register(
            kind="LORA_ADAPTER", path=p, name=name or f"lora:{p.name}", role=role,
            base_model=base_model, license=license, dataset_sha256=dataset_sha256,
            training_config=training_config, adapter=adapter, metrics=metrics, actor=actor,
        )

    # ---------------- 校验 / 查询 ----------------
    def verify_artifact(self, model_id: str) -> dict[str, Any]:
        """只读核验制品文件内容与登记清单；永不修改登记状态。"""
        row = self.models.get(model_id)
        if row is None:
            return {"ok": False, "model_id": model_id, "reasons": ["模型版本不存在"]}
        metrics = row.get("metrics") or {}
        art = metrics.get("artifact") if isinstance(metrics, dict) else None
        if not isinstance(art, dict):
            return {"ok": False, "model_id": model_id, "reasons": ["不是 M4.5 制品登记"]}
        reasons: list[str] = []
        manifest = art.get("manifest")
        if art.get("schema_version") != ARTIFACT_SCHEMA or not isinstance(manifest, dict):
            reasons.append("制品清单结构非法")
        if not reasons:
            kind = manifest.get("kind")
            if kind not in KINDS:
                reasons.append("制品 kind 非法")
            else:
                expected_hash = _sha256_bytes(_canonical_json(manifest).encode("utf-8"))
                if art.get("manifest_hash") != expected_hash:
                    reasons.append("manifest_hash 与规范清单不一致")
                if manifest.get("schema_version") != ARTIFACT_SCHEMA:
                    reasons.append("清单 schema_version 不一致")
                if model_id != _ID_PREFIX[kind] + expected_hash.split(":", 1)[1][:16]:
                    reasons.append("model_id 与规范清单哈希不一致")
                if manifest.get("role") != row.get("role"):
                    reasons.append("role 与登记行不一致")
                if manifest.get("base_model", "") != row.get("base_model", ""):
                    reasons.append("base_model 与登记行不一致")
                if manifest.get("license", "") != row.get("license", ""):
                    reasons.append("license 与登记行不一致")
                if art.get("content_sha256") != manifest.get("content_sha256"):
                    reasons.append("content_sha256 元数据不一致")
                try:
                    digest = digest_artifact_path(row.get("path", ""))
                    if digest["entry_type"] != manifest.get("entry_type"):
                        reasons.append("制品文件/目录类型与清单不一致")
                    if digest["content_sha256"] != manifest.get("content_sha256"):
                        reasons.append("制品内容摘要不匹配（文件被修改/替换或缺失）")
                    if digest["size_bytes"] != manifest.get("size_bytes"):
                        reasons.append("制品大小与清单不一致")
                except ArtifactError as exc:
                    reasons.append(str(exc))
        return {
            "ok": not reasons, "model_id": model_id,
            "kind": manifest.get("kind") if isinstance(manifest, dict) else "",
            "path": row.get("path", ""),
            "content_sha256": manifest.get("content_sha256") if isinstance(manifest, dict) else "",
            "manifest_hash": art.get("manifest_hash"),
            "status": row.get("status"), "reasons": reasons,
        }

    def get_artifact(self, model_id: str) -> dict[str, Any] | None:
        row = self.models.get(model_id)
        if row is None:
            return None
        art = (row.get("metrics") or {}).get("artifact")
        if not isinstance(art, dict):
            return None
        return {"model": row, "artifact": art}

    def list_artifacts(self, *, kind: str | None = None, role: str | None = None,
                       status: str | None = None, verify: bool = False) -> list[dict[str, Any]]:
        if kind is not None and kind not in KINDS:
            raise ArtifactError(f"未知制品类型 {kind!r}")
        out: list[dict[str, Any]] = []
        for row in self.models.list_models(role=role, status=status):
            art = (row.get("metrics") or {}).get("artifact")
            if not isinstance(art, dict):
                continue
            if kind is not None and art.get("kind") != kind:
                continue
            item = {"model": row, "artifact": art}
            if verify:
                item["verification"] = self.verify_artifact(row["id"])
            out.append(item)
        return out

    # ---------------- 回滚 ----------------
    def rollback_artifact(self, target_model_id: str, *, actor: str = "user", note: str = "") -> dict[str, Any]:
        """在既有评估门禁 + 人工主体约束下回滚到目标制品；回滚前必须通过完整性校验。"""
        if self.get_artifact(target_model_id) is None:
            raise ArtifactError(f"不是 M4.5 已登记制品: {target_model_id}")
        check = self.verify_artifact(target_model_id)
        if not check["ok"]:
            raise ArtifactVerificationError(
                f"制品 {target_model_id} 完整性校验失败，禁止回滚: {check['reasons']}"
            )
        return self.models.rollback(target_model_id, actor=actor, note=note)

    def events(self, model_id: str) -> list[dict[str, Any]]:
        return self.models.events(model_id)
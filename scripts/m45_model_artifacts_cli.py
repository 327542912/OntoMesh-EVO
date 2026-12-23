#!/usr/bin/env python3
"""M4.5 Checkpoint / LoRA 制品元数据 CLI（只操作显式 --db，不加载模型、不触碰真实研究库）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from memory.database import Database  # noqa: E402
from training.model_artifacts import ArtifactRegistry  # noqa: E402


def _load_json_arg(raw: str | None, default):
    if raw is None:
        return default
    text = raw.strip()
    if text.startswith("{") or text.startswith("["):
        return json.loads(text)
    p = Path(raw)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="显式 SQLite 元数据库路径（不会默认真实研究库）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("register-checkpoint")
    c.add_argument("--path", required=True)
    c.add_argument("--name", default=None)
    c.add_argument("--role", default="STUDENT")
    c.add_argument("--base-model", default="")
    c.add_argument("--license", default="")
    c.add_argument("--dataset-sha256", default="")
    c.add_argument("--training-config", default=None, help="JSON 字符串或 JSON 文件路径")
    c.add_argument("--actor", default="user")

    l = sub.add_parser("register-lora")
    l.add_argument("--path", required=True)
    l.add_argument("--name", default=None)
    l.add_argument("--base-model", required=True)
    l.add_argument("--license", required=True)
    l.add_argument("--adapter", required=True, help="JSON 字符串或文件：method/rank/alpha/target_modules")
    l.add_argument("--role", default="STUDENT")
    l.add_argument("--dataset-sha256", default="")
    l.add_argument("--training-config", default=None)
    l.add_argument("--actor", default="user")

    v = sub.add_parser("verify")
    v.add_argument("model_id")

    ls = sub.add_parser("list")
    ls.add_argument("--kind", default=None)
    ls.add_argument("--role", default=None)
    ls.add_argument("--status", default=None)
    ls.add_argument("--verify", action="store_true")

    rb = sub.add_parser("rollback")
    rb.add_argument("model_id")
    rb.add_argument("--actor", default="user")
    rb.add_argument("--note", default="")

    a = ap.parse_args()
    db = Database(a.db)
    db.init_schema()
    reg = ArtifactRegistry(db)
    if a.cmd == "register-checkpoint":
        out = reg.register_checkpoint(
            path=a.path, name=a.name, role=a.role, base_model=a.base_model, license=a.license,
            dataset_sha256=a.dataset_sha256, training_config=_load_json_arg(a.training_config, {}),
            actor=a.actor,
        )
    elif a.cmd == "register-lora":
        out = reg.register_lora_adapter(
            path=a.path, name=a.name, base_model=a.base_model, license=a.license,
            adapter=_load_json_arg(a.adapter, {}), role=a.role, dataset_sha256=a.dataset_sha256,
            training_config=_load_json_arg(a.training_config, {}), actor=a.actor,
        )
    elif a.cmd == "verify":
        out = reg.verify_artifact(a.model_id)
    elif a.cmd == "list":
        out = reg.list_artifacts(kind=a.kind, role=a.role, status=a.status, verify=a.verify)
    else:
        out = reg.rollback_artifact(a.model_id, actor=a.actor, note=a.note)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if not isinstance(out, dict) or out.get("ok", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
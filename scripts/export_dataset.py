#!/usr/bin/env python3
"""导出结构化知识（digest）到 JSON 文件。用法：python3 scripts/export_dataset.py [out.json]"""
from __future__ import annotations
import json, sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cognitive.service import OntoMeshMemory  # noqa: E402
from core.config import PROJECT_ROOT  # noqa: E402


def main() -> int:
    mem = OntoMeshMemory()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "data" / (
        "export_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(mem.digest(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported -> {out} ({mem.repo.counts()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

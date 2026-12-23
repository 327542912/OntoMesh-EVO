#!/usr/bin/env python3
"""把一份实验记录 JSON 沉淀为知识对象。用法：python3 scripts/import_experiment.py rec.json"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cognitive.service import OntoMeshMemory  # noqa: E402
from learning.ingest import ingest_experiment, load_record  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__); return 1
    out = ingest_experiment(OntoMeshMemory(), load_record(sys.argv[1]))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

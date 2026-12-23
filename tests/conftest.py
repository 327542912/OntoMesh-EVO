import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cognitive.service import OntoMeshMemory  # noqa: E402
from core.config import Config  # noqa: E402


@pytest.fixture()
def mem(tmp_path):
    cfg = Config(db_path=tmp_path / "test.db", confidence_threshold=0.60)
    return OntoMeshMemory(cfg)


@pytest.fixture()
def ev(mem):
    """一条合法证据。"""
    return mem.nodes.add_evidence("EXPERIMENT_LOG", "ontomesh/v14a.log", excerpt="val 5.9543", license="internal")
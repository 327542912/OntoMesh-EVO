"""M8.3 Runtime 集成：研究库只读 + 产品库会话落盘 + 模型准入硬门。"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import pytest
from deployment.runtime_bridge import DeploymentRuntime
from deployment.model_admission import REGISTRY_FORMAT
from deployment.gateway import ModelNotAdmittedError
from model.adapter import EchoAdapter
from memory.product_database import create_product_database, ProductDatabase
from cognitive.session_store import SessionStore

ROOT = Path(__file__).resolve().parent.parent
RESEARCH = ROOT / "data/ontomesh_evo.db"
REG = ROOT / "data/product/production_model_registry_v0.1.json"


def test_runtime_bridge_refuses_without_admitted_model(tmp_path):
    product = tmp_path / "product.db"; create_product_database(product)
    bridge = DeploymentRuntime(research_db_path=RESEARCH, product_db_path=product,
                               registry_path=REG, model_id="lora_49a14a099fc93e7a")
    with pytest.raises(ModelNotAdmittedError):
        bridge.start()
    assert bridge.sessions is None


def test_runtime_bridge_reads_research_and_persists_session_in_product_db(tmp_path):
    product = tmp_path / "product.db"; create_product_database(product)
    weights = tmp_path / "weights.bin"; weights.write_bytes(b"fixed-baseline")
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"format": REGISTRY_FORMAT, "approved_models": {"base_fixed": {
        "status": "APPROVED", "approval": {"approved_by": "user:qiu", "approved_at": "2026-12-23T08:00:00Z"},
        "weights_path": "weights.bin", "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}}}, ensure_ascii=False))
    bridge = DeploymentRuntime(research_db_path=RESEARCH, product_db_path=product,
                               registry_path=reg, model_id="base_fixed", adapter_factory=lambda: EchoAdapter("fixed"),
                               base_dir=tmp_path)
    info = bridge.start()
    assert info["ok"] is True and info["research_readonly"] is True and info["session_persistence"] is True
    res = bridge.chat("你好", request_key="req_m8_runtime_test_0001")
    assert res.session_id
    assert res.turn_persisted is True
    # 产品库里有会话与轮次
    db = ProductDatabase(product); sessions = SessionStore(db)
    sid = res.session_id
    turns = sessions.load_turns(sid, "user:qiu")
    assert len(turns.turns) == 1 and turns.turns[0].user_text == "你好"
    # 研究库保持只读，没有任何会话写入
    assert hashlib.sha256(RESEARCH.read_bytes()).hexdigest() == "e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad"

"""M4.5 CPU LoRA 实现测试（临时目录/临时库，不触碰真实研究库）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from memory.database import Database
from training.lora import (LoRAConfig, apply_lora, load_adapter_dir, lora_parameters,
                           lora_state_dict, save_adapter_dir)
from training.lora_train import compare_base_and_lora, evaluate_lora_checkpoint, run_lora_train
from training.model_artifacts import ArtifactRegistry
from training.tiny_gpt import PRESETS, TinyGPT, count_parameters
from training.tokenizer import ByteTokenizer

ROOT = Path(__file__).resolve().parent.parent


def _tiny_dataset(tmp_path: Path) -> Path:
    items = []
    for i in range(6):
        items.append({
            "id": f"t{i}", "sample_type": "fact_qa",
            "messages": [{"role": "user", "content": f"问题{i}？"},
                         {"role": "assistant", "content": f"答案{i}"}],
        })
    export = {"dataset": {"id": "unit", "name": "unit", "version": "0.0.1", "manifest_hash": "unit-hash"},
              "splits": {"train": items[:4], "val": items[4:5], "test": items[5:6]}}
    p = tmp_path / "ds.json"
    p.write_text(json.dumps(export, ensure_ascii=False), encoding="utf-8")
    return p


def _base_ckpt(tmp_path: Path) -> Path:
    torch.manual_seed(7)
    cfg = PRESETS["smoke"]
    model = TinyGPT(cfg)
    p = tmp_path / "base.pt"
    torch.save({"step": 3, "model_state": model.state_dict(), "model_config": {
        "vocab_size": cfg.vocab_size, "d_model": cfg.d_model, "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads, "ffn_dim": cfg.ffn_dim, "max_seq_len": cfg.max_seq_len,
        "dropout": cfg.dropout}, "tokenizer": ByteTokenizer().state_dict()}, p)
    return p


def test_apply_lora_freezes_base_and_initial_identity():
    torch.manual_seed(7)
    model = TinyGPT(PRESETS["smoke"]); model.eval()
    x = torch.randint(0, 259, (2, 8))
    base_logits, _ = model(x)
    cfg = LoRAConfig(rank=4, alpha=8.0)
    replaced = apply_lora(model, cfg)
    assert replaced == 2 * len(model.blocks) * 2  # qkv/proj + fc1/fc2 per block
    assert all(not p.requires_grad for n, p in model.named_parameters()
               if not (n.endswith(".lora_A") or n.endswith(".lora_B")))
    trainable = lora_parameters(model)
    assert len(trainable) == replaced * 2 and sum(p.numel() for p in trainable) > 0
    with torch.no_grad():
        out, _ = model(x)
    assert torch.allclose(base_logits, out, atol=1e-6)
    assert len(lora_state_dict(model)) == replaced * 2


def test_save_load_roundtrip_exact_and_reject_overwrite(tmp_path):
    torch.manual_seed(7)
    cfg = PRESETS["smoke"]; model = TinyGPT(cfg); model.eval()
    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    lcfg = LoRAConfig(rank=4, alpha=8.0)
    apply_lora(model, lcfg)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(".lora_B"):
                p.fill_(0.01)
    x = torch.randint(0, 259, (2, 6))
    with torch.no_grad():
        y1, _ = model(x)
    d = tmp_path / "adapter"
    save_adapter_dir(model, lcfg, d, base_checkpoint_sha256="a" * 64, metadata={"step": 1})
    assert sorted(p.name for p in d.iterdir()) == ["adapter_config.json", "adapter_model.pt"]
    model2 = TinyGPT(cfg); model2.eval()
    model2.load_state_dict(base_state)
    got_cfg, raw = load_adapter_dir(model2, d)
    assert got_cfg == lcfg and raw["base_checkpoint_sha256"] == "sha256:" + "a" * 64
    with torch.no_grad():
        y2, _ = model2(x)
    assert torch.allclose(y1, y2, atol=1e-6)
    with pytest.raises(FileExistsError):
        save_adapter_dir(model, lcfg, d, base_checkpoint_sha256="a" * 64)


def test_run_lora_train_saves_adapter_keeps_base_and_registers(tmp_path):
    torch.manual_seed(7)
    ds = _tiny_dataset(tmp_path); base = _base_ckpt(tmp_path)
    manifest = run_lora_train(dataset_path=ds, base_checkpoint=base, out_root=tmp_path / "runs",
                              run_name="unit_lora", steps=3, batch_size=2, lr=1e-3, seed=7,
                              eval_every=2, lora_cfg=LoRAConfig(rank=4, alpha=8.0))
    assert manifest["status"] == "completed" and manifest["base_params_unchanged"] is True
    assert manifest["steps_done"] == 3 and manifest["final_loss"] is not None
    rd = tmp_path / "runs" / "unit_lora"
    adapter = rd / "adapter"
    assert (adapter / "adapter_config.json").is_file() and (adapter / "adapter_model.pt").is_file()
    assert (rd / "snapshots" / "step_000002" / "adapter_config.json").is_file()
    # 底座 checkpoint 文件未被修改
    assert manifest["base_checkpoint"]["sha256"] == __import__("hashlib").sha256(base.read_bytes()).hexdigest()
    # adapter 目录可登记为 M4.5 制品并校验
    db = Database(tmp_path / "meta.db"); db.init_schema()
    reg = ArtifactRegistry(db)
    res = reg.register_lora_adapter(
        path=adapter, name="unit LoRA", base_model="tinygpt-smoke", license="internal-project",
        adapter={"method": "LORA", "rank": 4, "alpha": 8.0, "target_modules": list(manifest["lora_config"]["target_modules"])},
        dataset_sha256="sha256:" + manifest["dataset"]["dataset_file_sha256"],
        training_config=manifest["training_config"], actor="user")
    assert res["verification"]["ok"] is True and res["model"]["id"].startswith("lora_")
    # 再训练同 run_name 拒绝覆盖
    with pytest.raises(FileExistsError):
        run_lora_train(dataset_path=ds, base_checkpoint=base, out_root=tmp_path / "runs",
                       run_name="unit_lora", steps=1)


def test_evaluate_and_compare_base_lora(tmp_path):
    ds = _tiny_dataset(tmp_path); base = _base_ckpt(tmp_path)
    manifest = run_lora_train(dataset_path=ds, base_checkpoint=base, out_root=tmp_path / "runs",
                              run_name="unit_lora_eval", steps=2, batch_size=2, lr=1e-3,
                              eval_every=2, lora_cfg=LoRAConfig(rank=4, alpha=8.0))
    adapter = tmp_path / "runs" / "unit_lora_eval" / "adapter"
    rep = evaluate_lora_checkpoint(base_checkpoint=base, adapter_dir=adapter,
                                   dataset_path=ds, max_new_tokens=4)
    assert rep["step"] == 2 and rep["val"]["metrics"]["n"] == 1 and rep["test"]["metrics"]["n"] == 1
    assert rep["adapter_config"]["rank"] == 4
    cmp = compare_base_and_lora(base_checkpoint=base, adapter_dir=adapter,
                                dataset_path=ds, max_new_tokens=4)
    assert cmp["base"]["val"]["metrics"]["n"] == 1 and cmp["lora"]["test"]["metrics"]["n"] == 1
    assert manifest["n_trainable_params"] < manifest["n_base_params"]
"""M5-C Qwen3 SFT/LoRA 训练器测试（随机初始化 tiny Qwen3 架构 + 临时目录，不下载权重、不是能力结果）。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from training.lora import LoRAConfig, load_adapter_dir
from training.qwen_lora import (DEFAULT_QWEN_TARGETS, QwenLoraError, collate_sft_rows,
                                load_qwen_sft_rows, run_qwen_sft_lora)

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data/student_eval/tokenizer_snapshots/qwen3_0_6b"
SFT = ROOT / "data/student_eval/m5c_sft_v0.1"


def _tiny_qwen_dir(tmp_path: Path) -> Path:
    from transformers import Qwen3Config, Qwen3ForCausalLM
    d = tmp_path / "tiny_qwen"
    d.mkdir()
    for f in TOK.iterdir():
        if f.is_file():
            shutil.copy2(f, d / f.name)
    torch.manual_seed(7)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=1024, tie_word_embeddings=True,
                      pad_token_id=151643, eos_token_id=151645, bos_token_id=None)
    model = Qwen3ForCausalLM(cfg)
    model.save_pretrained(d)
    return d


def test_collate_and_frozen_sft_rows():
    m, rows = load_qwen_sft_rows(SFT)
    assert len(rows) == 64 and m["n_samples"] == 64
    batch = collate_sft_rows(rows[:2], 151643)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert (batch["attention_mask"][:, 0] == 1).all()
    # 第一列是 user 模板 token，必须不计损失
    assert (batch["labels"][:, 0] == -100).all()


def test_tiny_qwen_lora_train_saves_adapter_and_keeps_base(tmp_path):
    model_dir = _tiny_qwen_dir(tmp_path)
    out = run_qwen_sft_lora(model_dir=model_dir, sft_dir=SFT, out_root=tmp_path / "runs",
                            run_name="tiny_qwen_smoke", steps=2, batch_size=2, lr=1e-4, seed=7,
                            eval_every=1, verify_base_digest=True, dtype="float32",
                            lora_cfg=LoRAConfig(rank=4, alpha=8.0, target_modules=DEFAULT_QWEN_TARGETS))
    assert out["status"] == "completed" and out["steps_done"] == 2
    assert out["base_params_unchanged"] is True
    assert out["replaced_linear_layers"] == 7  # 1 层 × 7 个投影
    assert 0 < out["n_trainable_params"] < out["n_base_params"]
    assert out["model_config"]["model_type"] == "qwen3"
    rd = tmp_path / "runs" / "tiny_qwen_smoke"
    adapter = rd / "adapter"
    cfg_raw = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_raw["base_checkpoint_sha256"] == "sha256:" + out["model_dir_fingerprint_sha256"]
    assert (rd / "snapshots" / "step_000001" / "adapter_config.json").is_file()
    assert (rd / "train_log.jsonl").is_file()
    # 将 adapter 加载回新的同架构模型应成功且键匹配
    from transformers import AutoModelForCausalLM
    model2 = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True,
                                                  trust_remote_code=False, torch_dtype=torch.float32)
    got_cfg, _ = load_adapter_dir(model2, adapter)
    assert got_cfg.rank == 4 and got_cfg.target_modules == tuple(sorted(DEFAULT_QWEN_TARGETS))
    with pytest.raises(FileExistsError):
        run_qwen_sft_lora(model_dir=model_dir, sft_dir=SFT, out_root=tmp_path / "runs",
                          run_name="tiny_qwen_smoke", steps=1)


def test_rejects_missing_model_dir_and_tampered_sft(tmp_path):
    with pytest.raises(QwenLoraError, match="不存在"):
        run_qwen_sft_lora(model_dir=tmp_path / "no_model", sft_dir=SFT, out_root=tmp_path,
                          run_name="x", steps=1)
    # 复制并篡改 SFT 冻结目录
    bad_sft = tmp_path / "bad_sft"
    shutil.copytree(SFT, bad_sft)
    p = bad_sft / "train_v0.1.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")
    model_dir = _tiny_qwen_dir(tmp_path)
    with pytest.raises(QwenLoraError, match="SFT 冻结数据校验失败"):
        run_qwen_sft_lora(model_dir=model_dir, sft_dir=bad_sft, out_root=tmp_path / "runs",
                          run_name="bad", steps=1)
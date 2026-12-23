"""Qwen3 本地探针适配器测试（随机初始化 tiny Qwen3 架构 + 临时目录，不下载权重）。"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch

from training.lora import LoRAConfig, apply_lora, save_adapter_dir
from training.probe_eval import ProbeEvalError
from training.qwen_adapter import QwenProbeAdapter

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data/student_eval/tokenizer_snapshots/qwen3_0_6b"


def _tiny_dir(tmp_path: Path) -> Path:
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
    Qwen3ForCausalLM(cfg).save_pretrained(d)
    return d


def test_local_qwen_adapter_greedy_and_metadata(tmp_path):
    md = _tiny_dir(tmp_path)
    ad = QwenProbeAdapter(model_dir=md, model_id="tiny-random-qwen3-unit", dtype="float32")
    assert ad.is_real_model is True and ad.is_adapter is False
    assert ad.adapter_id == "qwen-local:tiny-random-qwen3-unit"
    out1 = ad.generate("请回答：1+1=?", enable_thinking=False, do_sample=False, max_new_tokens=3)
    out2 = ad.generate("请回答：1+1=?", enable_thinking=False, do_sample=False, max_new_tokens=3)
    assert isinstance(out1, str) and out1 == out2  # greedy 确定性
    with pytest.raises(ProbeEvalError, match="greedy"):
        ad.generate("x", enable_thinking=False, do_sample=True, max_new_tokens=2)
    with pytest.raises(ProbeEvalError):
        ad.generate("", enable_thinking=False, do_sample=False, max_new_tokens=2)
    meta = ad.metadata()
    assert meta["model_id"] == "tiny-random-qwen3-unit" and meta["is_adapter"] is False


def test_local_qwen_adapter_with_lora_dir_and_reject_missing(tmp_path):
    md = _tiny_dir(tmp_path)
    base = QwenProbeAdapter(model_dir=md, model_id="tiny-random-qwen3-unit")
    lcfg = LoRAConfig(rank=2, alpha=4.0, target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    apply_lora(base.model, lcfg)
    with torch.no_grad():
        for n, p in base.model.named_parameters():
            if n.endswith(".lora_B"):
                p.fill_(0.01)
    adir = tmp_path / "adapter"
    save_adapter_dir(base.model, lcfg, adir, base_checkpoint_sha256="a" * 64, metadata={"step": 1})
    ad = QwenProbeAdapter(model_dir=md, model_id="tiny-random-qwen3-unit", adapter_dir=adir)
    assert ad.is_adapter is True and "+lora:adapter" in ad.adapter_id
    out = ad.generate("请用一句话说明测试。", enable_thinking=False, do_sample=False, max_new_tokens=3)
    assert isinstance(out, str)
    with pytest.raises(ProbeEvalError, match="不存在"):
        QwenProbeAdapter(model_dir=tmp_path / "missing", model_id="x")
    with pytest.raises(ProbeEvalError, match="adapter 目录不完整"):
        QwenProbeAdapter(model_dir=md, model_id="x", adapter_dir=tmp_path / "empty_adapter")
    with pytest.raises(ProbeEvalError, match="dtype"):
        QwenProbeAdapter(model_dir=md, model_id="x", dtype="int8")
"""冻结 train64 拟合评估测试：玩具 causal model + 真实冻结 SFT 校验；不加载 Qwen 权重。"""
from __future__ import annotations
import json
from pathlib import Path
import torch
from training.qwen_sft_fit_eval import evaluate_sft_fitting

ROOT = Path(__file__).resolve().parent.parent
SFT = ROOT / "data/student_eval/m5c_sft_v0.1"

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.emb = torch.nn.Embedding(151936, 4); self.head = torch.nn.Linear(4, 151936)
    def forward(self, input_ids=None):
        return self.head(self.emb(input_ids))

class Ad:
    model_id = "toy"; adapter_id = "toy:test"; device = "cpu"
    def __init__(self): self.model = Toy()

def test_sft_fit_metrics_and_no_overwrite(tmp_path):
    out = tmp_path / "fit.json"
    rep = evaluate_sft_fitting(adapter=Ad(), sft_dir=SFT, out_path=out, max_samples=3)
    assert rep["n_samples"] == 3 and rep["supervised_tokens"] > 0
    assert rep["avg_nll_per_token"] > 0 and 0.0 <= rep["token_accuracy"] <= 1.0
    assert sum(v["n_samples"] for v in rep["per_sample_type"].values()) == 3
    assert rep["status"] == "COMPLETED_TRAIN_FIT_ONLY" and rep["sft_jsonl_sha256"]
    assert out.is_file() and json.loads(out.read_text())["adapter_id"] == "toy:test"
    import pytest
    with pytest.raises(FileExistsError):
        evaluate_sft_fitting(adapter=Ad(), sft_dir=SFT, out_path=out, max_samples=1)

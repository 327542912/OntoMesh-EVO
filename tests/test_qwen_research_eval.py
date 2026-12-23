"""Qwen 研究数据集机械评估测试（假 adapter + 临时数据；不加载模型、不写真实库）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.qwen_research_eval import evaluate_qwen_research


def _dataset(tmp_path: Path) -> Path:
    items = [
        {"id": "v1", "sample_type": "fact_qa", "messages": [
            {"role": "user", "content": "Q1？"}, {"role": "assistant", "content": "A1"}]},
        {"id": "t1", "sample_type": "relation_id", "messages": [
            {"role": "user", "content": "Q2？"}, {"role": "assistant", "content": "A2"}]},
    ]
    p = tmp_path / "ds.json"
    # 复用 item_texts：prompt = user + "\n答："
    p.write_text(json.dumps({"dataset": {"id": "unit", "version": "v0", "manifest_hash": "h"},
                             "splits": {"train": [], "val": [items[0]], "test": [items[1]]}}, ensure_ascii=False),
                 encoding="utf-8")
    return p


class Fake:
    adapter_id = "fake-v1"
    def metadata(self): return {"fake": True}
    def generate(self, prompt, *, enable_thinking, do_sample, max_new_tokens):
        assert enable_thinking is False and do_sample is False
        return " a1 " if "Q1" in prompt else "wrong"


def test_eval_metrics_exact_nonempty_and_no_overwrite(tmp_path):
    ds = _dataset(tmp_path)
    out = tmp_path / "report.json"
    rep = evaluate_qwen_research(adapter=Fake(), dataset_path=ds, splits=("val", "test"),
                                 max_new_tokens=12, out_path=out)
    assert rep["splits"]["val"]["metrics"]["exact_match"] == 1.0
    assert rep["splits"]["val"]["metrics"]["non_empty_rate"] == 1.0
    assert rep["splits"]["test"]["metrics"]["exact_match"] == 0.0
    assert rep["splits"]["test"]["metrics"]["non_empty_rate"] == 1.0
    assert rep["splits"]["test"]["by_type"]["relation_id"]["n"] == 1
    assert rep["decoding"] == {"do_sample": False, "enable_thinking": False, "max_new_tokens": 12}
    assert out.is_file() and json.loads(out.read_text())["adapter_id"] == "fake-v1"
    with pytest.raises(FileExistsError):
        evaluate_qwen_research(adapter=Fake(), dataset_path=ds, splits=("val",), out_path=out)
"""M5-C SFT 数据冻结测试（仅临时目录，使用本地 Qwen3 tokenizer 快照，不加载模型权重）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.sft_dataset import SftDataError, build_sft_dataset, verify_sft_dataset

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data/student_eval/tokenizer_snapshots/qwen3_0_6b"


def _item(i: int, group: str | None = None, answer: str | None = None) -> dict:
    return {"id": f"id{i}", "sample_type": "fact_qa", "source_group_id": group or f"g{i}",
            "messages": [{"role": "user", "content": f"第{i}个问题？"},
                         {"role": "assistant", "content": answer or f"第{i}个答案。"}]}


def _export(tmp_path: Path, train, val, test) -> Path:
    p = tmp_path / "ds.json"
    p.write_text(json.dumps({"dataset": {"id": "ds_unit", "name": "unit", "version": "v0",
                                         "manifest_hash": "unit-manifest"},
                             "splits": {"train": train, "val": val, "test": test}}, ensure_ascii=False),
                 encoding="utf-8")
    return p


def test_tiny_build_masks_only_answer_and_is_immutable(tmp_path):
    ds = _export(tmp_path, [_item(1), _item(2)], [_item(9)], [_item(10)])
    out = tmp_path / "sft"
    m = build_sft_dataset(dataset_path=ds, tokenizer_dir=TOK, out_dir=out, max_seq_len=256)
    assert m["n_samples"] == 2 and m["split"] == "train" and m["status"] == "FROZEN_FOR_M5C"
    assert m["total_supervised_answer_tokens"] > 0 and m["max_observed_len"] <= 256
    assert m["leakage_checks"]["train_val_test_id_overlap"] == 0
    assert "id9" not in m["sample_ids"] and "id10" not in m["sample_ids"]
    rows = [json.loads(x) for x in (out / "train_v0.1.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        n = r["prompt_token_count"]
        assert all(x == -100 for x in r["labels"][:n])
        assert r["labels"][n:] == r["input_ids"][n:] and all(x != -100 for x in r["labels"][n:])
        assert r["answer_token_count"] == len(r["labels"]) - n > 0
    v = verify_sft_dataset(out)
    assert v["ok"] is True and v["n_samples"] == 2
    with pytest.raises(FileExistsError):
        build_sft_dataset(dataset_path=ds, tokenizer_dir=TOK, out_dir=out, max_seq_len=256)


def test_group_leakage_and_bad_message_rejected_without_output(tmp_path):
    ds = _export(tmp_path, [_item(1, "shared")], [_item(2, "shared")], [_item(3, "x")])
    out = tmp_path / "leak"
    with pytest.raises(SftDataError, match="来源组重叠"):
        build_sft_dataset(dataset_path=ds, tokenizer_dir=TOK, out_dir=out, max_seq_len=256)
    assert not out.exists()

    bad = _item(1); bad["messages"][1]["content"] = "   "
    ds2 = _export(tmp_path, [bad], [], [])
    with pytest.raises(SftDataError, match="answer 为空"):
        build_sft_dataset(dataset_path=ds2, tokenizer_dir=TOK, out_dir=tmp_path / "bad", max_seq_len=256)
    assert not (tmp_path / "bad").exists()


def test_actual_v030_frozen_build_and_tamper_detection(tmp_path):
    out = tmp_path / "real_sft"
    m = build_sft_dataset(dataset_path=ROOT / "data/ontomesh-research_v0.3.0.json",
                          tokenizer_dir=TOK, out_dir=out, max_seq_len=1024)
    assert m["n_samples"] == 64 and len(m["sample_ids"]) == 64
    assert m["dataset"]["version"] == "v0.3.0"
    assert m["leakage_checks"]["train_val_test_source_group_overlap"] == 0
    assert m["total_supervised_answer_tokens"] > 0
    assert all(m["by_type"].get(t, 0) > 0 for t in
               ("concept_classify", "multi_step", "relation_id", "experiment_analysis",
                "hypothesis_judge", "correction", "fact_qa"))
    assert verify_sft_dataset(out)["ok"] is True
    # 篡改任一字节后校验必须失败
    p = out / "train_v0.1.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")
    v = verify_sft_dataset(out)
    assert v["ok"] is False and any("SHA256" in r for r in v["reasons"])
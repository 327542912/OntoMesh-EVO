"""M5-C 冻结研究数据集 val/test 的 Qwen 评估（机械精确匹配/非空率；只读原始导出，不写真实库）。

使用与 M4.1 一致的 prompt 约定：取样本 user content 加 "\n答："，qwen chat template 包裹；
greedy / enable_thinking=False / max_new_tokens 可配。仅作管线与回归指标，不做能力外推。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from training.data import item_texts, load_export

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", (text or "")).strip().lower()


def evaluate_qwen_research(*, adapter, dataset_path: Path | str, splits: tuple[str, ...] = ("val", "test"),
                           max_new_tokens: int = 48, out_path: Path | str | None = None) -> dict[str, Any]:
    export = load_export(dataset_path)
    results = {}
    for split in splits:
        if split not in export["splits"]:
            raise ValueError(f"数据集无 split: {split}")
        items = export["splits"][split]
        records = []
        for it in items:
            prompt, expected = item_texts(it)
            pred = adapter.generate(prompt, enable_thinking=False, do_sample=False,
                                    max_new_tokens=int(max_new_tokens))
            ok = normalize(pred) == normalize(expected)
            records.append({"id": it["id"], "sample_type": it["sample_type"],
                            "expected": expected, "prediction": pred,
                            "exact_match": ok, "non_empty": bool(pred.strip())})
        n = len(records)
        metrics = {"n": n,
                   "exact_match": round(sum(r["exact_match"] for r in records) / n, 4) if n else 0.0,
                   "non_empty_rate": round(sum(r["non_empty"] for r in records) / n, 4) if n else 0.0,
                   "avg_output_chars": round(sum(len(r["prediction"]) for r in records) / n, 2) if n else 0.0}
        by_type = {}
        for t in sorted({r["sample_type"] for r in records}):
            rs = [r for r in records if r["sample_type"] == t]
            by_type[t] = {"n": len(rs), "exact_match": round(sum(r["exact_match"] for r in rs) / len(rs), 4),
                          "avg_output_chars": round(sum(len(r["prediction"]) for r in rs) / len(rs), 2)}
        results[split] = {"metrics": metrics, "by_type": by_type, "items": records}
    report = {
        "format": "ontomesh-qwen-research-eval/1",
        "dataset": {"path": str(dataset_path),
                    "sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
                    "id": export["dataset"].get("id"), "version": export["dataset"].get("version"),
                    "manifest_hash": export["dataset"].get("manifest_hash")},
        "adapter_id": getattr(adapter, "adapter_id", ""),
        "adapter_metadata": adapter.metadata() if hasattr(adapter, "metadata") else {},
        "decoding": {"do_sample": False, "enable_thinking": False, "max_new_tokens": int(max_new_tokens)},
        "splits": results,
        "note": "Qwen3 SFT/LoRA 机械回归指标（val/test 各仅 1 个来源组）；不构成通用能力结论。",
    }
    if out_path is not None:
        p = Path(out_path)
        if p.exists():
            raise FileExistsError(f"评估输出已存在，拒绝覆盖: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
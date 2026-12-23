"""M4.1 评估：贪婪生成 + 规范化精确匹配（exact_match）/ 非空率 / 按题型统计。

评估集仅 4 题（test）与 5 题（val），且各自只来自 1 个来源组：
只用于训练管线的机械回归（是否输出、是否崩溃、指标能否计算），不构成泛化能力结论。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch

from training.data import item_texts, load_export
from training.tiny_gpt import TinyGPT, TinyGPTConfig
from training.tokenizer import ByteTokenizer

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", (text or "")).strip().lower()


def load_checkpoint(path: Path | str) -> tuple[TinyGPT, ByteTokenizer, dict]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = TinyGPTConfig(**ckpt["model_config"])
    model = TinyGPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = ByteTokenizer.from_state_dict(ckpt.get("tokenizer", {"type": "byte"}))
    return model, tok, ckpt


@torch.no_grad()
def evaluate_items(model: TinyGPT, tokenizer: ByteTokenizer, items: list[dict],
                   max_new_tokens: int = 48) -> dict[str, Any]:
    records = []
    for it in items:
        prompt, expected = item_texts(it)
        p_ids = tokenizer.encode(prompt)
        cap = max(1, model.cfg.max_seq_len - max_new_tokens)
        p_ids = p_ids[-cap:] if len(p_ids) > cap else p_ids
        x = torch.tensor([p_ids], dtype=torch.long)
        out = model.generate(x, max_new_tokens=max_new_tokens, eos_id=tokenizer.eos_id)
        gen_ids = out[0, len(p_ids):].tolist()
        pred = tokenizer.decode(gen_ids)
        ok = normalize(pred) == normalize(expected)
        records.append({"id": it["id"], "sample_type": it["sample_type"], "expected": expected,
                        "prediction": pred, "exact_match": ok, "non_empty": bool(pred.strip())})
    n = len(records)
    def agg(rows):
        m = len(rows)
        return {"n": m,
                "exact_match": round(sum(r["exact_match"] for r in rows) / m, 4) if m else 0.0,
                "non_empty_rate": round(sum(r["non_empty"] for r in rows) / m, 4) if m else 0.0,
                "avg_output_chars": round(sum(len(r["prediction"]) for r in rows) / m, 2) if m else 0.0}
    by_type = {}
    for t in sorted({r["sample_type"] for r in records}):
        by_type[t] = agg([r for r in records if r["sample_type"] == t])
    return {"n": n, "metrics": agg(records), "by_type": by_type, "items": records}


def evaluate_export(*, checkpoint: Path | str, dataset_path: Path | str,
                    max_new_tokens: int = 48) -> dict[str, Any]:
    model, tok, ckpt = load_checkpoint(checkpoint)
    export = load_export(dataset_path)
    val = evaluate_items(model, tok, export["splits"]["val"], max_new_tokens=max_new_tokens)
    test = evaluate_items(model, tok, export["splits"]["test"], max_new_tokens=max_new_tokens)
    return {"checkpoint": str(checkpoint), "step": ckpt.get("step"), "dataset": export["dataset"],
            "val": val, "test": test,
            "note": "val/test 各仅 1 个来源组、样本数 5/4；仅作管线回归，不作泛化能力结论。"}


def save_eval(report: dict[str, Any], path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
"""M5-C 冻结 SFT train64 拟合评估：teacher-forced answer-token NLL / token accuracy。

仅用于报告「训练样本拟合（train 记忆）」与 val/test/探针迁移的差异；不写真实研究库、不自动晋级。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from training.sft_dataset import verify_sft_dataset

FIT_FORMAT = "ontomesh-qwen-sft-fit/1"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _logits(out):
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, dict):
        return out["logits"]
    return out


def evaluate_sft_fitting(*, adapter, sft_dir: Path | str, out_path: Path | str | None = None,
                         max_samples: int | None = None) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    sd = Path(sft_dir)
    vr = verify_sft_dataset(sd)
    if not vr.get("ok"):
        raise ValueError(f"冻结 SFT 校验失败，拒绝评估: {vr}")
    rows = [json.loads(x) for x in (sd / "train_v0.1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if max_samples is not None:
        rows = rows[:int(max_samples)]
    model = adapter.model
    device = getattr(adapter, "device", "cpu")
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    correct = 0
    per_type: dict[str, dict[str, float]] = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for r in rows:
            ids = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([r["labels"]], dtype=torch.long, device=device)
            logits = _logits(model(input_ids=ids))
            logits = logits.float()
            mask = labels != -100
            n_tok = int(mask.sum().item())
            if n_tok != int(r["answer_token_count"]):
                raise ValueError(f"监督 token 数不一致: {r.get('id')}")
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                       ignore_index=-100, reduction="sum")
            nll = float(loss_sum.item())
            pred = logits.argmax(dim=-1)
            acc_n = int((pred[mask] == labels[mask]).sum().item())
            total_nll += nll
            total_tokens += n_tok
            correct += acc_n
            t = str(r.get("sample_type", "unknown"))
            d = per_type.setdefault(t, {"n_samples": 0, "n_tokens": 0, "nll": 0.0, "correct": 0})
            d["n_samples"] += 1; d["n_tokens"] += n_tok; d["nll"] += nll; d["correct"] += acc_n
    if was_training:
        model.train()
    avg_nll = total_nll / total_tokens if total_tokens else None
    report = {
        "format": FIT_FORMAT,
        "status": "COMPLETED_TRAIN_FIT_ONLY",
        "model_id": getattr(adapter, "model_id", ""),
        "adapter_id": getattr(adapter, "adapter_id", ""),
        "sft_dir": str(sd),
        "sft_jsonl_sha256": _sha256_file(sd / "train_v0.1.jsonl"),
        "n_samples": len(rows),
        "supervised_tokens": total_tokens,
        "total_nll": round(total_nll, 6),
        "avg_nll_per_token": round(avg_nll, 6) if avg_nll is not None else None,
        "perplexity": round(math.exp(avg_nll), 4) if avg_nll is not None and avg_nll < 700 else None,
        "token_accuracy": round(correct / total_tokens, 4) if total_tokens else None,
        "correct_tokens": correct,
        "per_sample_type": {
            t: {"n_samples": int(d["n_samples"]), "n_tokens": int(d["n_tokens"]),
                "avg_nll_per_token": round(d["nll"] / d["n_tokens"], 6) if d["n_tokens"] else None,
                "token_accuracy": round(d["correct"] / d["n_tokens"], 4) if d["n_tokens"] else None}
            for t, d in sorted(per_type.items())
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "note": "冻结 train64 上的 teacher-forced 拟合指标；仅说明训练记忆/拟合，不等于泛化或知识吸收，不自动晋级。",
    }
    if out_path is not None:
        p = Path(out_path)
        if p.exists():
            raise FileExistsError(f"拟合评估输出已存在，拒绝覆盖: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
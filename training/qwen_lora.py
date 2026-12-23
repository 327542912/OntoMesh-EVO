"""M5-C 正式 Qwen3-0.6B SFT/LoRA 训练器（CPU/GPU 同代码路径；仅加载本地模型目录，不下载权重）。

边界：
- 输入必须是已冻结并 verify 通过的 SFT 目录（仅 train split，answer-only loss mask）；
- 底座参数全部冻结，只训练注入的 LoRA A/B；不自动登记/晋级；
- 本地无 Qwen3-0.6B 权重时不可运行正式实验；单元测试用随机初始化 tiny Qwen3 架构验证代码路径，不产生能力结论。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from training.lora import (LoRAConfig, apply_lora, lora_parameters, save_adapter_dir)
from training.sft_dataset import verify_sft_dataset

DEFAULT_QWEN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class QwenLoraError(ValueError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _model_dir_fingerprint(model_dir: Path) -> str:
    """底座目录指纹：config.json + 权重文件（不含 tokenizer 文本）。"""
    h = hashlib.sha256()
    files = sorted(p for p in model_dir.iterdir() if p.is_file() and
                   (p.name == "config.json" or p.suffix in (".safetensors", ".bin")))
    if not files:
        raise QwenLoraError(f"模型目录缺 config.json/权重文件: {model_dir}")
    for p in files:
        h.update(p.name.encode("utf-8"))
        h.update(_sha256(p).encode("utf-8"))
    return h.hexdigest()


def _base_tensor_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            continue
        h.update(name.replace(".base.", ".").encode("utf-8"))
        h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_qwen_sft_rows(sft_dir: Path | str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    v = verify_sft_dataset(sft_dir)
    if not v["ok"]:
        raise QwenLoraError(f"SFT 冻结数据校验失败: {v['reasons']}")
    d = Path(sft_dir)
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (d / str(m["jsonl_file"])).read_text(encoding="utf-8").splitlines() if x.strip()]
    return m, rows


def collate_sft_rows(rows: list[dict[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    T = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), T), int(pad_token_id), dtype=torch.long)
    labels = torch.full((len(rows), T), -100, dtype=torch.long)
    attn = torch.zeros((len(rows), T), dtype=torch.long)
    for i, r in enumerate(rows):
        n = len(r["input_ids"])
        ids[i, :n] = torch.tensor(r["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(r["labels"], dtype=torch.long)
        attn[i, :n] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": attn}


def run_qwen_sft_lora(*, model_dir: Path | str, sft_dir: Path | str, out_root: Path | str,
                       run_name: str, lora_cfg: LoRAConfig | None = None, steps: int = 32,
                       batch_size: int = 2, lr: float = 1e-4, weight_decay: float = 0.0,
                       seed: int = 7, eval_every: int = 16, verify_base_digest: bool = True,
                       dtype: str = "float32") -> dict[str, Any]:
    if steps < 1 or batch_size < 1:
        raise ValueError("steps 与 batch_size 必须 >=1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise QwenLoraError(f"本地模型目录不存在（不自动下载）: {model_dir}")
    base_fp = _model_dir_fingerprint(model_dir)
    cfg = lora_cfg or LoRAConfig(rank=16, alpha=32.0, target_modules=DEFAULT_QWEN_TARGETS)
    run_dir = Path(out_root) / run_name
    if run_dir.exists():
        raise FileExistsError(f"运行目录已存在，拒绝覆盖：{run_dir}")
    sft_dir = Path(sft_dir)
    sft_manifest, rows = load_qwen_sft_rows(sft_dir)
    if not rows:
        raise QwenLoraError("SFT 样本为空")
    if dtype not in ("float32", "bfloat16"):
        raise QwenLoraError("dtype 仅支持 float32/bfloat16")
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    try:
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False,
            torch_dtype=getattr(torch, dtype), low_cpu_mem_usage=True)
    except Exception as exc:  # noqa: BLE001
        raise QwenLoraError(f"加载本地模型目录失败（不会联网下载）: {exc}") from exc
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    base_cfg = getattr(model, "config", None)
    model.config.use_cache = False
    base_digest = _base_tensor_digest(model) if verify_base_digest else None
    n_base = sum(p.numel() for p in model.parameters())
    replaced = apply_lora(model, cfg)
    trainable = lora_parameters(model)
    n_trainable = sum(p.numel() for p in trainable)
    if not trainable:
        raise QwenLoraError("未注入任何 LoRA 参数")
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    run_dir.mkdir(parents=True)
    manifest: dict[str, Any] = {
        "run_name": run_name, "status": "running", "kind": "LORA_ADAPTER",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(model_dir), "model_dir_fingerprint_sha256": base_fp,
        "model_config": {"model_type": getattr(base_cfg, "model_type", None),
                         "hidden_size": getattr(base_cfg, "hidden_size", None),
                         "num_hidden_layers": getattr(base_cfg, "num_hidden_layers", None),
                         "vocab_size": getattr(base_cfg, "vocab_size", None)},
        "sft_dataset": {"dir": str(sft_dir), "manifest_sha256": _sha256(sft_dir / "manifest.json"),
                        "jsonl_sha256": sft_manifest.get("jsonl_sha256"),
                        "n_samples": len(rows), "source_dataset": sft_manifest.get("dataset")},
        "lora_config": cfg.to_dict(), "replaced_linear_layers": replaced,
        "n_base_params": n_base, "n_trainable_params": n_trainable,
        "training_config": {"seed": seed, "steps": steps, "batch_size": batch_size, "lr": lr,
                            "weight_decay": weight_decay, "eval_every": eval_every, "dtype": dtype},
        "note": "M5-C Qwen3 SFT/LoRA 训练器；仅 train64 冻结 SFT；不自动登记/晋级。",
    }
    _atomic_json(manifest, run_dir / "run_manifest.json")
    model.train()
    rng = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    last_loss = None
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(rows), (min(batch_size, len(rows)),), generator=rng)
        batch = collate_sft_rows([rows[int(i)] for i in idx], pad_id)
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
        loss = out.loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {step} loss 非有限值: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        last_loss = float(loss.item())
        with (run_dir / "train_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "loss": last_loss,
                                "elapsed_s": round(time.perf_counter() - t0, 3)}, ensure_ascii=False) + "\n")
        if step % max(1, eval_every) == 0 and step != steps:
            snap = run_dir / "snapshots" / f"step_{step:06d}"
            save_adapter_dir(model, cfg, snap, base_checkpoint_sha256=base_fp,
                             metadata={"step": step, "run_name": run_name})
    if verify_base_digest and _base_tensor_digest(model) != base_digest:
        raise RuntimeError("LoRA 训练后底座参数发生意外变化")
    if any(p.requires_grad for n, p in model.named_parameters()
           if not (n.endswith(".lora_A") or n.endswith(".lora_B"))):
        raise RuntimeError("底座存在 requires_grad=True 的参数")
    adapter_dir = run_dir / "adapter"
    saved = save_adapter_dir(model, cfg, adapter_dir, base_checkpoint_sha256=base_fp,
                             metadata={"step": steps, "run_name": run_name, "final_loss": last_loss})
    manifest.update({"status": "completed", "steps_done": steps, "final_loss": last_loss,
                     "elapsed_s": round(time.perf_counter() - t0, 3),
                     "adapter_dir": "adapter", "adapter_files": saved["files"],
                     "base_params_unchanged": True,
                     "base_tensor_digest_sha256": base_digest})
    manifest["manifest_payload_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in manifest.items() if k != "manifest_payload_sha256"},
                   ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    _atomic_json(manifest, run_dir / "run_manifest.json")
    return manifest
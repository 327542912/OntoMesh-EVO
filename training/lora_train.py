"""M4.5/M5-C CPU LoRA 训练与评估管线（TinyGPT 底座；响应级答案 token 损失）。

边界：
- 只训练 LoRA A/B，底座参数冻结且保存前后哈希不变；
- 产物为训练系统试验载体，不代表能力提升，不替代 Qwen3-0.6B 正式 LoRA；
- 不自动登记/晋级；后续显式用 ArtifactRegistry / CLI 登记 adapter 目录。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from training.data import PackedSplit, load_export
from training.eval import evaluate_items
from training.lora import (LoRAConfig, apply_lora, load_adapter_dir, lora_parameters,
                           save_adapter_dir)
from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters
from training.tokenizer import ByteTokenizer

BASE_MODEL_PLACEHOLDER = "tinygpt-smoke"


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


def _load_base(base_checkpoint: Path) -> tuple[TinyGPT, ByteTokenizer, dict[str, Any]]:
    ckpt = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    cfg = TinyGPTConfig(**ckpt["model_config"])
    model = TinyGPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = ByteTokenizer.from_state_dict(ckpt.get("tokenizer", {"type": "byte"}))
    return model, tok, ckpt


def _base_tensor_digest(model: TinyGPT) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            continue
        h.update(name.replace(".base.", ".").encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_lora_train(*, dataset_path: Path | str, base_checkpoint: Path | str, out_root: Path | str,
                   run_name: str, lora_cfg: LoRAConfig | None = None, steps: int = 300,
                   batch_size: int = 4, lr: float = 3e-3, weight_decay: float = 0.0,
                   seed: int = 7, eval_every: int = 100) -> dict[str, Any]:
    if steps < 1 or batch_size < 1:
        raise ValueError("steps 与 batch_size 必须 >=1")
    cfg = lora_cfg or LoRAConfig()
    base_path = Path(base_checkpoint)
    if not base_path.is_file():
        raise FileNotFoundError(f"底座 checkpoint 不存在: {base_path}")
    run_dir = Path(out_root) / run_name
    if run_dir.exists():
        raise FileExistsError(f"运行目录已存在，拒绝覆盖：{run_dir}")
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))

    model, tok, base_ckpt = _load_base(base_path)
    base_cfg_sha = _base_tensor_digest(model)
    n_base_params = count_parameters(model)
    replaced = apply_lora(model, cfg)
    trainable = lora_parameters(model)
    n_trainable = sum(p.numel() for p in trainable)
    dataset_path = Path(dataset_path)
    export = load_export(dataset_path)
    ds_info = export["dataset"]
    train_items = export["splits"]["train"]
    train_ds = PackedSplit(train_items, tok, model.cfg.max_seq_len)
    if not train_ds:
        raise ValueError("训练集为空")
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    run_dir.mkdir(parents=True)
    log_path = run_dir / "train_log.jsonl"
    manifest: dict[str, Any] = {
        "run_name": run_name, "status": "running",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": "LORA_ADAPTER", "dataset": {
            "id": ds_info.get("id"), "name": ds_info.get("name"), "version": ds_info.get("version"),
            "manifest_hash": ds_info.get("manifest_hash"), "dataset_path": str(dataset_path),
            "dataset_file_sha256": _sha256(dataset_path),
            "split_counts": {k: len(v) for k, v in export["splits"].items()},
        },
        "base_checkpoint": {"path": str(base_path), "sha256": _sha256(base_path),
                            "model_config": base_ckpt["model_config"], "step": base_ckpt.get("step"),
                            "base_tensor_digest_sha256": base_cfg_sha},
        "lora_config": cfg.to_dict(), "replaced_linear_layers": replaced,
        "n_base_params": n_base_params, "n_trainable_params": n_trainable,
        "training_config": {"seed": seed, "steps": steps, "batch_size": batch_size, "lr": lr,
                            "weight_decay": weight_decay, "eval_every": eval_every},
        "note": "TinyGPT CPU LoRA 管线试验载体：冻结底座，仅训练低秩适配器，不代表能力提升。",
    }
    _atomic_json(manifest, run_dir / "run_manifest.json")

    model.train()
    # 底座参数 requires_grad=False 且 dropout=0；仅 LoRA 层处于 train 模式
    for m in model.modules():
        if m.__class__.__name__ == "LoRALinear":
            m.train()
    rng = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    last_loss = None
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(train_ds), (min(batch_size, len(train_ds)),), generator=rng)
        batch = train_ds.collate([train_ds[int(i)] for i in idx])
        logits, loss = model(batch["input_ids"], batch["labels"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {step} loss 非有限值: {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        last_loss = float(loss.item())
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "loss": last_loss,
                                "elapsed_s": round(time.perf_counter() - t0, 3)}, ensure_ascii=False) + "\n")
        if step % max(1, eval_every) == 0 and step != steps:
            snap = run_dir / "snapshots" / f"step_{step:06d}"
            save_adapter_dir(model, cfg, snap, base_checkpoint_sha256=_sha256(base_path),
                             metadata={"step": step, "run_name": run_name})

    if _base_tensor_digest(model) != base_cfg_sha:
        raise RuntimeError("LoRA 训练后底座参数发生意外变化")
    adapter_dir = run_dir / "adapter"
    saved = save_adapter_dir(model, cfg, adapter_dir, base_checkpoint_sha256=_sha256(base_path),
                             metadata={"step": steps, "run_name": run_name, "final_loss": last_loss})
    manifest.update({
        "status": "completed", "steps_done": steps, "final_loss": last_loss,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "adapter_dir": "adapter", "adapter_files": saved["files"],
        "base_params_unchanged": True,
    })
    manifest["latest_component_sha256"] = saved["files"]["adapter_model.pt"]
    manifest["manifest_payload_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in manifest.items() if k != "manifest_payload_sha256"},
                   ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    _atomic_json(manifest, run_dir / "run_manifest.json")
    return manifest


def evaluate_lora_checkpoint(*, base_checkpoint: Path | str, adapter_dir: Path | str,
                            dataset_path: Path | str, max_new_tokens: int = 48) -> dict[str, Any]:
    model, tok, base_ckpt = _load_base(Path(base_checkpoint))
    cfg, cfg_raw = load_adapter_dir(model, adapter_dir)
    export = load_export(dataset_path)
    val = evaluate_items(model, tok, export["splits"]["val"], max_new_tokens=max_new_tokens)
    test = evaluate_items(model, tok, export["splits"]["test"], max_new_tokens=max_new_tokens)
    return {
        "checkpoint": str(base_checkpoint), "adapter_dir": str(adapter_dir),
        "adapter_config": cfg.to_dict(), "step": cfg_raw.get("metadata", {}).get("step"),
        "dataset": export["dataset"], "val": val, "test": test,
        "note": "LoRA 产物：val/test 各仅 1 个来源组、样本数 8/9；仅作管线回归，不作能力提升结论。",
    }


def compare_base_and_lora(*, base_checkpoint: Path | str, adapter_dir: Path | str,
                          dataset_path: Path | str, max_new_tokens: int = 48) -> dict[str, Any]:
    base_model, tok, _ = _load_base(Path(base_checkpoint))
    export = load_export(dataset_path)
    base_rep = {
        "val": evaluate_items(base_model, tok, export["splits"]["val"], max_new_tokens=max_new_tokens),
        "test": evaluate_items(base_model, tok, export["splits"]["test"], max_new_tokens=max_new_tokens),
    }
    lora_rep = evaluate_lora_checkpoint(base_checkpoint=base_checkpoint, adapter_dir=adapter_dir,
                                        dataset_path=dataset_path, max_new_tokens=max_new_tokens)
    return {"base": base_rep, "lora": lora_rep,
            "note": "同一底座/同一解码参数下的 base vs LoRA 对照；样本很小，仅管线回归。"}
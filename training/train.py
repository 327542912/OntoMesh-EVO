"""M4.1 CPU 训练循环：可配置 TinyGPT + Response 级损失（只算答案 token）+ 不可变运行目录 + 断点续训。

明确边界：
- 产出仅为「训练系统试验载体」，不是能力模型，不用于对外宣称蒸馏效果；
- 不覆盖已有 run 目录；不自动注册/晋级，是否晋级由 registry + 人工决定；
- checkpoint 保存在运行目录内，不修改任何底座权重（本阶段无外部底座）。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from training.data import PackedSplit, load_export
from training.tiny_gpt import PRESETS, TinyGPT, TinyGPTConfig, count_parameters
from training.tokenizer import ByteTokenizer


@dataclass
class TrainConfig:
    seed: int = 7
    steps: int = 30
    batch_size: int = 4
    lr: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 10
    max_seq_len_override: int | None = None


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_train(*, dataset_path: Path | str, out_root: Path | str, run_name: str,
              preset: str = "smoke", train_cfg: TrainConfig | None = None,
              resume_from: Path | str | None = None) -> dict[str, Any]:
    tcfg = train_cfg or TrainConfig()
    if preset not in PRESETS:
        raise ValueError(f"未知 preset: {preset}（可选 {sorted(PRESETS)}）")
    run_dir = Path(out_root) / run_name
    if run_dir.exists() and resume_from is None:
        raise FileExistsError(f"运行目录已存在，拒绝覆盖：{run_dir}（续训请传 resume_from）")
    if resume_from is not None and not Path(resume_from).exists():
        raise FileNotFoundError(f"续训 checkpoint 不存在：{resume_from}")

    torch.manual_seed(tcfg.seed)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))

    export = load_export(dataset_path)
    ds_info = export["dataset"]
    tokenizer = ByteTokenizer()
    model_cfg = PRESETS[preset]
    if tcfg.max_seq_len_override:
        model_cfg = TinyGPTConfig(**{**asdict(model_cfg), "max_seq_len": int(tcfg.max_seq_len_override)})
    model = TinyGPT(model_cfg)
    train_items = export["splits"]["train"]
    train_ds = PackedSplit(train_items, tokenizer, model_cfg.max_seq_len)
    if len(train_ds) == 0:
        raise ValueError("训练集为空")
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    manifest_path = run_dir / "run_manifest.json"
    log_path = run_dir / "train_log.jsonl"

    start_step = 0
    rng = torch.Generator().manual_seed(tcfg.seed)
    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        if ckpt["model_config"] != asdict(model_cfg):
            raise ValueError("续训 checkpoint 的模型配置与当前 preset/配置不一致")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        rng.set_state(ckpt["rng_state"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        manifest.setdefault("resume_history", []).append({"from": str(resume_from), "step": start_step, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    else:
        manifest = {
            "run_name": run_name, "status": "running", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dataset": {"id": ds_info.get("id"), "name": ds_info.get("name"), "version": ds_info.get("version"),
                        "manifest_hash": ds_info.get("manifest_hash"),
                        "dataset_path": str(dataset_path), "dataset_file_sha256": _sha256(Path(dataset_path)),
                        "split_counts": {k: len(v) for k, v in export["splits"].items()}},
            "preset": preset, "model_config": asdict(model_cfg), "n_params": count_parameters(model),
            "train_config": asdict(tcfg), "seed": tcfg.seed,
            "runtime": {"python": os.sys.version.split()[0], "torch": torch.__version__, "cpu_threads": torch.get_num_threads()},
            "resume_history": [],
            "note": "M4.1 训练系统试验载体：只验证训练/checkpoint/评估/回滚链路，不代表模型能力，也不是 Teacher 蒸馏产物。",
        }
        _atomic_json(manifest, manifest_path)

    model.train()
    t0 = time.perf_counter()
    last_loss = None
    for step in range(start_step + 1, tcfg.steps + 1):
        idx = torch.randint(0, len(train_ds), (min(tcfg.batch_size, len(train_ds)),), generator=rng)
        batch = train_ds.collate([train_ds[int(i)] for i in idx])
        logits, loss = model(batch["input_ids"], batch["labels"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {step} loss 非有限值: {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()
        last_loss = float(loss.item())
        rec = {"step": step, "loss": last_loss, "elapsed_s": round(time.perf_counter() - t0, 3)}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ckpt_obj = {"step": step, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "rng_state": rng.get_state(), "model_config": asdict(model_cfg),
                    "train_config": asdict(tcfg), "tokenizer": tokenizer.state_dict(),
                    "dataset_manifest_hash": ds_info.get("manifest_hash")}
        _atomic_torch_save(ckpt_obj, ckpt_dir / "latest.pt")
        if step % max(1, tcfg.eval_every) == 0 or step == tcfg.steps:
            _atomic_torch_save(ckpt_obj, ckpt_dir / f"step_{step:06d}.pt")
    manifest.update({"status": "completed", "steps_done": tcfg.steps, "final_loss": last_loss,
                     "elapsed_s": round(time.perf_counter() - t0, 3),
                     "latest_checkpoint": "checkpoints/latest.pt",
                     "latest_checkpoint_sha256": _sha256(ckpt_dir / "latest.pt")})
    _atomic_json(manifest, manifest_path)
    return manifest
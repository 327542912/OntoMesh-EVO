"""TinyGPT CPU LoRA（低秩适配器）实现：冻结底座，仅训练注入的低秩矩阵。

边界：
- 仅用于 M4.5/M5-C 的 CPU 训练管线演练与制品格式验证；
- 不修改底座权重；不加载/下载 Qwen；不宣称能力提升；
- adapter 目录只保存适配器配置与权重，不复制底座。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2")

    def __post_init__(self):
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("LoRA rank 必须是正整数")
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)) or self.alpha <= 0:
            raise ValueError("LoRA alpha 必须是正数")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError("LoRA dropout 必须在 [0,1)")
        if not self.target_modules or any(not isinstance(t, str) or not t for t in self.target_modules):
            raise ValueError("target_modules 必须是非空字符串")
        object.__setattr__(self, "target_modules", tuple(sorted(dict.fromkeys(self.target_modules))))
        object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(self, "dropout", float(self.dropout))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LoRALinear(nn.Module):
    """y = base(x) + (dropout(x) @ A^T @ B^T) * (alpha / rank)，仅 A/B 可训练。"""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRALinear 只能包裹 nn.Linear")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # 混合精度（如 BF16 底座）时低秩增量在 FP32 计算再转回底座输出 dtype
        x_lora = self.dropout(x).to(self.lora_A.dtype)
        delta = (x_lora @ self.lora_A.t()) @ self.lora_B.t()
        return out + (delta * self.scaling).to(out.dtype)


def _get_parent(model: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def apply_lora(model: nn.Module, cfg: LoRAConfig) -> int:
    """冻结全部底座参数，并把匹配后缀的 nn.Linear 替换为 LoRALinear；返回替换数量。"""
    for name, p in model.named_parameters():
        p.requires_grad_(False)
    # 收集目标路径，避免遍历中修改模块树
    targets: list[str] = []
    for mod_name, module in model.named_modules():
        if isinstance(module, nn.Linear) and mod_name.split(".")[-1] in cfg.target_modules:
            targets.append(mod_name)
    if not targets:
        raise ValueError(f"未找到可注入 LoRA 的线性层: {sorted(cfg.target_modules)}")
    for dotted in targets:
        parent, attr = _get_parent(model, dotted)
        child = getattr(parent, attr)
        if isinstance(child, LoRALinear):
            continue
        setattr(parent, attr, LoRALinear(child, cfg.rank, cfg.alpha, cfg.dropout))
    return len(targets)


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if ".lora_" in ("." + n) or n.endswith("lora_A") or n.endswith("lora_B")]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    out = {}
    for name, p in model.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            out[name] = p.detach().cpu().clone()
    return out


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    current = dict(model.named_parameters())
    missing = [k for k in current if (k.endswith(".lora_A") or k.endswith(".lora_B")) and k not in state]
    extra = [k for k in state if k not in current]
    if missing or extra:
        raise ValueError(f"LoRA 权重键不匹配: missing={missing[:4]} extra={extra[:4]}")
    with torch.no_grad():
        for k, v in state.items():
            if current[k].shape != tuple(v.shape):
                raise ValueError(f"LoRA 权重形状不匹配 {k}: {tuple(v.shape)} != {tuple(current[k].shape)}")
            current[k].copy_(v)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_adapter_dir(model: nn.Module, cfg: LoRAConfig, out_dir: Path | str, *,
                     base_checkpoint_sha256: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """保存 adapter 目录（adapter_config.json + adapter_model.pt）；拒绝覆盖非空目录。"""
    d = Path(out_dir)
    if d.exists() and any(d.iterdir()):
        raise FileExistsError(f"adapter 目录非空，拒绝覆盖: {d}")
    d.mkdir(parents=True, exist_ok=True)
    state = lora_state_dict(model)
    tmp = d / ".adapter_model.pt.tmp"
    torch.save({"format": "ontomesh-lora-tensors/1", "lora_state_dict": state}, tmp)
    tmp.replace(d / "adapter_model.pt")
    cfg_obj = {"format": "ontomesh-lora/1", **cfg.to_dict(),
               "base_checkpoint_sha256": "sha256:" + base_checkpoint_sha256,
               "metadata": metadata or {}}
    (d / "adapter_config.json").write_text(json.dumps(cfg_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    files = {p.name: _sha256_file(p) for p in sorted(d.iterdir()) if p.is_file()}
    return {"path": str(d), "files": files, "adapter": cfg.to_dict(), "state_dict_keys": sorted(state)}


def load_adapter_dir(model: nn.Module, adapter_dir: Path | str) -> tuple[LoRAConfig, dict[str, Any]]:
    d = Path(adapter_dir)
    cfg_raw = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
    cfg = LoRAConfig(rank=int(cfg_raw["rank"]), alpha=float(cfg_raw["alpha"]),
                     dropout=float(cfg_raw.get("dropout", 0.0)),
                     target_modules=tuple(cfg_raw["target_modules"]))
    apply_lora(model, cfg)
    obj = torch.load(d / "adapter_model.pt", map_location="cpu", weights_only=False)
    load_lora_state_dict(model, obj["lora_state_dict"])
    model.eval()
    return cfg, cfg_raw
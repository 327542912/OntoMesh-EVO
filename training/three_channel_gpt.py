"""M7 CPU 试点：OntoMesh v11 风格三通道因果 Transformer（象/数/理）+ 参数匹配 vanilla。

- 与上游 `ontomesh/onto_v11.py` 同构：共享嵌入 → 三投影；数通道加正弦绝对 PE；三组独立因果注意力；
  残差+LN；concat→wf→残差 FFN(GELU)→po/pn/pr 回投三通道；末层融合向量 b 过 head。
- 仅 CPU 小规模试验载体，用于验证实现/参数匹配/训练管线；正式 M7 需要更大规模、≥3 seeds 与 GPU，不能由本试点替代。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters


@dataclass
class ThreeChannelConfig:
    vocab_size: int = 259
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    ffn_dim: int = 128
    max_seq_len: int = 1024
    dropout: float = 0.0

    def to_dict(self):
        return asdict(self)


def _posenc(d: int, max_len: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class _TriAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        for ch in ("o", "n", "r"):
            for p in ("q", "k", "v"):
                setattr(self, f"w_{ch}{p}", nn.Linear(d, d))

    def _shape(self, x):
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def _one(self, q, k, v, mask):
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(mask == 0, float("-1e9"))
        out = torch.softmax(scores, dim=-1) @ v
        b, _, t, _ = out.shape
        return out.transpose(1, 2).contiguous().view(b, t, -1)

    def forward(self, ho, hn, hr, mask):
        outs = []
        for ch, x in (("o", ho), ("n", hn), ("r", hr)):
            q = self._shape(getattr(self, f"w_{ch}q")(x))
            k = self._shape(getattr(self, f"w_{ch}k")(x))
            v = self._shape(getattr(self, f"w_{ch}v")(x))
            outs.append(self._one(q, k, v, mask))
        return outs


class _ThreeChannelBlock(nn.Module):
    def __init__(self, cfg: ThreeChannelConfig):
        super().__init__()
        d = cfg.d_model
        self.attn = _TriAttention(d, cfg.n_heads)
        self.no, self.nn, self.nr = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.wf = nn.Linear(3 * d, d)
        self.nf = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, cfg.ffn_dim)
        self.f2 = nn.Linear(cfg.ffn_dim, d)
        self.po, self.pn, self.pr = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, ho, hn, hr, mask):
        ao, an, ar = self.attn(ho, hn, hr, mask)
        ho = self.no(ho + self.drop(ao))
        hn = self.nn(hn + self.drop(an))
        hr = self.nr(hr + self.drop(ar))
        b = self.wf(torch.cat([ho, hn, hr], dim=-1))
        b = self.nf(b + self.drop(self.f2(F.gelu(self.f1(b)))))
        return ho + self.po(b), hn + self.pn(b), hr + self.pr(b), b


class ThreeChannelGPT(nn.Module):
    def __init__(self, cfg: ThreeChannelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.cfg = cfg
        d = cfg.d_model
        self.emb = nn.Embedding(cfg.vocab_size, d)
        self.po, self.pn, self.pr = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.register_buffer("pe", _posenc(d, cfg.max_seq_len))
        self.blocks = nn.ModuleList([_ThreeChannelBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.vocab_size)
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        b, t = idx.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"序列长度 {t} 超过 max_seq_len={self.cfg.max_seq_len}")
        mask = torch.tril(torch.ones(t, t, dtype=torch.bool, device=idx.device)).unsqueeze(0).unsqueeze(0)
        h = self.drop(self.emb(idx))
        ho = self.po(h)
        hn = self.pn(h) + self.pe[:, :t]
        hr = self.pr(h)
        fused = h
        for blk in self.blocks:
            ho, hn, hr, fused = blk(ho, hn, hr, mask)
        logits = self.head(self.ln_f(fused))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss


def match_vanilla_config(target_params: int, base_cfg: ThreeChannelConfig, *, min_ffn: int = 16, max_ffn: int = 8192, step: int = 8) -> tuple[TinyGPTConfig, int]:
    """搜索 TinyGPT ffn_dim，使 vanilla 参数量最接近三通道目标参数量。"""
    cfg0 = TinyGPTConfig(vocab_size=base_cfg.vocab_size, d_model=base_cfg.d_model, n_layers=base_cfg.n_layers,
                         n_heads=base_cfg.n_heads, ffn_dim=min_ffn, max_seq_len=base_cfg.max_seq_len,
                         dropout=base_cfg.dropout)
    best = None
    for ffn in range(min_ffn, max_ffn + 1, step):
        cfg = TinyGPTConfig(**{**asdict(cfg0), "ffn_dim": ffn})
        n = count_parameters(TinyGPT(cfg))
        if best is None or abs(n - target_params) < abs(best[1] - target_params):
            best = (cfg, n)
    return best


def make_matched_pair(base_cfg: ThreeChannelConfig | None = None):
    cfg = base_cfg or ThreeChannelConfig()
    tri = ThreeChannelGPT(cfg)
    n_tri = count_parameters(tri)
    van_cfg, n_van = match_vanilla_config(n_tri, cfg)
    return tri, TinyGPT(van_cfg), {"three_channel": n_tri, "vanilla_matched": n_van, "delta": n_van - n_tri}

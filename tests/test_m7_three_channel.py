"""M7 CPU 试点架构测试：前向/损失/梯度/因果性/参数匹配；不是能力结论。"""
from __future__ import annotations
import torch
from training.three_channel_gpt import ThreeChannelConfig, ThreeChannelGPT, make_matched_pair

def test_forward_loss_backward_and_parameter_match():
    cfg = ThreeChannelConfig(vocab_size=37, d_model=16, n_layers=2, n_heads=4, ffn_dim=32, max_seq_len=32)
    tri, van, info = make_matched_pair(cfg)
    assert info["three_channel"] > 0 and abs(info["delta"]) / info["three_channel"] < 0.02
    x = torch.randint(0, 37, (2, 12)); y = torch.randint(0, 37, (2, 12))
    logits, loss = tri(x, y)
    assert logits.shape == (2, 12, 37) and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in tri.parameters())
    vl, vloss = van(x, y)
    assert vl.shape == logits.shape and torch.isfinite(vloss)

def test_three_channel_causal_no_future_leak():
    torch.manual_seed(0)
    cfg = ThreeChannelConfig(vocab_size=19, d_model=16, n_layers=1, n_heads=4, ffn_dim=32, max_seq_len=16)
    m = ThreeChannelGPT(cfg).eval()
    x = torch.randint(0, 19, (1, 8))
    y = x.clone(); y[0, 5:] = (y[0, 5:] + 1) % 19
    with torch.no_grad():
        a, _ = m(x); b, _ = m(y)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-5)
    assert not torch.allclose(a[:, 5:], b[:, 5:], atol=1e-5)

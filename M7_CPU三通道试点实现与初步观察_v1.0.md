# M7 CPU 极小三通道 vs 参数匹配 vanilla 试点 v1.0

## 定位与边界

- 本轮把 M7 从“未开始”推进到“**CPU 工程试点已实现**”：按上游 `ontomesh/onto_v11.py` 同构实现三通道（象/数/理）因果 Transformer、参数匹配 vanilla 与 3 seeds 配对试点脚本。
- **不是正式 M7 架构结论**：仅 2 核 CPU、约 0.205M 参数、2 层、120 步、val 仅 8 条；不满足正式 M7 的 GPU 规模、训练步数与统计要求。
- 上游 1.35M / 15,000 步封存结论仍是：参数对齐后 vanilla 优于 v11（5.803 vs 5.851 bits/char，三通道慢约 34%）。本轮极小试点不推翻该结论。

## 实现

- `training/three_channel_gpt.py`：
  - `ThreeChannelGPT`：共享嵌入 → 初始三投影；数通道 `+` 正弦绝对 PE；三组独立因果注意力（o/n/r）；各通道残差+LN；`concat(3d)→wf→残差 FFN(GELU)`；`po/pn/pr` 回投；末层融合向量过 head。
  - `match_vanilla_config`：搜索 TinyGPT `ffn_dim` 使 vanilla 参数量最接近三通道；默认配置 204,739 vs 205,168（差 +0.21%，ffn_dim=472）。
- `training/m7_pilot.py` / `scripts/m7_cpu_pilot.py`：同 seed 共享相同 minibatch 索引序列，3 seeds × {three_channel, vanilla_matched}，AdamW lr 3e-3 cosine，120 步 batch 4（CPU 2 线程）。
- `tests/test_m7_three_channel.py`（2 项）：前向/损失/反向梯度、参数量匹配误差 <2%、严格因果不泄露未来 token。

## 试点结果（仅工程观察）

数据：`ontomesh-research v0.3.0`（train64 / val8）。指标：val answer-token teacher-forced NLL。

| seed | three_channel NLL | vanilla_matched NLL | delta(tri-vanilla) | 耗时 tri/vanilla |
|---:|---:|---:|---:|---:|
| 7 | 2.882907 | 3.028376 | -0.145469 | 12.844s / 5.071s = 2.53× |
| 13 | 2.853507 | 3.036961 | -0.183454 | 12.984s / 5.089s = 2.55× |
| 21 | 2.873313 | 3.013560 | -0.140247 | 13.385s / 5.105s = 2.62× |

- 3/3 seeds 三通道 val NLL 更低（约 -0.14 ~ -0.18），但耗时约 2.5×。
- 该结果仅为极小规模/少步数 pilot，val 仅 1 个来源组 8 条，不能外推为架构优越性；只能说明实现与配对实验管线可用、后续正式 GPU 矩阵有继续验证的价值。

## 校验

- 新增 2 项测试；全量回归见最终输出；真实研究库保持 v7 只读、SHA256 不变。

---

## 追加：400 步同 seed 配对与墙钟近似匹配对照（2026-12-23）

### A. 同 400 步配对（每 100 步记录 val NLL）

| seed | 三通道 val NLL | vanilla val NLL | delta(tri-vanilla) | 耗时 tri / vanilla |
|---:|---:|---:|---:|---:|
| 7 | 2.6644 | 3.0245 | -0.3602 | 42.52s / 17.14s |
| 13 | 2.6210 | 3.0863 | -0.4653 | 43.23s / 17.23s |
| 21 | 2.5873 | 2.9730 | -0.3857 | 43.18s / 17.66s |

- 三通道 val NLL 在 100→400 步总体下降；vanilla 在约 200 步后 val NLL 不再改善（轻微回升），但 train batch loss 仍降至 ~1.5，已出现对小训练集的过拟合迹象。
- 3/3 seeds 三通道 val 更低且差距较 120 步扩大，但耗时约 2.5×。

### B. 墙钟近似匹配（三通道 400 步 vs vanilla 1000 步）

| seed | 三通道 NLL / 耗时 | vanilla NLL / 耗时 | delta |
|---:|---:|---:|---:|
| 7 | 2.6644 / 41.83s | 5.2785 / 42.76s | -2.6141 |
| 13 | 2.6210 / 44.32s | 5.3718 / 43.05s | -2.7508 |
| 21 | 2.5873 / 44.03s | 5.2662 / 44.13s | -2.6789 |

- vanilla 在 1000 步 train batch loss 降至 0.03–0.06，但 val NLL 恶化到 5.27–5.37：这是 64 条训练集上的严重记忆/过拟合，不是“三通道泛化更优”的公平证据。
- 同时，同 400 步中三通道 train batch loss 为 2.12–2.16，明显未记住训练集，说明三通道在该极小数配置下欠拟合；对比只能说明**当前极小数据/步数/初始化下两者拟合动力学差异很大**。
- 结论不变：**不满足正式 M7 统计要求，不能宣称三通道架构优越或失败**；正式对照需要更大语料、更大模型、早停/正则统一、参数与 FLOPs/吞吐分别报告、≥3 seeds 与 GPU 规模。

报告：`data/m7_cpu_pilot_v0.1/report_400steps.json`、`report_wallclock_matched.json`。

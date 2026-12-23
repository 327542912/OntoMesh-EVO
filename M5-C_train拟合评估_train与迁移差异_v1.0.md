# M5-C 冻结 train64 拟合评估（train 拟合 vs 迁移差异）v1.0

## 目的
补齐 M5-B/C 协议要求：除 val/test/探针迁移外，报告模型在冻结训练样本上的 teacher-forced 拟合指标，区分“训练样本拟合/记忆”与“迁移”。

## 口径
- 数据集：`data/student_eval/m5c_sft_v0.1/train_v0.1.jsonl`（64 条，7 类，13 来源组；监督 answer token 5,471）
- 指标：仅对 labels != -100 的 answer token 计算 teacher-forced NLL（float32 cross entropy）与 token accuracy；逐样本无 padding。
- 模型：Qwen3-0.6B 本地 bfloat16 CPU；base 与 `lora_49a14a099fc93e7a`（step32）分别独立加载推理。
- 代码：`training/qwen_sft_fit_eval.py`、`scripts/m5c_sft_fit.py`、`tests/test_m5c_sft_fit_eval.py`。
- 不自动晋级，不改真实研究库。

## 结果

| 模型 | 监督 token | avg NLL/token | perplexity | token accuracy | 正确 token | 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| base | 5,471 | 11.399423 | 89,270.18 | 3.67% | 201 | 30.961s |
| step32 (lora_49a14a099fc93e7a) | 5,471 | 9.838160 | 18,735.22 | 4.09% | 224 | 35.980s |

- NLL 变化：-1.561263（相对 -13.70%）；token accuracy：+0.42 个百分点（+23 / 5,471）。
- 报告 SHA256：base `da17d9779cc8d287125e5909b6507489f20c7548a2eaf157b46f8dbd3d1b37fb`；step32 `88f31c355e9478c72d61da87f13f7f4fec8794edb779b7a4e341d089599859fc`。

## 与迁移指标并读
- 训练拟合：NLL 改善 13.7%，但 token accuracy 仅 3.67%→4.09%，未出现 train 记忆崩塌。
- val8 机械 exact：0/8→2/8；test9 单次：0/9→1/9；36 题探针参考精确 relation_learning 0→2/6，其余仍 0。
- 结论：当前 64 步 r8 LoRA 主要是小幅拟合改善并伴随少量迁移命中，不足以称知识吸收或泛化提升；仍需外部人工盲评安全护栏，模型保持 NOT_PROMOTED。

## 验证
- 新增测试 1 项；全量回归见本轮最终输出；真实研究库只读 SHA256 不变。

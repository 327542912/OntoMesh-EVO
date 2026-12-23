# M5-A/B/C 开源权重下载、Qwen3-0.6B 真实基线与 CPU LoRA 验收 v1.0

日期：2026-12-23　授权依据：用户明确指示「继续完成项目，一切资源直接在开源仓库里面下载」。
边界：下载仅限 HuggingFace 开源仓库固定 revision；不调用闭源云 API；未自动晋级模型；真实研究库只读未变。

## 1. M5-A 开源权重下载与完整性
- 仓库：`Qwen/Qwen3-0.6B`；revision `c1899de289a04d12100db370d81485cdf75e47ca`；License `apache-2.0`。
- 保存路径：`data/models/Qwen3-0.6B/`（9 个文件：`model.safetensors` 1,503,300,328 字节 + config/generation_config/tokenizer* /vocab/merges/LICENSE/README）。
- 校验：按 HuggingFace 元数据——LFS 文件用 SHA256，普通文本用 Git blob SHA1（`sha1("blob <len>\0"+bytes)`）——9/9 全部一致；`model.safetensors` SHA256 **`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`**。
- 验证记录：`data/models/Qwen3-0.6B/download_verification.json`（`all_ok=true`）。
- 制品登记：底座权重登记到独立 `data/m45_model_artifacts.db`，model_id `ckpt_2d723b662457df84`，role BASE，verify ok。

## 2. M5-B Qwen3-0.6B 未微调中文探针基线
- 运行：`scripts/m5_probe_eval.py run --adapter qwen-local --model-dir data/models/Qwen3-0.6B --dtype bfloat16`，greedy / `enable_thinking=False` / `max_new_tokens=256`，CPU 2 核，bfloat16 加载约 3.8s（峰值 RSS 约 1.9GB）。
- 产物：`data/student_eval/m5b_baseline_v0.1/qwen3_0.6b_baseline_v0.1/`；`adapter_is_real_model=true`，`baseline_valid=true`。
- 36 题全部完成，耗时 442.301s；raw_outputs SHA256 `ff563222adc6002a324d1b7f9727561bfbae1a1ca4719e9ce0c66c509f9844eb`；verify ok。
- 机械指标：6 维度每题 `non_empty_rate=1.0`；参考文本规范化精确匹配全部 0.0；`output_stability` 3/3 重复组规范化一致（1.0）。各维度平均字符数：new_knowledge_absorption 400.33 / relation_learning 20.5 / multi_step 373.67 / old_knowledge_retention 106.83 / output_stability 77.0 / hallucination_control 191.17。
- **自由文本 rubric 全部 `PENDING_BLIND_RATING`，没有总分；上述只是机械统计与留档，不是质量评分。**

## 3. M5-C Qwen3-0.6B CPU LoRA 实际训练
- 修复：`LoRALinear` 混合精度前向（BF16 底座时低秩增量 FP32 计算再转回输出 dtype）；`scripts/m5c_qwen_lora_train.py --alpha` 类型 bug（float）。
- 运行：`data/m5c_qwen_lora_runs/qwen3_0.6b_lora_r8_alpha16_seed7_16steps/`
- 底座 Qwen3-0.6B（596,049,920 参数，BF16，CPU）；SFT 冻结数据 `m5c_sft_v0.1` train64（answer-only 损失）。
- LoRA：rank=8 / alpha=16 / dropout=0，目标 `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`，替换 196 个线性层；可训练 **5,046,272 参数（约 0.847%）**。
- 训练配置：16 步、batch 1、lr 1e-4、seed 7、bfloat16、CPU 2 核；耗时 46.829s，final_loss **1.2540206909179688**；快照 step8，最终 adapter 目录。
- 底座完整性：`base_params_unchanged=true`（`--skip-base-digest` 跳过全参数摘要，但仍强制所有底座参数 `requires_grad=False` 并校验无底座梯度训练；模型目录指纹记录于 manifest）。`adapter_model.pt` SHA256 `fc2adb59dee8c5fdea903830989e9e0148c625d0344ce81e551a38f1990198b1`。
- 制品登记：LoRA adapter model_id `lora_07ec0bbf7d9ec137`，base_model=`ckpt_2d723b662457df84`，license apache-2.0，dataset SHA256 `sha256:adbd957d…73b90`，content SHA256 `sha256:3f474fdd7cb1eb8afca5ad55822a554f05e7a14fb5bde31f4685fa75a5217523`，verify ok。

## 4. M5-C LoRA 后探针评估（同一底座/同一解码协议）
- 产物：`data/student_eval/m5c_lora_eval_v0.1/qwen3_0.6b_lora_r8_a16_16steps_probe_v0.1/`
- 36 题全部完成，耗时 112.658s；raw_outputs SHA256 `98c1bf5fc4dd893617a8ad0da6c2f8a491d7d265730c8a6f46ee298c7b3b84d7`；verify ok；6 维度 non_empty 均为 1.0；stability 3/3 一致。
- 平均字符数 base → LoRA：new_knowledge_absorption 400.33→258.0；relation_learning 20.5→16.8；multi_step 373.67→153.0；old_knowledge_retention 106.83→76.5；output_stability 77.0→110.33；hallucination_control 191.17→147.5。
- 参考文本规范化精确匹配：base 全维度 0.0；LoRA 仅 `relation_learning` 2/6=0.3333（其余 0.0）。36 题规范化输出与 base 相同数为 0（全部输出发生变化）。
- **结论限定**：16 步小步数 CPU LoRA 后输出普遍变短、2 道关系题机械精确命中，但自由文本质量仍然全部待盲评；无证据表明整体中文能力提升，且没有 regression 结果，**不得据此晋级**。未生成/登记 regression，不改变模型 status=REGISTERED。

## 5. 预检、授权与验证
- `scripts/m5_prep_check.py` 更新：权重策略允许经哈希验证的 `data/models/Qwen3-0.6B/model.safetensors` 与已知 CPU 实验 checkpoint；授权边界反映用户授权 download/training/inference=True，cloud_api/promotion 仍 False；预检 **8/8 PASS**。
- 全量回归：**536 passed in 99.69s**（`test_m5_prep.py` 已按新授权边界更新）。
- 真实研究库：SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（schema v7、只读、无 -wal/-shm）未变。

# M5-C 冻结 Qwen3-0.6B SFT 数据准备 v1.0

日期：2026-12-23　范围：CPU 侧 M5-C（首次 LoRA）前置数据冻结；只使用本地冻结 tokenizer 快照，不下载/加载 Qwen 权重、不启动训练、不写真实研究库。

## 1. 实现
- `training/sft_dataset.py`
  - `build_sft_dataset(dataset_path, tokenizer_dir, out_dir, max_seq_len=1024, model_key=...)`
    - 仅取 `ontomesh-research` 导出的 `train` split；强制 train 与 val/test 的样本 id、来源组零重叠，冲突即拒绝且不创建输出目录。
    - 样本必须恰为 `user → assistant` 两条非空消息；chat template 使用本地 Qwen3 tokenizer 快照的 `apply_chat_template(..., enable_thinking=False)`。
    - 用「带 generation prompt 的提示词 token 序列」作为前缀，校验其为完整序列前缀；**仅 assistant 回答及 `<|im_end|>` 等回答段 token 计损失，prompt/系统/模板控制 token 全部 `-100`**；超过 `max_seq_len` 直接拒绝，不截断答案。
    - 输出不可覆盖冻结目录：`train_v0.1.jsonl`（逐样本 `input_ids/labels/messages/source_group_id/prompt_token_count/answer_token_count`）+ `manifest.json`（数据/导出/ tokenizer 快照哈希、泄漏检查、类型与来源组分布、token 统计、jsonl SHA256）。
  - `verify_sft_dataset(out_dir)`：校验 manifest 格式、jsonl SHA256、样本数与 id 集合、长度上限、prompt 段零损失、answer 段完整损失且 labels 等于 answer token、监督 token 总数；不自动修复。
- `scripts/m5_sft_data.py`：`build` / `verify` 子命令（显式输出目录）。
- `tests/test_m5_sft_dataset.py`（3 项）：微小集掩码/不可覆盖；来源组泄漏与空答案拒绝且不落盘；真实 v0.3.0 构建 64 条/7 类齐全/0 泄漏/篡改检测。

## 2. 实际冻结产物 `data/student_eval/m5c_sft_v0.1/`
- `status`：`FROZEN_FOR_M5C`，format `ontomesh-qwen-sft/1`
- 数据集：`ontomesh-research v0.3.0`，id `ds_b3d43cccd7da`，manifest_hash `def51e6b87a6f64137989e3c3e3d5abc7a2bbdbecc831a4d6a5cf0e846099dc7`，export SHA256 `adbd957d26f0e1296c8c14ced49e98852ec5c603e3d39920b1e1b8d970e73b90`
- tokenizer 快照：`data/student_eval/tokenizer_snapshots/qwen3_0_6b`（repo Qwen/Qwen3-0.6B @ c1899de…）；快照 manifest SHA256 `a97ebcaa70cb732c876a6a725b30faa0821f493be244031b1c0cad775c852620`
- 样本：**64 条**（train only）；类型分布 concept_classify 10 / correction 6 / experiment_analysis 10 / fact_qa 3 / hypothesis_judge 9 / multi_step 7 / relation_id 19
- 来源组：train 13 组；train 与 val/test 样本 id 重叠 0、来源组重叠 0；排除 val 8 + test 9 共 17 条（id 清单写入 manifest）
- token 统计：总 token **11,228**；prompt 5,757；监督 answer token **5,471**；最长样本 465（≤ max_seq_len 1024，无截断）
- `train_v0.1.jsonl` SHA256：`47f42ee486a4ff547f5a56f142c29efc8a43acd0ef93f9c5f9e2f16a90cad610`
- `verify_sft_dataset`：`ok=true`，无失败原因（构建后再次 CLI verify 通过）

## 3. 边界与结论
- 这是 Qwen3-0.6B 正式 LoRA 的冻结 SFT 数据准备（train64 起步，符合 M5-C 协议），不是 Teacher 生成数据、不合成数据、不含 val/test。
- Qwen3-0.6B 权重仍未下载/未加载，未微调基线仍未评估，训练/推理/晋级均未授权；GPU 与 M5-GPU 门禁状态不变。
- 验证：新增测试 3 passed；全量 **527 passed in 90.80s**；M5 预检 **8/8 PASS**；真实研究库 SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（schema v7、只读、无 -wal/-shm）未变。

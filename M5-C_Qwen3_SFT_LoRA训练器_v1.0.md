# M5-C Qwen3 SFT/LoRA 训练器实现与 tiny 架构测试 v1.0

日期：2026-12-23　范围：正式 Qwen3 SFT/LoRA 训练代码路径（CPU/GPU 同代码），接入上一轮冻结的 64 条 answer-only SFT 数据。
边界：**本地无 Qwen3-0.6B 权重，未运行正式 LoRA**；测试使用随机初始化的 tiny Qwen3 架构（hidden 16 / 1 层 / 词表与 Qwen3 tokenizer 对齐）在临时目录验证代码，不产生任何能力或基线结论。

## 1. 实现
- `training/qwen_lora.py`
  - `load_qwen_sft_rows(sft_dir)`：调用 `verify_sft_dataset`，任何哈希/掩码不合法直接拒绝。
  - `collate_sft_rows(rows, pad_token_id)`：按 batch 动态 padding；`input_ids/labels/attention_mask` 对齐，padding token 的 label 固定 `-100`，prompt 段保持 `-100`。
  - `run_qwen_sft_lora(...)`
    - 仅从显式本地 `model_dir` 用 `AutoTokenizer` + `AutoModelForCausalLM.from_pretrained(local_files_only=True, trust_remote_code=False)` 加载，**不存在直接拒绝，不联网下载**。
    - 支持 `float32/bfloat16`；加载后冻结全部底座参数，仅对 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 注入 `LoRALinear`（默认 rank 16 / alpha 32）。
    - AdamW 只优化 LoRA 参数 + 梯度裁剪；日志 `train_log.jsonl`，周期快照 `snapshots/step_xxxxxx`，最终 `adapter/`（复用 `save_adapter_dir`）。
    - 底座目录指纹（`config.json` + 权重文件 SHA256 组合）写入 adapter 配置的 `base_checkpoint_sha256` 与 run manifest；训练后校验底座张量摘要不变且不存在 `requires_grad=True` 的非 LoRA 参数。
    - 运行目录不可覆盖；不自动登记/晋级、不写真实研究库。
- `scripts/m5c_qwen_lora_train.py`：显式 `--model-dir` / `--sft-dir` / `--run-name`，支持 `--skip-base-digest`（内存/时间受限时跳过全参数摘要，仍强制冻结断言）。
- `tests/test_m5c_qwen_lora.py`（3 项，临时目录）：
  - 冻结 SFT 加载与 collate/prompt 掩码；
  - tiny Qwen3 架构上 2 步 LoRA 训练：7 个投影替换、可训练参数远小于底座、底座摘要不变、快照与最终 adapter 生成、adapter 可加载回新同架构模型；
  - 缺模型目录拒绝、篡改 SFT 拒绝。

## 2. 测试边界
- tiny 模型：Qwen3Config(vocab=151936, hidden=16, intermediate=32, layers=1, heads=2, kv_heads=2, head_dim=8, max_pos=1024, tied embeddings)，随机初始化，保存于 pytest 临时目录，不落盘项目数据。
- 单元测试通过：3 passed（约 18s，含保存/加载 tiny 模型）。
- 未生成/登记任何 Qwen LoRA 制品，未把 tiny 测试模型当作 Qwen3-0.6B。

## 3. 验证与状态
- 全量回归：**534 passed in 97.55s**；M5 预检：**8/8 PASS**。
- 真实研究库：SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（schema v7、只读、无 -wal/-shm）未变。
- 当前 M5-C 状态：冻结 SFT 数据（64 条）+ Qwen3 LoRA 训练器代码 + 评估执行器均已就绪；真实 Qwen3-0.6B 权重未下载/未加载，M5-B 未微调基线与 M5-C 正式 LoRA 训练仍待权重到位与授权后执行。

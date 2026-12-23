# M5-B/M5-C Qwen3 本地探针适配器 v1.0

日期：2026-12-23　范围：把本地 Qwen3 模型目录（可选挂载 LoRA adapter）接入中文探针评估执行器，补齐 M5-B 未微调基线与 M5-C LoRA 后评估的模型适配层。
边界：**本地无 Qwen3-0.6B 权重，未运行真实 36 题基线**；测试只用随机初始化 tiny Qwen3 架构在临时目录验证加载/生成/适配器挂载。

## 1. 实现
- `training/qwen_adapter.py::QwenProbeAdapter`
  - 仅从显式本地 `model_dir` 加载 `AutoTokenizer` + `AutoModelForCausalLM`，`local_files_only=True`、`trust_remote_code=False`，目录不存在直接报错，不联网下载。
  - 支持 `float32/bfloat16`、`device` 指定；可选 `adapter_dir`（校验 `adapter_config.json` + `adapter_model.pt` 后复用 `load_adapter_dir` 注入 LoRA）。
  - 实现 `generate(prompt, enable_thinking, do_sample, max_new_tokens)`：仅允许 `do_sample=False`；用 Qwen tokenizer `apply_chat_template(add_generation_prompt=True, enable_thinking=...)`；`model.generate` greedy，仅解码新生成 token（`skip_special_tokens=True`）。
  - `adapter_id`：基线 `qwen-local:<model_id>`；LoRA 后 `qwen-local:<model_id>+lora:<adapter目录名>`；`is_real_model=true`、`is_adapter` 标记。
  - `metadata()` 记录 model_id/model_dir/adapter_dir/device 等供探针报告留档。
- `scripts/m5_probe_eval.py`：`--adapter` 增加 `qwen-local`，新增 `--model-dir`（qwen-local 必填）、`--adapter-dir`、`--dtype`；报告 `extra_metadata` 写入适配器来源与身份。stub 路径保持兼容。
- `tests/test_m5_qwen_adapter.py`（2 项，临时 tiny 随机模型）：
  - 本地加载、metadata、greedy 两次输出一致、拒绝 `do_sample=True` 与空 prompt；
  - 挂载真实 `save_adapter_dir` 生成的 tiny LoRA adapter 后生成成功、`is_adapter=true`；缺模型目录/不完整 adapter 目录/非法 dtype 拒绝。

## 2. 测试边界
- tiny Qwen3：vocab 151936 / hidden 16 / intermediate 32 / 1 层 / 2 heads / head_dim 8，随机初始化，仅 pytest 临时目录；**不代表 Qwen3-0.6B 或任何能力**。
- 新增测试 2 passed；未生成项目内模型权重、未登记 Qwen 制品。

## 3. 验证与当前状态
- 全量回归：**536 passed in 99.00s**；M5 预检：**8/8 PASS**。
- 真实研究库：SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（schema v7、只读、无 -wal/-shm）未变。
- M5-B/M5-C 就绪清单：冻结 SFT（64 条）、Qwen3 SFT/LoRA 训练器、Qwen3 本地探针适配器、探针评估执行器与防篡改留档。
- 仍未启动：Qwen3-0.6B 权重下载/加载、未微调基线 36 题实跑、正式 LoRA、盲评与晋级；需权重到位与相应授权后执行。

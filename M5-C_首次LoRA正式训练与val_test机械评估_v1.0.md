# M5-C 首次 Qwen3-0.6B LoRA 正式训练与 val/test 机械评估 v1.0

日期：2026-12-23　范围：CPU 2 核 / 4GB，真实 Qwen3-0.6B 本地权重；train64 训练，val8 选 checkpoint，test9 对选中点仅评估一次。

## 1. 本轮新增实现

- `training/qwen_research_eval.py`：冻结研究导出的 Qwen3 机械评估器。prompt 与 M4.1 一致（user + `\n答：` + Qwen chat template），greedy / `enable_thinking=False` / `max_new_tokens` 可配；输出逐题预测、exact_match（规范化）、non_empty、按题型统计；报告路径存在即拒绝覆盖。
- `scripts/m5c_eval_research.py`：本地评估 CLI，仅从显式本地 `--model-dir`、可选 `--adapter-dir` 加载，不联网、不写真实研究库。
- `tests/test_qwen_research_eval.py`（1 项）：假 adapter + 临时数据验证指标/按题型/解码协议/不可覆盖。

## 2. 正式 LoRA 运行

- 目录：`data/m5c_qwen_lora_runs/qwen3_0.6b_lora_r8_a16_seed7_64steps/`
- 配置：rank=8、alpha=16、dropout=0、7 类投影层（196 层）、bfloat16、batch=1、lr=1e-4、seed=7、64 步（等价 1 epoch of train64）
- 参数量：底座 596,049,920；可训练 5,046,272（约 0.847%）
- 训练：elapsed 868.348s，final_loss 0.6146060228347778，`base_params_unchanged=true`（`--skip-base-digest` 记录 `base_tensor_digest_sha256=null`，但底座冻结/requires_grad=False）
- run manifest SHA256：`502ea410c9454852b96268bfdc5eae84f26c61837e392b91a47007a292a18eb1`；manifest payload SHA256：`22e4f514c50e0fb71588201dfad64a4d55728173864ad1fe716ccb3ff41b7430`
- 快照：step16 / step32 / step48 / 最终 step64 adapter
- **配置偏差说明**：协议建议起点 r=16–32，本次考虑 CPU 约 4GB 内存采用 r=8，属于更小规模管线/过拟合观察，不称严格协议最优调参；此前一次 batch2 尝试因内存上限被系统终止（未形成有效 run），未计入。

## 3. val8 选择 checkpoint

解码沿用 M4.1 默认 `max_new_tokens=48`，仅机械 exact_match；长自由文本截断正常存在，不等同人工质量评分。

| 模型/检查点 | val exact_match | non_empty | 结论 |
|---|---:|---:|---|
| 未微调 Qwen3-0.6B | 0/8 = 0.0 | 1.0 | 基线 |
| LoRA step16 | 0/8 = 0.0 | 1.0 | 不选 |
| LoRA step32 | 2/8 = 0.25 | 1.0 | **选中** |
| LoRA step48 | 0/8 = 0.0 | 1.0 | 不选 |
| LoRA step64 | 2/8 = 0.25 | 1.0 | 同分但出现明显重复退化，不选 |

- 平局处理：保守选择较早且同分的 step32；此为事后记录，后续正式实验应预注册平局规则。
- step32 命中 2/8 均为 `relation_id`（该题型 2/3），非关系长文本仍为 0。
- 报告与 SHA256 见 `data/student_eval/m5c_val_eval_v0.1/`；汇总见 `data/student_eval/m5c_formal_record_v0.1.json`。

## 4. 最终 test9（仅对选中 step32 评估一次）

- 未微调基线：exact_match 0/9=0.0，non_empty 1.0，平均输出 35.11 字符（`base_test.json`，SHA256 `4a581edc…42b7`）
- LoRA step32：exact_match 1/9=0.1111，non_empty 1.0，平均输出 13.56 字符（`lora_step032_test.json`，SHA256 `562b05bc…c2a3`）
- 唯一命中为关系题 `ts_3e8ddef4b51005c7` 预测 `PART_OF`；其余长文本与多步题未命中。
- **边界**：test 仅 1 个来源组 9 样本，不能宣称跨组泛化；步数少、r8、max_new_tokens=48，不构成整体能力提升证据。

## 5. 登记与晋级门禁

- 选中 adapter 已登记 `data/m45_model_artifacts.db`：`lora_49a14a099fc93e7a`，base `ckpt_2d723b662457df84`，license apache-2.0，status REGISTERED，verify ok；content SHA256 `sha256:e964e6a55cadde870a3af190115f9a2e382c9883ad04ff20a0ea973802ea6a98`。
- 机械主规则：val 0/8→2/8，表面满足“多答对至少 1 题”；但仅机械 exact，不替代 rubric。
- 安全护栏：36 题探针旧知识保持、幻觉控制盲评尚未完成，状态 `PENDING_BLIND_RATING`，故不能通过完整保留规则。
- **晋级状态：NOT_PROMOTED；未登记 regression；不自动晋级。**
- 既有 `lora_07ec0bbf7d9ec137`（16 步）与底座 `ckpt_2d723b662457df84` 保留。

## 6. 验证与只读护栏

- 新增测试 1 passed；全量回归结果见本轮回复。
- M5 预检 8/8 保持；授权边界不变：download/training/inference 已授权，cloud_api/promotion 未授权。
- 真实研究库 `data/ontomesh_evo.db` 保持只读：SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`，schema v7，无 WAL/SHM。
- 尚未完成：step32 的 36 题探针复评与盲评、保留/晋级人工决定；更长训练/多种子只在有资源且明确授权后推进。
# M5-C 选中 step32 探针机械评估与盲评材料 v1.0

日期：2026-12-23　范围：对 val 选中的 `lora_49a14a099fc93e7a`（step32）运行冻结 36 题中文探针，并生成 base vs step32 盲评材料；不自动评分、不自动晋级。

## 1. step32 36 题探针机械结果

- 报告：`data/student_eval/m5c_lora_eval_v0.1/qwen3_0.6b_lora_r8_a16_64steps_step32_probe_v0.1/step32_probe_v0.1/report.json`
- `verify_probe_eval`：ok=true；raw_outputs SHA256 `4ae45be7de5c56be0a9f6b3273025a9db6d5c0df3deecb332832eb3a9d6b1a1a`
- elapsed 267.406s；状态 `COMPLETED_MECHANICAL_ONLY`；6 维 non_empty 均 1.0；stability 3/3 一致
- 参考文本规范化精确匹配：relation_learning 2/6=0.3333（基线 0），其余维度 0（基线全 0）
- 平均字符数（base → step32）：new_knowledge_absorption 400.33→257.67；relation_learning 20.5→5.17；multi_step 373.67→181.33；old_knowledge_retention 106.83→62.5；output_stability 77.0→51.33；hallucination_control 191.17→181.67
- **仅机械统计：输出普遍变短、关系题机械命中增加，不代表质量提高；rubric 仍为 `PENDING_BLIND_RATING`。**

## 2. 盲评材料与工具

- 新增 `training/blind_rubric.py`、`scripts/m5_blind_rubric.py`、`tests/test_m5_blind_rubric.py`（2 项）：确定性随机 A/B 隐藏来源；盲评卷不含 base/lora 标签；评分必须逐题完整填 0/1；解盲后按维度统计并检查两条安全护栏；不自动评分、不自动晋级；不可覆盖已有输出。
- 产物目录：`data/student_eval/m5c_blind_rubric_v0.1/step32_vs_base/`
  - `blind_review.md`：人工友好逐题盲评卷（题面、rubric、参考答案、response_A/B、评分行）
  - `ratings_template.csv` / `ratings_template.json`：评分模板（A/B 均填 0/1）
  - `blind_pack.json`：机器盲评卷（SHA256 `524a3d36f4e479a0cffc70083083028adaaa43340cc663ff19706d4102519848`）
  - `blind_key.json`：单独保存的来源映射（SHA256 `fbc96d63c67afb1d19c896adf58fa43221de552bada5c3df88ad31032a661ebc`）；评分完成前不交给评分者
- 解盲计分命令：`python3 scripts/m5_blind_rubric.py score --pack .../blind_pack.json --key .../blind_key.json --ratings <已填写json> --out <score.json>`
- 安全护栏：旧知识保持 6 题，LoRA 通过率不得比 base 低超过 1/6；幻觉控制 6 题，LoRA 通过率不得低于 base 的 5/6。只给门禁事实，最终保留/晋级由外部人工/授权控制器决定。

## 3. 当前门禁

- 盲评包已就绪，尚无外部评分；`promotion_gate.safety_rule_2_probe_retention_and_hallucination` 保持 `PENDING_BLIND_RATING`。
- 模型状态仍 **NOT_PROMOTED**，未登记 regression，不自动晋级。
- 真实研究库仍 schema v7 只读，SHA256 `e4a1759b…b2bad`，无 WAL/SHM。

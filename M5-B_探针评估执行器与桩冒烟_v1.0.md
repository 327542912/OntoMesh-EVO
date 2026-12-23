# M5-B/M5-C 中文探针评估执行器与协议桩冒烟 v1.0

日期：2026-12-23　范围：M5-B 未微调基线评估 / M5-C LoRA 前后对照的评估执行器（CPU 可做部分）。未下载/加载 Qwen 权重、未产生真实模型基线；本轮运行是确定性桩冒烟，**不是模型评估结果**。

## 1. 实现
- `training/probe_eval.py`
  - `ProbeModelAdapter` 协议：`adapter_id`、`is_real_model`、`generate(prompt, enable_thinking=False, do_sample=False, max_new_tokens=256)`。
  - `DeterministicStubAdapter`（`adapter_is_real_model=false`，仅验证协议，输出不可用于质量/基线结论）。
  - `run_probe_eval`：强制冻结探针文件 `FROZEN_FOR_M5_PREP` 恰 36 题且 id 唯一；按 `decoding_protocol` 固定 greedy / `enable_thinking=False` / `max_new_tokens=256` 逐题调用；输出目录非空拒绝覆盖。
    - `raw_outputs.jsonl`：逐题保存 prompt、原始/规范化输出、字符长度、非空、参考文本规范化精确匹配（描述性）、`human_rubric_rating=null`。
    - `report.json`：探针文件 SHA256、adapter 标识与 `adapter_is_real_model`/`baseline_valid`、耗时、按 6 维度机械统计（n/non_empty_rate/avg_chars/normalized_exact_match_reference_rate，rubric 标 `PENDING_BLIND_RATING`）、`output_stability` 3 个重复组规范化一致率（严格两次规范化输出完全一致）、不设任何跨维度总分、`no_single_total_score=true`、`human_rubric_pending=true`、raw SHA256。
  - `verify_probe_eval`：校验 report 格式、raw_outputs SHA256、36 行且 probe_id 无重复。
- `scripts/m5_probe_eval.py`：`run --adapter stub ...` / `verify`（当前只开放 stub；真实模型适配器接入后 `is_real_model=true` 才可作基线）。
- `tests/test_m5_probe_eval.py`（4 项）：36 行/6 维 n=6/3 重复组稳定且无总分；非确定性输出稳定率 0；覆盖拒绝/坏探针/非字符串输出拒绝；raw 篡改检测。

## 2. 协议桩冒烟产物 `data/m5_plan/probe_harness_stub_smoke_v0.1/`
- `adapter_id=stub-deterministic-v1`，`adapter_is_real_model=false`，`baseline_valid=false`
- 36 行 raw_outputs，SHA256 `3f4457cd3ce35de0786555c162eb02628d3faefe3f4755ad23539697846b5151`
- 6 维度各 n=6；重复组 3/3 一致（确定性桩自然一致），耗时约 0.0s
- verify：`ok=true`
- **明确限定**：这是评估执行器协议/留档/校验的冒烟，不表示 Qwen 或任何模型的基线表现，也不能用于质量判断。

## 3. 验证与边界
- 新增测试 4 passed；全量 **531 passed in 90.77s**；M5 预检 **8/8 PASS**。
- 真实研究库 SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（schema v7、只读、无 -wal/-shm）未变。
- Qwen3-0.6B 权重未下载/未加载；未微调基线仍未运行；正式 LoRA 训练/评估/晋级未启动。真实基线与 LoRA 前后对照需在权重到位后接入真实 adapter 重新生成独立 run。

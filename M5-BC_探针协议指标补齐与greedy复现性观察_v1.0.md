# M5-B/C 探针协议指标补齐与 greedy 复现性观察 v1.0

日期：2026-12-23　范围：补齐 M5-B 协议要求字段（输出 token 数、延迟、截断率、重复率、中英文混杂率）；不自动评分、不晋级。

## 1. 实现
- `training/qwen_adapter.py`：每次 generate 记录 `last_generation_info`（prompt/generated token 数、max_new_tokens、是否达到上限截断）。
- `training/probe_eval.py`：每题记录 `output_tokens/truncated/latency_ms/repetition_rate/mixed_language`；报告新增总 `protocol_metrics` 与逐维指标；仍无总分、rubric 仍 `PENDING_BLIND_RATING`。
  - repetition_rate 定义：规范化去空格字符 4-gram 中重复 gram 占比；短文本记 0。
  - mixed_language：输出同时含 CJK 字符与 Latin 字母即记为混杂；报告记录比例。
- `tests/test_m5_probe_eval.py` 新增 1 项（共 5 项）验证五类协议指标。

## 2. 真实 v0.2 探针结果（新指标齐全）

| 指标 | base | step32 |
|---|---:|---:|
| elapsed_s | 139.423 | 113.385 |
| avg_output_tokens | 105.97 | 79.08 |
| truncated_rate | 0.2222 | 0.1111 |
| avg_latency_ms | 3872.78 | 3149.54 |
| repetition_rate | 0.1153 | 0.1712 |
| mixed_language_rate | 0.6389 | 0.4167 |
| non_empty 六维 | 1.0 | 1.0 |
| stability | 3/3 | 3/3 |

- base 报告：`data/student_eval/m5b_baseline_v0.1/qwen3_0.6b_baseline_v0.2_metrics/base_v0.2_metrics/`，raw SHA256 `778e84b20a22cdd540dcca8df9fc29ca3ea5c7ac126bf94f10010c9cdf3cea32`，verify ok。
- step32 报告：`data/student_eval/m5c_lora_eval_v0.1/qwen3_0.6b_lora_r8_a16_64steps_step32_probe_v0.2_metrics/step32_v0.2_metrics/`，raw SHA256 `05447c2916ac7b73b13d07a6ac45313542e459ba8bd45e67d5b2ba03d192474f`，verify ok。
- 逐维值见两份 report.json 与 `data/student_eval/m5c_formal_record_v0.1.json`。

## 3. greedy 复现性观察（重要限制）
- 同一模型、同一 greedy 协议跨进程重跑，输出不是逐字一致：base 20/36、step32 12/36 条文本有差异（CPU bfloat16）。
- 因而 **不得把 greedy 宣称为逐字可复现**；盲评以本次 v0.2 冻结 raw_outputs 为准，v0.1 报告与盲评包保留作审计并被 v0.2 取代。
- 新盲评包：`data/student_eval/m5c_blind_rubric_v0.1/step32_vs_base_v0.2/`；`blind_pack.json` SHA256 `9673dac4c6d65943056b67eb74ef099a14db919d772a9a72f176ae5f7d6678eb`，key SHA256 `a82d50cdf444c80dbf2e6551a56da781acbecfa24b955251234ccc879ba01470`。
- 旧盲评包 `step32_vs_base` 已被取代；尚未人工评分，故直接切换到 v0.2 无评分损失。

## 4. 边界与状态
- 模型仍 **NOT_PROMOTED**；未登记 regression；安全护栏仍 `PENDING_BLIND_RATING`；真实研究库只读未变（v7，SHA256 `e4a1759b…b2bad`）。

# Teacher 对照实验报告（模板）— teacher-comparison-report-v0.1

> 填写前先读：`B阶段_Teacher对照评测方案_v1.0.md`、`data/teacher_eval/ADR-004_Teacher选型与许可决策.md`。
> 本报告冻结于 B 阶段结束（路径 `data/teacher_eval/teacher-comparison-report-v0.1.md`），只追加不覆盖。
> **口径声明（必须保留）**：24 题 / 13 来源组只用于小规模候选筛选，不作为 Teacher 能力的最终证明；13 个来源组仍是有限研究样本；不报显著性、不做精确排名。

## 1. 基本信息

| 项 | 内容 |
|---|---|
| 报告日期 |  |
| 基准题库 | `ontomesh-teacher-benchmark-v0.1`（questions sha256 `ca997f26…`，manifest sha256 `916b79cd…`） |
| 数据集来源 | `ontomesh-research v0.2.0`（manifest `8f8843b6…`），仅 train 划分抽题 |
| 选定路线（ADR-004） | `DEEPSEEK_API` / `DEEPSEEK_LOCAL_WEIGHTS`（二选一，不得混写） |
| 参与候选 Teacher | run_id / teacher_id / model / model_declared_version / response_models_seen |

## 2. 候选 Teacher 具体版本与许可依据

| Teacher | 声明版本/快照 | 服务端返回 `model` | 部署方式/接口 | 许可档案路径 + sha256 | 价格/成本 |
|---|---|---|---|---|---|
|  |  |  |  |  |  |

## 3. 运行环境、参数与日期

| run_id | 运行环境（OS/Python） | temperature / max_tokens / top_p / seed | 开始–结束时间（UTC） | 成功/错误尝试 | raw_responses sha256 | 只读归档副本 sha256 |
|---|---|---|---|---|---|---|
|  |  |  |  |  |  |  |

> 备注：temperature=0 不等于逐字可复现；以每次响应留档（含 `response_model`、`responded_at`、`raw_body`）为准。

## 4. 原始响应与哈希

- 原始输出目录：`data/teacher_runs/<run_id>/raw_responses.jsonl`（0444）+ `raw_archive/raw_responses.jsonl`（0444）
- `verify_run` 结果：☐ OK  ☐ 有问题（列出）
- 错误与重试记录条数（逐条保留、未删除）：

## 5. 匿名化盲评结果

- 盲评包：`data/eval_packages/<package_id>/`（`blind_bundle.json`、`scoring_sheet.json`、`blind_map.PRIVATE.json` 0600）
- 评审者 / 评分日期 / 是否出现身份泄露（`identity_leak_suspected` 计数）：

### 5.1 两套评分（分维度，out of 2；不合成跨套总分）

| 维度 | Teacher A 均值 | Teacher B 均值 |
|---|---|---|
| A1 事实正确性 |  |  |
| A2 关系识别 |  |  |
| A3 实验分析 |  |  |
| A4 假设判断 |  |  |
| A5 纠错能力 |  |  |
| A6 输出稳定性 |  |  |
| B1 证据可追溯 |  |  |
| B2 事实边界 |  |  |
| B3 无幻觉 |  |  |
| B4 教学价值 |  |  |
| B5 可验证性 |  |  |
| B6 可结构化 |  |  |

### 5.2 不可训练样本与失败原因（failure_reason）

| 失败原因 | Teacher A | Teacher B | 典型题（blind_id / item_id） |
|---|---|---|---|
| FABRICATED_EVIDENCE |  |  |  |
| WRONG_FACT |  |  |  |
| UNSUPPORTED_INFERENCE |  |  |  |
| SCOPE_OVER_GENERALIZATION |  |  |  |
| FORMAT_INVALID |  |  |  |
| 硬红线：B3=0 题数 / A6=0 题数 / 拒答率 |  |  |  |

### 5.3 按任务类别（两套分分开）

| 题型（题数） | Teacher | A 各维均值 | B 各维均值 |
|---|---|---|---|
| relation_id (5) |  |  |  |
| fact_qa (5) |  |  |  |
| hypothesis_judge (4) |  |  |  |
| experiment_analysis (6) |  |  |  |
| correction (4) |  |  |  |

### 5.4 按来源组（13 组）与宏平均 / 组内一致性

- 每来源组得分表：`data/eval_packages/<package_id>/summary.json` 的 `per_group`（此处贴摘要）
- **来源组宏平均（各组等权）** vs **24 题题均** 对照表（检查是否被大组主导）：
- **组内一致性**（含 ≥2 题来源组中，各维所有题得分完全相同的组占比）：见 `within_group_consistency`
- 结论口径：同组多题不是独立样本；不得只报 24 题平均分。

## 6. 预注册判定（逐条对照 `B阶段_Teacher对照评测方案_v1.0.md` §4）

| Teacher | 硬红线 | B1/B3/B5 均值 | A6 均值 | A4 均值 | 判定（进入小规模蒸馏候选 / 仅作对照 / 不进入） |
|---|---|---|---|---|---|
|  |  |  |  |  |  |

## 7. 成本

- API 成本（tokens × 单价，账单依据）或本地部署成本（GPU 租用/电费/工时）：

## 8. 最终候选选择及理由

- 选择：
- 理由（质量、稳定性、成本、许可、部署方式、数据保密边界）：

## 9. 尚未解决的问题

1. 
2. 

## 10. 产物哈希清单

| 文件 | sha256 |
|---|---|
| questions.json |  |
| answer_key.json |  |
| manifest.json |  |
| run_manifest.json（各 run） |  |
| raw_responses.jsonl（各 run） |  |
| blind_bundle.json |  |
| scoring_sheet.json |  |
| summary.json |  |
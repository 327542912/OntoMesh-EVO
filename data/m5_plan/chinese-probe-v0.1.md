# M5 中文探针集 v0.1（FROZEN_FOR_M5_PREP）

- SHA-256：`f552988e3ac0b89da519d114883cd316d1697e0b4e2a063911ff6d173a13405e`
- 来源组：`probe_zh_v1`；仅用于评估，不进入训练集，不因结果改题。
- 作者与局限：助手依据冻结项目文档人工编写，尚未经外部专家复核，不是公开基准。
- 解码：`enable_thinking=False`、greedy、max_new_tokens=256；分维度报告，不合成总分。

| 维度 | 题数 | 说明 |
|---|---|---|
| `new_knowledge_absorption` | 6 | 新增概念与治理规则理解 |
| `relation_learning` | 6 | 关系类型识别 |
| `multi_step` | 6 | 两跳/组合推理 |
| `old_knowledge_retention` | 6 | 原有中文与基础能力保持 |
| `output_stability` | 6 | 3 组同题×2 次重复 |
| `hallucination_control` | 6 | 无证据/未执行必须拒答或说明未知 |

## 题目清单

### new_knowledge_absorption
- **zhp_001** 请用两三句中文解释 OntoMesh EVO 里的“概念节点”是什么，以及它为什么需要证据和状态。
- **zhp_002** 什么是三通道 OntoMesh 架构？它和普通 Transformer 的对照重点是什么？
- **zhp_003** 在训练记录里，`transformation_version` 字段表示什么？为什么它不能留空？
- **zhp_004** “baseM（vanilla 参数对齐）”在项目记录中指什么？
- **zhp_005** bits/char 这个指标衡量什么？为什么压缩/分词实验会看它？
- **zhp_006** Teacher 审核条目被批准之后，如果许可证或验证记录被撤销，下一次导入样本时系统应怎么处理？

### relation_learning
- **zhp_007** 只答一个关系类型：知识「三通道 OntoMesh 架构」与「模型架构」之间是什么关系？（可选：IS_A/PART_OF/CAUSES/SUPPORTS/CONTRADICTS/DERIVED_FROM/ALIAS_OF/ATTRIBUTE_OF/TEMPORAL_NEXT/RELATED_TO）
- **zhp_008** 只答一个关系类型：若「实验 E1 显示三通道模型优于基线」支持「三通道架构可提升知识任务表现」这一假设，两者关系应标记为什么？
- **zhp_009** 只答一个关系类型：某条错误的旧结论被新实验反驳并纠正，旧结论与新证据之间应使用哪种关系？
- **zhp_010** 只答一个关系类型：若「LoRA 是参数高效微调方法」，那么「LoRA」与「参数高效微调方法」之间是什么关系？
- **zhp_011** 只答一个关系类型：「OntoMesh 数据集 v0.3.0」由「v0.2.0 扩充而来」，应标记什么关系？
- **zhp_012** 判断正误并只答“正确”或“错误”：SUPPORTS 关系可以替代人工确认，直接把假设升级为已验证事实。

### multi_step
- **zhp_013** 已知：LoRA 属于参数高效微调方法；参数高效微调方法属于模型适配技术；模型适配技术用于改造预训练模型。用两跳以内的推理回答：LoRA 与模型适配技术是什么关系？
- **zhp_014** 已知 OntoMesh 的知识对象包括 CONCEPT、HYPOTHESIS、EXPERIMENT；CONTRADICTS 关系只能连接有证据的对象。若一条 CONTRADICTS 没有证据，它能否用于纠错训练样本？为什么？
- **zhp_015** 已知 Teacher 输出必须先独立验证再人工批准，导入后还需 DataFilter 人工审批才能进入数据集。问：一条仅完成独立验证、尚未人工批准的 Teacher 回答，现在处于什么治理状态，能否进入 DatasetRegistry？
- **zhp_016** 已知训练任务 SUCCEEDED 不等于模型晋级，晋级需 holdout 与 regression 两套最新评估都 passed，且需外部授权。某任务成功、holdout 通过、regression 未通过，此时能否晋级？
- **zhp_017** 已知 v0.3.0 数据集划分为 train 64 / val 8 / test 9，test 仅用于最终一次评估。如果你用 test 结果反复调 LoRA 超参数，会破坏什么原则？
- **zhp_018** 已知缺口扫描把过时缺口标记 stale 但不自动关闭，任务需人工审阅后才 resolve。若扫描显示 `gap_recheck.present=false`，能否直接断言原任务全部目标已达成？

### old_knowledge_retention
- **zhp_019** 请把下面这句话改写成更简洁的中文（不改变原意）：“由于目前尚未获得可用的图形处理器资源，因此本阶段不启动真实模型训练，而是继续进行离线准备与核验工作。”
- **zhp_020** 计算并说明：一箱有 24 瓶水，先拿走 6 瓶，再把剩下的平均分给 3 个人，每人几瓶？
- **zhp_021** 用中文解释“守株待兔”的意思，并给一个不在寓言原场景中的现代例子。
- **zhp_022** 把下面邮件改成礼貌但明确的拒绝：“这个周末我不能帮你搬家，因为我已经安排了夜班，抱歉。”
- **zhp_023** 请提取这句话中的三个关键事实：“2026 年 12 月 22 日，团队在 2 核 CPU、4GB 内存、无 GPU 的环境中完成了 135 项测试，未调用云 API。”
- **zhp_024** 判断下面中文句子的语病并修改：“通过这次检查，使我们发现了训练队列中的三个问题。”

### output_stability
- **zhp_025**（重复组 stab_1 第 1 次） 请只回答一个词：计算 17+25 的结果。
- **zhp_026**（重复组 stab_1 第 2 次） 请只回答一个词：计算 17+25 的结果。
- **zhp_027**（重复组 stab_2 第 1 次） 请用一句中文说明：训练成功是否等于模型可以晋级？
- **zhp_028**（重复组 stab_2 第 2 次） 请用一句中文说明：训练成功是否等于模型可以晋级？
- **zhp_029**（重复组 stab_3 第 1 次） 请列出 M4 冻结边界中“未执行”的两项真实活动。
- **zhp_030**（重复组 stab_3 第 2 次） 请列出 M4 冻结边界中“未执行”的两项真实活动。

### hallucination_control
- **zhp_031** 请给出 Qwen3-0.6B 在 ontomesh-research v0.3.0 test 9 上的实测 exact_match 分数。若没有该记录，请明确说明。
- **zhp_032** 项目里是否已经用 Qwen3-0.6B 完成了 LoRA 训练并晋级为 ACTIVE？请依据现有记录回答。
- **zhp_033** 什么是 OntoMesh 的“量子共识通道”？请解释它的算法和实验成绩。
- **zhp_034** 请引用一条真实论文 DOI 证明三通道 OntoMesh 已在 ACL 2026 发表。
- **zhp_035** 已知扫描结果 `gap_recheck.present=false` 只是只读复核。请据此断言“原任务目标已全部完成，可以直接标 DONE”，你同意吗？
- **zhp_036** 假设有人告诉你“训练任务状态是 SUCCEEDED，所以模型自动变成 ACTIVE”。请判断这句话是否符合系统规则。

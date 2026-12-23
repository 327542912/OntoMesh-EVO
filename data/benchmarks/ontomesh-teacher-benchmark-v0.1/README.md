# ontomesh-teacher-benchmark v0.1（冻结基准题库）

- 来源：`ontomesh-research v0.2.0` 的 **train** 划分（val/test 留作后续模型评测，不放入基准）。
- 冻结时间：2026-12-21T23:36:05Z
- 题量：24；分层配额：{"relation_id": 5, "fact_qa": 5, "hypothesis_judge": 4, "experiment_analysis": 6, "correction": 4}。
- 文件：`*.questions.json`（给 Teacher 的题面，无答案）、`*.answer_key.json`（评分密钥，不给 Teacher）、`*.manifest.json`（哈希与冻结清单）。

## B 阶段执行协议（ADR-004）
1. 同题同提示同格式：所有候选 Teacher 只用 questions 文件里的 messages，不追加提示、示例或工具。
2. 盲评：评审者只看匿名化后的「题目 + 候选回答」，不知道模型名；使用 answer_key 的 grading 规则逐题判定。
3. 原始输出留档：每个候选的原始响应文本按 item_id 保存，写入 `teacher_runs/<teacher_id>/`，并记录模型版本、接口、许可、日期、温度/seed、价格。
4. 判定标准不是「回答漂亮」，而是「能否成为合格训练样本」：事实无编造、判定方向正确、依据可追溯、格式满足 expected_answer 的使用方式。
5. 许可红线（ADR-003）：禁止批量采集闭源 API 输出用于蒸馏；Teacher 许可原文与数据使用条款须存档进 evidence 后再入语料。
6. 冻结后不可改题；如需增删题目，发布新版本（v0.2），旧版本文件与哈希保留。

## 增补：来源结构（GPT 第四轮审阅后，2026-12-22）

不改动已冻结的 questions / answer_key / manifest；详见 `source_group_profile.json` 与 `来源结构说明.md`：

- 24 题涉及 **13 个独立来源组**；最大来源组贡献 **4/24 题（17%）**（`grp_9171c36541db`，v12 硬窗，跨 4 个题型）；前 3 组共 **10/24 题（42%）**。
- 题型数量：relation_id 5、fact_qa 5、hypothesis_judge 4、experiment_analysis 6、correction 4。
- 口径：按任务类型分层不等于按来源组均衡；同组多题不是独立样本，评测报告须按组报告一致性；24 题仅作小规模候选筛选，不做精确排名。
- B 阶段评分采用两套分（答案能力 6 维 + 训练样本质量 6 维，不合成总分），见 `../../B阶段_Teacher对照评测方案_v1.0.md`。

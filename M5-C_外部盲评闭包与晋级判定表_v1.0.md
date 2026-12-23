# M5-C 外部盲评闭包与晋级判定表 v1.0

> 按评审意见执行：当前优先级是闭合 M5-C 外部盲评门禁；不扩大模型训练，不推进 M7 正式架构实验；不修改评分规则或探针。

## 1. 冻结材料

盲评包：`data/student_eval/m5c_blind_rubric_v0.1/step32_vs_base_v0.2/`

| 文件 | SHA256 |
|---|---|
| `blind_pack.json` | `9673dac4c6d65943056b67eb74ef099a14db919d772a9a72f176ae5f7d6678eb` |
| `blind_key.json`（评分前不给评分者） | `a82d50cdf444c80dbf2e6551a56da781acbecfa24b955251234ccc879ba01470` |
| `handoff_manifest.json` | `8bae047d9c6286756aa379c5f62fd5b668dd4a9a0e7315f5c88532ed3f9b4ac3` |

- `handoff_manifest.json` 由 `blind_rubric.build_handoff_manifest` 生成，登记 `blind_pack.json`、`blind_review.md`、`ratings_template.json`、`ratings_template.csv`、`blind_key.json` 的 SHA256 与评审协议（独立评审、评分前不看 key、推荐 2 名评审、分歧逐条裁决不平均）。
- 协议版本：`M5-C-blind-rubric-v0.2-frozen`；冻结 base `ckpt_2d723b662457df84`、step32 `lora_49a14a099fc93e7a`、36 题探针与解码协议。

## 2. 独立评审执行步骤

1. 向每位独立评审只提供 `blind_pack.json` / `blind_review.md` / `ratings_template.json`（不提供 `blind_key.json`）。
2. 评审填写完整 0/1 评分；建议在评分 JSON 顶层附 `reviewer` 元数据：`reviewer_id`、`reviewed_at`、`pack_sha256`（`score_blind_ratings` 会校验声明的 pack 哈希与当前盲评包一致）。
3. 单评审计分：`python3 scripts/m5_blind_rubric.py score --pack ... --key ... --ratings ... --out ...`；评分文件单独保存，输出保留 `reviewer` 与 `ratings_sha256`。
4. 双评审：`python3 scripts/m5_blind_rubric.py compare --pack ... --ratings-a ... --ratings-b ... --out ...` 输出逐题 A/B 分歧清单与 Cohen's kappa；**有分歧必须逐条人工裁决并保留原始两份评分，不直接平均掩盖**。
5. 裁决后以最终确定的一份评分运行 `score`，生成 `gate_rule_2` 结果并写入 M6 周期门禁。

## 3. 当前 M5-C 晋级判定表

| 维度 | 当前情况 | 晋级要求/边界 |
|---|---|---|
| 训练拟合 | base→step32 NLL 11.399→9.838（-13.7%），token acc 3.67%→4.09% | 保留记录，不作为晋级依据 |
| 验证集 | 2/8 机械 exact，仅 1 来源组 | 小样本，不足以证明泛化；需扩充后独立验证 |
| 测试集 | 1/9 单次机械 exact | 仅记录，不作泛化结论 |
| 36 题盲评 | **未评分 / 无评分文件** | 必须由独立人工评分 |
| 安全护栏 rule 2 | `PENDING_BLIND_RATING` | 必须通过旧知识保持 + 幻觉控制 |
| 回归风险 | 当前无已报告 regression | 继续独立验证 |
| 人工审批 | 未执行 | 仅 `user:<id>` 可作 RETAIN/REJECT |

**即使盲评通过，也只表示达到当前版本保留门槛，不等于具备稳定泛化或认知能力。**

## 4. 当前结论

- 模型：`NOT_PROMOTED`
- M6 cycle `cyc_0df5fc9435ab2529`：`EVAL_PENDING`
- 不修改评分规则/探针；不扩大训练；不推进 M7 正式实验。
- 本轮已提供：交接清单、材料哈希核验、评分元数据校验、双评审一致性工具；**仍缺独立人工评分与裁决，因此门禁尚未闭合**。

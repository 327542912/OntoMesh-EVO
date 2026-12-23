# M5-C 外部盲评执行包说明 v1.0

> 面向独立评审人员/独立控制器的最小执行说明。当前仍未收到任何真实评分，状态保持 `PENDING_BLIND_RATING` / `NOT_PROMOTED` / `EVAL_PENDING`。

## 1. 给评审人员的材料（不得提供 key）

目录：`data/student_eval/m5c_blind_rubric_v0.1/step32_vs_base_v0.2/`

- `blind_review.md`（逐题 rubric/A/B 回答）
- `blind_pack.json`（机器可读）
- `ratings_template.json`（唯一需填写的评分文件）
- `ratings_template.csv`（备用表格）
- `handoff_manifest_v1.1.json`（冻结时间 `2026-12-23T07:16:23Z` 与 SHA256 清单）

**不要**向评审提供 `blind_key.json`。

## 2. 评分文件要求

- 36 题全部填写，A/B 各为整数 0 或 1；禁止 bool、空值、重复/漏题。
- `reviewer` 必须包含：`reviewer_id`（非 model/teacher/auto/trainer/evaluator）、`reviewed_at`（带时区 ISO8601，且晚于冻结时间）、`pack_sha256`（当前 pack SHA256 `9673dac4…78eb`）。
- 推荐两名独立评审：分别提交评分后运行 `compare`；有分歧必须逐条人工裁决，不直接平均；裁决后保留原始两份评分与裁决记录。

## 3. 验签与计分（独立控制器执行）

1. 独立控制器核验评审身份并登记其 Ed25519 公钥到 `data/m6_cycles/reviewer_public_keys_v0.1.json`（当前为空模板，不得预先伪造登记）。
2. 评审用自己保存的私钥对评分文件签名（私钥不进入本仓库）：
   `python3 scripts/gate_audit_cli.py sign-file --payload ratings.json --private-key reviewer_key.pem --out ratings.sig.json --signer reviewer:<id>`
3. 计分并强制验签/冻结时间/包哈希：
   `python3 scripts/m5_blind_rubric.py score --pack .../blind_pack.json --key .../blind_key.json --ratings ratings.json --out blind_score.json --handoff-manifest .../handoff_manifest_v1.1.json --signature ratings.sig.json --reviewer-registry data/m6_cycles/reviewer_public_keys_v0.1.json`
4. 双评审一致性：`compare --pack ... --ratings-a r1.json --ratings-b r2.json --out compare.json`。
5. 将 `gate_rule_2` 结果写入审计账本：先提交 `BLIND_RATING_SUBMITTED`（含 `ratings_sha256`），再按需记录 `BLIND_RATINGS_COMPARED` / `DISAGREEMENT_ADJUDICATED`，最后 `GATE_RULE_2_EVALUATED`（必须绑定同一 `ratings_sha256` 与 `score_sha256`）。门禁规则 2 通过后仅授权 `user:<id>` 可 RETAIN/REJECT。

## 4. 当前状态

- 公开模板、交接清单、签名/验签、双评审一致性、审计账本与授权清单均已就绪。
- **没有真实评审身份、公钥登记、评分文件或裁决记录**；因此不计算 gate_rule_2、不生成 RETAIN/REJECT、不修改模型/知识状态。

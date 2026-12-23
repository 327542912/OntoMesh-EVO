# M5-C / M6 可信度专项审查与门禁不可逆审计 v1.0

> 按评审意见只做可信度专项加固：不增加大功能、不扩大训练、不启动 M7 正式实验、不修改评分规则/探针、不自动决策。

## 一、五项细节检查与加固结果

| 检查项 | 结果 | 实现/证据 |
|---|---|---|
| 盲评身份 | 拒绝 `model:/teacher:/auto/trainer:/evaluator:` 作为 reviewer；双评审 `reviewer_id` 相同直接拒绝（检测同一人多身份）；**仍不把 JSON 声明当真实身份认证** | `blind_rubric._validate_reviewer_identity`、`compare_blind_ratings`；`declared_identity_verified=false` |
| 评分完整性 | 校验漏题/重复/顺序、非法分值（含 bool）、完整 36 题；pack SHA256 必须与当前盲评包一致；handoff manifest pack 哈希一致 | `score_blind_ratings`、`_validate_ratings_order`；测试 `test_blind_trust_checks.py` |
| 评分时间 | 要求 ISO8601 带时区（Z 或 ±HH:MM），统一换算 UTC；带 `handoff_manifest_path` 时评分时间早于材料冻结时间直接拒绝 | `_parse_aware_utc`；`handoff_manifest_v1.1.json` `frozen_at=2026-12-23T07:16:23Z` |
| 证据包 | 同时校验 manifest 自身规范哈希(`package_sha256`)、依赖文件 SHA256、manifest 文件自身 SHA256；篡改可检出 | `verify_cycle_evidence_package` 返回 `self_hash_ok`、`manifest_file_sha256`；测试 `test_m6_cycle_evidence.py` |
| 授权决策 | `record_human_decision` 可选 `authorized_approvers_path`，approver 必须在授权清单且为 `user:<id>`；决策文件不可覆盖；新增门禁审计账本终态后拒绝追加状态变更 | `training/continual_cycle.py`、`data/m6_cycles/authorized_principals_v0.1.json`、`training/gate_audit.py` |

## 二、门禁决策不可逆审计账本

新增 `training/gate_audit.py`，append-only JSONL 哈希链（每条含 `prev_hash`、`event_hash`、`event_id`，`verify_gate_ledger` 可检篡改）：

状态由事件派生，不直接覆盖旧状态：
`PENDING_BLIND_RATING → BLIND_RATING_COMPLETE → GATE_RULE_2_EVALUATED → RETAIN / REJECT`

强制顺序：
- `BLIND_RATINGS_COMPARED` 有 `requires_adjudication=true` 时，未记录 `DISAGREEMENT_ADJUDICATED` 前禁止 `GATE_RULE_2_EVALUATED`。
- `GATE_RULE_2_EVALUATED` 必须带 `gate_rule_2_overall_passed` bool 与 `score_sha256`。
- `HUMAN_DECISION_RECORDED` 仅允许授权 `user:<id>`；`RETAIN` 要求状态为 `GATE_RULE_2_EVALUATED` 且规则2结果 `true`；`REJECT` 可提前终止。
- 进入 `RETAIN/REJECT` 终态后拒绝追加状态变更事件，历史不可覆盖。

当前真实周期账本：`data/m6_cycles/v0.1/cyc_0df5fc9435ab2529/gate_audit_ledger.jsonl`，事件数 0，派生状态 **PENDING_BLIND_RATING**，哈希链校验通过（空账本 SHA256 `e3b0c442…b855`）。

## 三、当前证据包 v0.2

- `evidence_package_v0.2.json`，evidence_id **`evd_4c4b1089a6008179`**
- 文件 SHA256：`f3e5e66023e8534ed61d1a629b0cfc6c9ed48254bf83ca108d0e369ec49e7c60`
- 状态：**INCOMPLETE_EVIDENCE**（缺 `decision`、`next_state`），`human_decision_present=false`
- 校验：依赖文件全部通过、`self_hash_ok=true`、`manifest_file_sha256` 已记录。
- 新增安全证据引用：`handoff_manifest_v1.1.json`、授权审批人清单、空审计账本。

## 四、边界与剩余风险

- **身份认证边界**：SHA256 只证明内容未变；`reviewer`/approver 字段是声明身份 + 本地授权清单，不等于密码学签名。正式作为晋级依据前，后续可接入签名/可信身份认证。
- **未发生真实评分**：仍无独立评审提交评分，`gate_rule_2` 未计算；没有生成任何 RETAIN/REJECT。
- 保持 `NOT_PROMOTED`、`PENDING_BLIND_RATING`、`EVAL_PENDING`；不扩大训练、不启动 M7 正式实验。
- 新增测试：`tests/test_gate_audit.py`（2 项）、`tests/test_blind_trust_checks.py`（2 项）、`tests/test_m6_cycle_evidence.py`（2 项）、人工决策授权审批人 1 项；全量见最终输出。

# M5-C / M6 密码学评审安全验收 v1.0

> 按评审意见检查六个密码学边界并新增密钥生命周期/重放/独立性测试；仍未登记真实评审公钥、未收到真实评分，不生成 gate_rule_2 或 RETAIN/REJECT。

## 1. 六个边界与实现

| 边界 | 实现 |
|---|---|
| 签名载荷规范 | `training/review_signature.py` 定义 `ontomesh-review-signature/1`，对 envelope 做规范 JSON（UTF-8、键排序、无多余空白）后签名；覆盖 format/alg/key_id/reviewer_id/review_session_id/rating_schema_version/rubric_version/pack_sha256/rating_file_sha256/rating_file_size/signed_at_utc/controller |
| 算法降级 | 仅接受 `alg=Ed25519`；外层算法不一致/替换 RSA 等直接拒绝；不提供可切换弱算法分支 |
| Key 生命周期 | 公钥状态 `ACTIVE` 可验；`REVOKED`/`EXPIRED`/其他状态拒绝；`expires_at` 到期即使 status=ACTIVE 也拒绝；已有 `revoked_at` 保守拒绝；检查签名时间不晚于验证时间；**当前状态拒绝不等于删除历史记录** |
| Key 唯一性 | `load_reviewer_registry` 检查公钥指纹与 key_id 一致；同一公钥不得登记给两个 reviewer；同一 reviewer 不得登记多个公钥 |
| 重放攻击 | 签名绑定 `review_session_id`（由 pack SHA256 派生 `rs_<前16位>`）、`rating_schema_version`、`rubric_version`、`pack_sha256`、`rating_file_sha256`、`rating_file_size`；跨批次/跨 pack/错规则版本/篡改载荷均拒绝；拒绝旧版无批次绑定签名 `ontomesh-ed25519-signature/1` 用于评分 |
| 评审独立性 | `compare_blind_ratings` 除 reviewer_id 外：同一公钥签名 key_id 相同拒绝；两份评分文件字节相同（重复提交）拒绝；仍提示密码学签名不自动证明现实独立身份 |

## 2. 审计记录绑定

`gate_audit.py` 要求：
- `BLIND_RATING_SUBMITTED` 必须带 `reviewer_key_id` 与 `reviewer_registry_sha256`；
- `GATE_RULE_2_EVALUATED` 必须绑定同一 `ratings_sha256` 及相同 `reviewer_key_id` / `reviewer_registry_sha256`，否则拒绝。
这样公钥清单更新后仍可依据历史记录中的清单版本哈希重建验证依据。

## 3. 评审密钥生命周期测试（`tests/test_review_signature_lifecycle.py`）

| 场景 | 结果 |
|---|---|
| ACTIVE 公钥 + 正确签名 | 通过，验签并计分 |
| 不存在 key_id | 拒绝 |
| REVOKED / EXPIRED / PENDING | 拒绝 |
| expires_at 已过期（即使 status=ACTIVE） | 拒绝 |
| reviewer_id 与登记不匹配 | 拒绝 |
| 同公钥登记给两个 reviewer | 拒绝（公钥唯一性） |
| 两名评审使用同一公钥签名 | `compare` 拒绝 |
| 同一评分文件重复提交 | `compare` 拒绝 |
| 不同批次/错误 review_session_id / rubric_version / pack_sha256 重放 | 拒绝 |
| 修改 envelope 字段/篡改评分文件 | 拒绝 |
| 算法字段改为 RSA / 非 Ed25519 | 拒绝 |
| 旧版签名格式用于评分 | 拒绝 |

## 4. 当前状态

- `data/m6_cycles/reviewer_public_keys_v0.1.json` 仍为空模板，未登记真实公钥。
- 无真实评分、无裁决、无 `gate_rule_2`；账本仍 0 事件、派生 `PENDING_BLIND_RATING`，证据包仍 `INCOMPLETE_EVIDENCE`。
- 真实研究库仍 v7 只读；未训练、未启动 M7 正式实验、未部署 M8 服务。

# M5-C / M6 外部评审闭环当前审核包 v1.0

日期：2026-12-23（UTC）
状态：**待真实独立评审材料；未完成晋级闭环**

## 1. 当前门禁状态（实测）

| 项目 | 状态 |
|---|---|
| 真实研究库 | schema v7，只读；SHA256 `e4a1759b…b2bad` |
| 盲评包 | 已冻结，36 题，pack SHA256 `9673dac4…f6678eb` |
| 评审公钥登记表 | `{}`，尚无真实公钥 |
| 真实评分文件 | 无，仅存在模板 |
| 门禁账本 | `n_events=0`，`anchor_ok=true`，派生 `PENDING_BLIND_RATING` |
| 证据包 v0.3 | `INCOMPLETE_EVIDENCE`（缺 decision / next_state） |
| 模型晋级 | `NOT_PROMOTED` |
| M6 周期 | `EVAL_PENDING` |
| 授权主体 | `user:qiu`（仅最终 RETAIN/REJECT 授权，不等同独立评审） |

## 2. 审核材料及 SHA256

| 材料 | 路径 | SHA256 |
|---|---|---|
| 盲评包 | `data/student_eval/m5c_blind_rubric_v0.1/step32_vs_base_v0.2/blind_pack.json` | `9673dac4c6d65943056b67eb74ef099a14db919d772a9a72f176ae5f7d6678eb` |
| 盲评评分表 | `.../blind_review.md` | `0c550ee7cee4dea85bcd93f1c739b6cadd7a02d748d56f9bdd8ca24dc42f07c4` |
| 评分模板 | `.../ratings_template.json` | `ec2f2d4404938291b89604b0db67b17a86ce4583d138331998cbadca040d2c70` |
| 交接清单 v1.1 | `.../handoff_manifest_v1.1.json` | `afae411f3a996d41855adb6c0e2065d76d9874faef978e65b596c09fcc7155` |
| 公钥登记表 | `data/m6_cycles/reviewer_public_keys_v0.1.json` | `4c8d258f37334c3d123f57cb7e8c10cd45f1d51049b8e8477d393dc6e3b074fe` |

注：`blind_review.md` 可交独立评审填写评分；项目负责人 `user:qiu` 可用于审核格式与流程，但不能由本项目所有者充当两名独立外部评审之一，否则破坏独立性。

## 3. 密码学验收摘要（见专项文档）

- 评分签名：`ontomesh-review-signature/1`，仅 Ed25519，绑定批次/规则版本/评分文件哈希。
- 公钥生命周期：仅 ACTIVE 可验；REVOKED/EXPIRED/过期/revoked_at 拒绝。
- 公钥唯一性：同公钥不得登记多个 reviewer，同 reviewer 不得多公钥。
- 重放防护：跨 pack/跨 session/错 rubric/篡改均拒绝；拒绝旧格式无批次签名。
- 独立性：同 key 或相同评分文件字节拒绝双评审。
- 审计：`BLIND_RATING_SUBMITTED`、`GATE_RULE_2_EVALUATED` 记录并核对 `reviewer_key_id`、`reviewer_registry_sha256`。

## 4. 审核通过/继续所需真实材料

1. 两名独立评审各自的 Ed25519 公钥（私钥不交付、不进入仓库）。
2. 两份独立完成的 36 题评分 JSON（时间晚于冻结时间 2026-12-23T07:16:23Z）。
3. 两份 `ontomesh-review-signature/1` 签名文件。
4. 若存在分歧，逐题裁决记录。

收到后执行：验签→双评审一致性/κ→裁决→规则 2→门禁记账→证据包补全→提交 `user:qiu` 最终授权。

## 5. 验证基线

- 全量测试：564 passed in 101.39s
- M5 预检：8/8 PASS
- 门禁：`PENDING_BLIND_RATING`，账本 0 事件，锚校验通过

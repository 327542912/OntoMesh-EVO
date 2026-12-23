# M5-C / M6 三种可信度维度与验收清单 v1.0

> 评审意见要求区分工程可信度、评估可信度、治理可信度，三者不能互相替代。本轮补齐可选 Ed25519 分离签名/验证工具与门禁审计 CLI，并生成 v0.3 证据包；不启动训练或 M7 正式实验。

## 1. 三种可信度

| 维度 | 要回答的问题 | 当前状态 | 证据 |
|---|---|---|---|
| 工程可信度 | 代码是否按契约运行？数据是否完整？ | 已覆盖范围内通过；557→559 项测试 | 对抗测试、稳定读取、symlink/越界拒绝、证据包依赖哈希+自身哈希 |
| 评估可信度 | 模型是否经过独立、公平、可复现的评估？ | **未完成**：仍无独立人工盲评 | 盲评材料冻结、handoff v1.1、双评审一致性工具；等待外部评审 |
| 治理可信度 | 谁批准了什么？是否越权？历史能否被篡改？ | 本地审计/授权/终态不可覆盖已加固；**仍缺独立外部见证与生产私钥签名** | append-only 哈希链、head 锚定、授权审批人清单、Ed25519 签名工具、空账本外部锚 |

## 2. 可选 Ed25519 分离签名（`training/trust_signature.py`）

- 只提供 `generate_ed25519_keypair`（测试用）、`sign_file`、`verify_file_signature`；**不在仓库生成或保存生产私钥**。
- 签名文件记录 `alg=Ed25519`、`key_id`(公钥 SHA256 前16)、`payload_sha256`、`payload_size`、base64 签名、UTC 时间、signer 声明。
- 验证：载荷哈希不匹配→`PAYLOAD_HASH_MISMATCH`；公钥不匹配→`KEY_ID_MISMATCH`；签名错误→`INVALID_SIGNATURE`。
- 边界：签名证明持有对应私钥者签署该文件哈希；现实身份认证仍需独立密钥保管与公钥注册流程。
- CLI：`scripts/gate_audit_cli.py` 支持 `status`、`anchor`、`verify-anchor`、`sign-file`、`verify-signature`。

## 3. 门禁审计 CLI 当前真实输出

- ledger 校验 `ok=true`，`n_events=0`，`anchor_ok=true`
- 派生状态 **`PENDING_BLIND_RATING`**
- 外部锚 `data/m6_anchors/cyc_0df5fc9435ab2529/head_0.json`：SHA256 `c19c73c3…71e1`，`verify_against_anchor ok=true`
- 注意：当前锚点文件与账本在同一仓库，属于本地锚定，**不是独立控制器见证**。

## 4. 证据包 v0.3

- `data/m6_cycles/v0.1/cyc_0df5fc9435ab2529/evidence_package_v0.3.json`
- evidence_id：**`evd_b254a57ea7f2c4c2`**
- 文件 SHA256：`a46a9d42…e923`
- 状态：**INCOMPLETE_EVIDENCE**（缺 `decision`、`next_state`）
- 使用 `allowed_roots` + 稳定读取 + symlink/越界拒绝；已纳入 `handoff_manifest_v1.1.json`、授权审批人清单、空账本、账本 head、外部锚与门禁对抗测试报告。
- `verify_cycle_evidence_package`: `ok=true`、`self_hash_ok=true`。

## 5. 验收清单

| 验收项 | 状态 |
|---|---|
| 哈希链/并发/越权/证据包对抗测试 | 通过（`tests/test_gate_adversarial.py` 5 项） |
| 可选密码学签名基础设施 | 代码与测试通过（2 项）；生产私钥/独立公钥注册未建立 |
| 外部锚定接口与本地锚 | 已建立；独立控制器见证未建立 |
| 独立人工盲评 | **未完成** |
| 双评审分歧裁决（如双评审） | 未发生 |
| `gate_rule_2` 可复现可追溯结果 | 未生成（等待评分） |
| 人类授权 RETAIN/REJECT | 未发生 |
| 完整证据包（含 decision/next_state） | 未完成；v0.3 如实标 INCOMPLETE |

## 6. 当前冻结状态

`NOT_PROMOTED` / `PENDING_BLIND_RATING` / `EVAL_PENDING` / `INCOMPLETE_EVIDENCE`；不启动新训练、不推进 M7 正式实验、不修改真实研究库。

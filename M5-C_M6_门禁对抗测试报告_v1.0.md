# M5-C / M6 门禁对抗测试报告 v1.0

> 本轮不增加功能，只验证门禁自身能否被异常输入、文件操作、越权和并发追加绕过。真实状态继续保持 `NOT_PROMOTED` / `PENDING_BLIND_RATING` / `EVAL_PENDING` / `INCOMPLETE_EVIDENCE`。

## 1. 哈希链对抗测试（`tests/test_gate_adversarial.py`）

| 攻击/异常 | 结果 |
|---|---|
| 修改中间事件内容 | 拒绝：`event_hash_mismatch` |
| 删除中间事件 | 拒绝：下一条 `seq_mismatch`/`prev_hash_mismatch` |
| 调整事件顺序 | 拒绝 |
| 重复插入同一 `event_id` | 拒绝（`seq_mismatch`/`duplicate_event_id`） |
| 修改 `prev_hash` | 拒绝 |
| 截断最后一条事件 | 拒绝：`LEDGER_TRUNCATED_VS_HEAD`（head 锚定） |
| 复制旧账本片段拼接 | 拒绝 |
| 两个并发进程同时追加 | `fcntl.flock` 串行化；两事件均保留、`seq=[1,2,3]`、无丢失/分叉，哈希链校验通过 |

加固：
- `verify_gate_ledger` 增加 `seq` 连续校验、重复 `event_id` 检测、head 锚定文件（`*.head.json`，含 n_events/last_hash）截断检测；追加后 `fsync` 并原子更新 head。
- 提供 `write_ledger_anchor` / `verify_against_anchor` 外部锚定接口；真实空账本已生成外部锚 `data/m6_anchors/cyc_0df5fc9435ab2529/head_0.json`（n=0, last_hash=GENESIS, anchored_at=2026-12-23T07:24:12Z）。

## 2. 状态机越权测试

| 非法操作 | 结果 |
|---|---|
| 未评分时 `GATE_RULE_2_EVALUATED` | 拒绝（需盲评完成） |
| 双评审分歧未裁决执行规则2 | 拒绝（尚未裁决） |
| 规则2未通过执行 `RETAIN` | 拒绝 |
| `model:` / `auto` / `teacher:` 执行 `RETAIN` | 拒绝 |
| 不在授权清单中的 user 执行 `RETAIN` | 拒绝 |
| 不在授权清单中的 user 执行 `REJECT` | 拒绝（提前终止也必须授权） |
| 未提供授权审批人清单执行人工决定 | 拒绝（不能默认任何人可审批/终止） |
| 终态后追加状态事件 | 拒绝（历史不可覆盖） |
| `GATE_RULE_2_EVALUATED` 绑定旧/替换评分文件哈希 | 拒绝：必须与已提交 `ratings_sha256` 一致 |
| 评分 pack 哈希不匹配 / 盲评包替换 | 拒绝（`test_blind_trust_checks.py`） |
| 无授权清单的任意 user 提交 REJECT | 已收紧为拒绝 |

## 3. 哈希链信任边界（剩余风险，明确记录）

哈希链和 head 锚定只能防止/检测**账本内部被局部改写或被截断**；若攻击者能同时重写整份账本与本地 head/锚点，仍无法证明历史未被整体替换。正式治理需：
- 由独立控制器周期保存/见证最后 `event_hash`；
- 关键审批事件使用独立密钥签名；
- 记录账本版本与锚定时间，并接入可信身份认证。
当前 `write_ledger_anchor` 只提供锚定接口，**不宣称已实现独立外部见证或签名认证**。

## 4. 证据包边界加固（`training/cycle_evidence.py`）

| 检查 | 结果 |
|---|---|
| 路径穿越/越界 | 支持 `allowed_roots`，越界路径标 `INVALID` 不记 PRESENT；cycle/gate 路径越界直接拒绝 |
| 符号链接 | 任一路径组件为 symlink 或 resolve 变化即标 `INVALID`/拒绝 |
| 文件大小与内容一致 | 稳定读取：stat 前后一致、字节长度=size、二次读取 SHA256 一致，否则 `INVALID`/重试 |
| 缺失分类 | 区分 `MISSING`（父目录存在无文件）、`NOT_YET_CREATED`（父目录不存在）、`INVALID`（目录/链接/不可读/读取中变化） |
| 并发修改 | “读取字节→算哈希→复核 stat 与二次哈希”稳定快照策略，变动时重试最多 3 次后拒绝记录 |
| 自身哈希与依赖哈希 | `verify_cycle_evidence_package` 校验依赖文件哈希+大小+`package_sha256` 自身规范哈希，返回 `manifest_file_sha256` |

对抗测试覆盖：symlink 指向允许根外、越界路径、缺失/未创建/非法三状态区分、文件内容/大小变化导致校验失败。既有证据包 v0.1/v0.2 在新校验下仍通过。

## 5. 三种可信度当前状态

| 维度 | 状态 |
|---|---|
| 工程可信度 | 对抗测试与完整性校验已覆盖；可复现验证通过 |
| 治理可信度 | 哈希链/终态不可覆盖/授权清单已加固；仍缺独立锚定与密码学签名 |
| 评估可信度 | **仍等待独立人工盲评**；未产生 `gate_rule_2`，未生成 RETAIN/REJECT |

## 6. 验证

- 新增 `tests/test_gate_adversarial.py`（5 项）。
- 全量测试与真实库只读核验见最终输出。

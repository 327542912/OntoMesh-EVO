# M6-D3 第二批 B 设计冻结记录 v1.0

日期：2026-12-23  
记录范围：D3 第二批 B 会话持久化设计（不包含 C 实现；C 设计继续暂缓冻结）。

## 1. 冻结结论

用户已对 `D3_BATCH2_DESIGN_v0.3.md` 全文进行 B 设计审查，并在 `D3_BATCH2_DESIGN_v0.4.md` 定点修订后给出终审结论：**B 部分设计冻结通过，版本基线 v0.4**。

- v0.4 修订项验收：B-R1 历史投影身份、B-R2 幂等优先顺序与并发、B-R3 `canonical_json_v1`、补充1 幂等命中完整性验证、补充2 Runtime expected index，全部通过。
- 保留 v0.3 的架构与事务设计；v0.2/v0.3 未被 v0.4 替换的条款继续有效。
- 本记录只是设计冻结，不等于 B 业务代码、测试实现或 schema v10 迁移通过。

## 2. 基线文件

- 设计文件：`D3_BATCH2_DESIGN_v0.4.md`，205 行，SHA256 `f10997d3aaefd18449edcc45ec6b407b715f54186c2a24d542286235e49b0e2d`（由助手生成并已核验；用户审查基于粘贴的 v0.4 全文）。
- 前置基线：`D3_BATCH2_DESIGN_v0.3.md`（SHA256 `bc38d05f29dd951df7046fe26075476bfd4206979735235f22833322298f74f5`）、`D3_BATCH2_DESIGN_v0.2.md`（SHA256 `a97aff299e26e08455c1fe9c3f9be7377832094e4d5eac508ef00be2e84260ef`）。
- D3 第一批冻结基线保持不变：A1/A2/E1/E2/F1/F2；F2 专项 16 passed in 1.32s，全量 422 passed in 80.95s。
- 真实研究库：`data/ontomesh_evo.db`，SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`，`schema_version=7`，`knowledge_events=84`，`knowledge_proposals=0`，`knowledge_nodes=42`；无 B/C 表；未迁移、未写入。

## 3. B 设计冻结范围

已冻结的 B 设计要点（详见 v0.2/v0.3/v0.4）：

1. B 会话持久化单 WriteUnit：turn INSERT、session 更新、确定性 `ASSISTANT_ANSWER` 事件 INSERT 同一事务提交；模型调用在事务外；失败全回滚。
2. `TurnRequestIdentity`（`turn-request/2`）：含 `history_projection_hash`（`history-projection/1`，覆盖实际注入历史 turn 的 `turn_id/turn_index/content_hash`，不含动态 memory/截断旧 turn），以及模型、revision、adapter、生成配置、system prompt、检索策略版本等身份字段。
3. `HistorySnapshot` 同一只读一致性快照同时提供历史 turns、投影哈希、session_last_turn_index；Runtime 正常对话使用该 expected index。
4. 幂等顺序：同 key 同 hash 重放 > 同 key 不同 hash 冲突 > ARCHIVED 检查 > expected index 检查；重放优先于旧 expected index；唯一约束冲突回滚后重查 key，同 key 同 hash 竞争失败方必须 `replayed=True`；非唯一完整约束错误不得误分类。
5. 完整性：`verify_turn_complete` 统一用于历史读取、`find_turn_by_request`、`append_turn` 重放分支；损坏返回 `TURN_INTEGRITY_ERROR`，不当作 None、不重放、不重建、不修复。
6. `content_hash`/`request_hash`/`history_projection_hash` 共用 `canonical_json_v1`：UTF-8 直出、键排序、禁止 float/NaN/Infinity、严格解析重复键、拒绝孤立代理项、UTC 固定 6 位小数秒；固定测试向量。
7. 归档后禁止追加返回 `SESSION_ARCHIVED`；归档幂等、历史可读、不自动重开；`title` 创建后不可变且数据库保护；无摘要/不擅自改写。
8. schema v10 设计方向保留（仅 B 两表），但迁移未批准。
9. B1–B12 保留原编号及既有范围，纳入 v0.3/v0.4 增量断言。

## 4. 后续实现审查必须验证的工程重点

1. B11-B 必须用真实两个独立 SQLite 连接 + 可控并发屏障验证：同 key 同 hash 最终失败方 `replayed=True`；不同 key 同 expected 仅一个成功；同 key 不同 hash 幂等冲突；事件损坏返回完整性错误不重建。
2. `canonical_json_v1` 必须使用固定输入/固定 UTF-8 字节/固定 SHA-256 预期值测试向量，不能只比较同一实现重复运行。
3. `HistorySnapshot` 必须验证损坏后的有效后缀和实际注入窗口；截断/损坏/未验证历史不得进入投影身份。
4. 事件唯一约束异常必须区分来源：只有可识别的唯一冲突进入幂等/序号恢复分支；FK/NOT NULL/CHECK 等其他 `IntegrityError` 保留原始失败性质并回滚。
5. Runtime 原请求重试状态必须保存完整的 `request_key`、`request_identity`、`request_hash`、`expected_last_turn_index` 上下文，不能超时后只留 key 并重新计算历史 hash。

## 5. 当前授权与下一步

| 事项 | 状态 |
|---|---|
| D3 第二批 B 设计 v0.4 | 冻结通过 |
| B1–B12 契约测试实现方案独立审查 | 待提交/审查（本轮已形成方案稿） |
| B 测试实现 | 未批准 |
| B 业务代码 | 未批准 |
| schema v10 迁移 | 未批准 |
| C 设计冻结与实现 | 暂缓/未批准 |
| schema v11 迁移 | 未批准 |
| 真实研究库 | 只读，不迁移、不写入 |

下一步：先审查 `M6-D3-B_会话持久化_B1-B12测试实现方案_v0.1.md`；通过后再批准测试实现；测试方案/实现按门禁通过后，再独立审批 B 业务代码与临时库 schema v10 迁移。C 仍排在 B 完整验收之后。
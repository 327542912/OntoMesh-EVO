# D3_BATCH2_DESIGN_v0.4 唯一约束冲突分类澄清 v1.0

日期：2026-12-23  
状态：**B 设计 v0.4 的定点澄清稿（待用户批准后作为测试方案 v0.2 的设计依据）；不批准测试实现/B 业务代码/schema v10 迁移；C 暂缓冻结；真实研究库只读**。  
适用基线：`D3_BATCH2_DESIGN_v0.4.md`（SHA256 `f10997d3aaefd18449edcc45ec6b407b715f54186c2a24d542286235e49b0e2d`）§2.3；本文件只替换 §2.3 中“唯一约束/并发冲突的确定性恢复”的冲突分类规则，其余 v0.4 条款继续有效。

## 1. 目的

v0.4 §2.3 将所有唯一约束/事件主键冲突都交给“回滚后重查 `(session_id, request_key)`，无既有记录则 `TURN_SEQUENCE_CONFLICT`”的流程，可能把事件主键碰撞、turn 主键碰撞或其他唯一索引冲突误判为 turn 序号竞争。本澄清先确定**约束来源分类**，只有与请求 key、turn_index 明确对应的唯一冲突才进入幂等/序号恢复；其余冲突保留为持久化错误，不进入幂等恢复。

## 2. 约束来源分类与处理

异常发生后先**回滚整个失败事务**（若回滚本身失败，直接返回 `TURN_PERSISTENCE_ERROR`，不得继续恢复读取）；然后基于 SQLite 异常元数据（`sqlite_errorcode`/`sqlite_errorname` 及可解析的约束表/列信息）识别约束来源，而不是仅凭 `isinstance(exc, sqlite3.IntegrityError)` 或错误文本模糊判断。

| 约束来源（必须精确识别） | 是否进入幂等/序号恢复 | 回滚后的确定结果 |
|---|---|---|
| `assistant_turns` 的 `(session_id, turn_index)` 唯一约束 | 是（序号恢复） | 重查同 `(session_id, request_key)`：存在完整同 key turn → 按 hash 重放/冲突/完整性错误规则；不存在同 key → `TURN_SEQUENCE_CONFLICT`（真正的序号竞争） |
| `(session_id, request_key)` 唯一约束 | 是（幂等重读） | 重查同 key：存在且完整且 hash 相同 → `replayed=True`；存在且完整且 hash 不同 → `IDEMPOTENCY_KEY_CONFLICT`；存在但完整性失败 → `TURN_INTEGRITY_ERROR`；不存在（不应发生）→ `TURN_PERSISTENCE_ERROR`（原因 `REQUEST_KEY_CONFLICT_WITHOUT_ROW`），不得归为序号冲突 |
| `assistant_turns.id` 主键冲突 | 否 | `TURN_PERSISTENCE_ERROR`，原因 `TURN_PRIMARY_KEY_CONFLICT`，零写入，不重读、不重放、不归为序号冲突 |
| `evt_ans_<turn_id>`（`knowledge_events.id`）事件主键冲突 | 否 | `TURN_PERSISTENCE_ERROR`，原因 `ASSISTANT_EVENT_PRIMARY_KEY_CONFLICT`，零写入，不进入幂等重读、不归为序号冲突 |
| 其他唯一约束（未明确列为上述任一项） | 否 | `TURN_PERSISTENCE_ERROR`（原因 `OTHER_UNIQUE_CONSTRAINT`），零写入，不进入幂等恢复 |
| FK、NOT NULL、CHECK、其他非唯一 SQLite 约束错误 | 否 | `TURN_PERSISTENCE_ERROR`（保留对应原因类别如 `FOREIGN_KEY`/`NOT_NULL`/`CHECK`），零写入，不进入幂等恢复 |
| 无法可靠识别的 `IntegrityError`/数据库错误 | 否 | `TURN_PERSISTENCE_ERROR`（原因 `UNCLASSIFIED_PERSISTENCE_ERROR`），零写入；不得猜测为序号/幂等冲突 |

补充规则：
- 只有识别为 `(session_id, turn_index)` 或 `(session_id, request_key)` 的唯一约束时才允许执行 v0.4 §2.2 第 3 步的重读恢复；事件主键、turn 主键、其他唯一约束、FK/NOT NULL/CHECK 一律不进入恢复流程。
- 同 key 同 hash 的真实双连接竞争在 `BEGIN IMMEDIATE` 下通常由后取得写锁的事务在事务内查询既有 turn 返回重放；若仍触发允许的唯一约束（如 request_key/turn_index 约束），按本表恢复。若触发事件主键或 turn 主键冲突，即使存在同 key 记录也不得重放，必须 `TURN_PERSISTENCE_ERROR`。
- `TURN_PERSISTENCE_ERROR` 对外返回中性错误与稳定原因类别，不泄露其他 owner 内容；`persisted=false` 语义不变；不得伪装为 `TURN_SEQUENCE_CONFLICT`、`IDEMPOTENCY_KEY_CONFLICT`、`replayed=True` 或成功结果。
- 本澄清不修改 v0.4 的幂等优先顺序、完整性校验、历史投影、canonical_json_v1、Runtime expected index、无摘要等冻结条款。

## 3. 对 B3/B11-B/B12 的映射

- **B3**：注入约束异常时按来源分别断言；事件主键冲突/FK/NOT NULL/CHECK 等不得被当作成功或序号冲突，事务全回滚。
- **B11-B**：拆分为 `B11-B1`（真实双连接并发，保留 Barrier）与 `B11-B2`（确定性唯一约束异常恢复专项，必须验证约束来源分类后再走恢复）；B11-B2 按本表逐类断言。
- **B12**：崩溃矩阵之外增加“约束来源识别”测试：使用真实 SQLite 约束错误元数据（事件主键、turn 主键、request_key、turn_index、FK、NOT NULL、CHECK、其他/无法识别），核对回滚、错误类别与是否调用恢复逻辑。

## 4. 审批边界

本澄清稿提交用户批准后，才作为 `M6-D3-B_会话持久化_B1-B12测试实现方案_v0.2.md` 的设计依据；在批准前，B 测试方案仍为有条件通过、测试实现未批准；B 业务代码、schema v10 迁移、C 设计和 schema v11、真实库写入均未批准。
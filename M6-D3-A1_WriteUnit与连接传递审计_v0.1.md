# M6-D3-A1：WriteUnit 与连接传递审计 v0.1

日期：2026-12-22  
阶段：M6-D3 第一批 / **D3-A1**（已获授权范围，仅此一步）  
结论：**完成 D3-A1 地基实现与连接传递审计；未进入 D3-A2 / E / F。**

---

## 1. 范围与边界

本阶段只做评审指定的第一步：

> 实现 `WriteUnit`，完成底层 `Repository` / `NodeManager` / `RelationManager` / `StructureManager` 的连接传递审计，先证明所有写入能够进入同一个 SQLite 事务。

明确**没有做**：

- 未实现新的 `apply_proposal_once` 审批 API；
- 未修改 `knowledge_proposals` schema，未增加裁决字段、幂等键或数据库唯一索引；
- 未新增 `tool_authorizations` 表，未实现工具授权签发/消费；
- 未实现 `RecoveryInspector` / `RecoveryReport`；
- 未实现 D2-B 会话持久化、D2-C 个人任务、D2-D 个人偏好；
- 未修改冻结的 `AuditSinkAdapter(KNOWLEDGE)`，未接入 A4 查询契约；
- 未启动 M6-B4、Qwen / Teacher / GPU / 参数训练；
- 未修改真实研究库 `data/ontomesh_evo.db`，未变更数据库 schema（`SCHEMA_VERSION` 仍为 7）。

D3-A1 完成后，D3-A2（原子审批 API、DB 幂等约束、并发、失败事件与旧接口兼容保护）仍待后续授权/实施。

---

## 2. 实现的 WriteUnit 契约

文件：`memory/database.py`

新增：

- `WriteUnit`：单连接事务句柄，仅由 `Database.write_unit()` 创建；`unit.conn` 是唯一可复用的 SQLite 连接；
- `Database.write_unit()`：
  - 使用 `isolation_level=None` 创建连接；
  - 开启前仅在连接初始化时设置 `PRAGMA foreign_keys = ON` 与 `busy_timeout`；
  - 显式执行 `BEGIN IMMEDIATE`；
  - 正常退出执行一次 `COMMIT`；
  - 任意异常执行 `ROLLBACK` 并向上抛出；
  - 退出后关闭连接，并使 `unit.conn` 不可再用；
  - 同一 Database 对象、同一执行上下文通过 `contextvars.ContextVar` 阻止重复开启 `WriteUnit`（`NestedWriteUnitError`）；
  - 活跃 WriteUnit 期间，任何 `Database.connect()` / `cursor()` / `transaction()` 调用都会抛 `ActiveWriteUnitError`，阻止绕过事务另开连接；
  - 只读 Database 拒绝开启 WriteUnit（`WriteUnitError`）。

保留兼容：

- `Database.transaction()` 保持旧的独立连接 + deferred `BEGIN` 行为，供既有测试、A4 sink 等旧路径使用；
- `Database.cursor()` / `connect()` 行为不变，仅在活跃 WriteUnit 上下文中增加防绕过拒绝。

---

## 3. 连接传递审计结果

### 3.1 Repository

文件：`memory/repository.py`

新增内部 `_writing(conn)` / `_reading(conn)`：

- 传入 `conn`：只在该连接上执行 SQL，绝不 `BEGIN` / `COMMIT` / `ROLLBACK` / `close`；
- 未传 `conn`：写方法内部开启一个 `Database.write_unit()`，不再使用旧的 `db.transaction()`；
- 读方法未传 `conn`：保持原 `db.cursor()` 只读快照。

已接受 `conn` 的写方法：

| 方法 | 状态 |
|---|---|
| `add_evidence` | 已支持 `conn`；无 `conn` 自开单个 WriteUnit |
| `insert_node` / `update_node` | 已支持 `conn` |
| `apply_node_change` | 已支持 `conn`；修订+节点更新+关系挂起/还原同连接 |
| `add_revision` | 已支持 `conn` |
| `insert_relation` / `update_relation` | 已支持 `conn` |
| `add_event` | 已支持 `conn`；写 `knowledge_events` 同事务 |
| `insert_proposal` / `set_proposal_status` | 已支持 `conn` |
| `save_validation` | 已支持 `conn` |
| `insert_training_sample` / `update_sample_review` | 已支持 `conn` |
| `insert_dataset` / `add_verification` | 已支持 `conn` |

已支持 `conn` 的事务链读取方法：

- `get_node`、`find_nodes`、`missing_evidence_ids`、`get_relation`、`list_relations`、`get_proposal`、`list_revisions`、`list_validations`、`list_events`。

边界说明：

- `get_training_sample`、`list_training_samples`、`get_dataset` 等其他只读方法尚未增加 `conn` 参数；它们不在当前 D3-A1 写入链中，若在活跃 WriteUnit 内无 `conn` 调用会因 `db.cursor()` 防绕过检查直接抛 `ActiveWriteUnitError`，不会偷偷另开连接。

### 3.2 NodeManager

文件：`cognitive/node_manager.py`

- `create_node` / `validate` / `transition` / `revise` / `deprecate` 公开入口：各自只开启一个 `Database.write_unit()`；
- 新增同事务核心：`_create_node_in_tx`、`_validate_in_tx`、`_transition_in_tx`、`_revise_in_tx`、`_deprecate_in_tx`，以及对应的 `*_in_tx` 包装；
- 事务核心内所有读取（`_require`、`validate_structure` 的重复与证据检查）和写入（节点、修订、校验、关系联动、事件）全部使用同一个 `conn`；
- `validate` 校验通过/失败触发的状态迁移与校验记录、事件同一事务；失败时节点状态与校验记录一起回滚；
- `add_evidence` 支持可选 `conn`，无 `conn` 时由 Repository 开启单个 WriteUnit。

### 3.3 RelationManager

文件：`cognitive/relation_manager.py`

- `validate_relation_payload(..., conn=...)`：节点、证据、重复关系读取复用 `conn`；
- `create_relation_from_payload` / `retract_relation` 公开入口各自开启一个 WriteUnit；
- 新增 `create_relation_from_payload_in_tx` / `retract_relation_in_tx`；
- 关系、校验、事件、撤回状态更新均在同一连接事务内。

### 3.4 StructureManager

文件：`cognitive/structure_manager.py`

- `validate_structure(..., conn=...)` 支持复用事务连接；
- `propose_structure`：单个 WriteUnit 写 `knowledge_proposals` 行（保持原行为；`PROPOSAL_CREATED` 事件尚未新增，属于 D3-A2 范围）；
- `validate_proposal`：只读，使用单个 cursor；
- `_validate_proposal_with_conn`：供事务内校验使用，所有读取走同一 `conn`；
- `apply_structure`（旧兼容入口）：**整条链收口到单个 WriteUnit**，按 `CREATE_NODE` / `REVISE_NODE` / `CREATE_RELATION` 调用 NodeManager/RelationManager 的 `*_in_tx`，提议状态更新与实体/修订/校验/事件同一事务；
- 旧行为保持：首次调用返回字段不变；已非 `PENDING` 的提议再次调用仍在任何写入前抛 `ProposalError`；`REVISE_NODE` 校验失败仍写 `validation_records` 并置 `REJECTED`（现在与写操作同事务）；
- 旧 `apply_structure` 的原子化不是新审批 API：没有幂等键、没有 DB 唯一约束、没有响应丢失重放结果，这些仍属于 D3-A2。

### 3.5 未修改的冻结契约

- `cognitive/audit_sink_adapter.py` 未修改；`AuditSinkAdapter(KNOWLEDGE)` 仍拒绝外部 `conn` 并独立提交；
- `cognitive/audit_query_adapter.py`、`audit/audit_port.py` 未修改；
- `assistant/tools.py` 与工具授权仍为原有内存审批实现，本次未改；
- `SCHEMA_VERSION = 7`，无 DDL/迁移。

---

## 4. 验证与故障注入

新增测试文件：`tests/test_d3_a1_write_unit.py`（23 项）

覆盖：

1. `WriteUnit` 使用 `isolation_level=None` + 单次 `BEGIN IMMEDIATE` + 单次 `COMMIT`，未提交时外部连接不可见；
2. 异常完整 `ROLLBACK`，全表快照回到调用前；
3. 活跃 WriteUnit 内禁止嵌套 WriteUnit、禁止 `connect/cursor/transaction`、禁止无 `conn` 的旧写方法偷偷开第二连接；
4. 只读 Database 拒绝 WriteUnit；
5. Repository 全部写方法在同一 WriteUnit 内复用同一 `conn`，覆盖 evidence、node、revision、relation、event、proposal、validation、training_sample、dataset、verification；提交前外部连接全表计数为 0；
6. NodeManager/RelationManager 写入口在事件写入点注入 SQLite 触发器失败，验证节点/校验/事件一起回滚；
7. `StructureManager.apply_structure` 在实体写入、关系写入、校验记录写入、修订写入、事件写入、提议终态更新点注入 `AFTER ... RAISE(ABORT)` 触发器失败，逐项比较事务前后全表快照一致，提议仍为 `PENDING`；
8. `apply_structure` trace 断言仅一个 `BEGIN IMMEDIATE` 与一个 `COMMIT`，无额外 `BEGIN/COMMIT/ROLLBACK`、无 `PRAGMA/VACUUM/DDL`；
9. `apply_structure` 第二次调用抛 `ProposalError` 且全表快照不变（零写入）。

实际测试结果（本轮运行，不是此前 M6-B3 的 304 基线）：

- `tests/test_d3_a1_write_unit.py`：**23 passed in 1.95s**
- 全量：**327 passed in 70.65s**（304 项既有测试 + 23 项新增 D3-A1 测试，无失败）

此前 M6-B3 的 `304 passed in 74.76s` 仍是历史回归基线，未被改写为本轮结果。

真实研究库核对：

- SHA256：`e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（未变化）；
- `PRAGMA user_version = 7`；
- `knowledge_events` 84 条；未写入真实库。

---

## 5. 诚实边界与下一步

- 本阶段证明了**现有写入链**可以进入单个显式 WriteUnit 并在故障点完整回滚；不等于 D2-A 全部完成；
- 尚未实现 D2-A.3.3 的 terminal 字段/唯一索引/条件更新、A.4 的 `apply_proposal_once` 幂等与响应重放、A.5 的 `PROPOSAL_APPLIED/REJECTED/FAILED` 审计事件；
- 尚未实现 D2-E 的 `tool_authorizations` 和 D2-F 的 RecoveryInspector；
- 尚未完成 D3-A2 所需的并发两连接竞争与新 API 测试；
- 下一步应按评审顺序进入 **D3-A2**：在现有 WriteUnit 基础上实现原子审批 API、数据库幂等约束、条件终态更新、失败/重试/并发契约与旧接口兼容保护；未获批准前不得提前进入工具授权执行或第二批。

**D3-A1 结束；等待 D3-A2 继续授权/指令。**
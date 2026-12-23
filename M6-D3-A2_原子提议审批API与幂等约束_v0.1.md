# M6-D3-A2：原子化提议审批 API 与幂等约束 v0.1

日期：2026-12-22  
阶段：M6-D3 第一批 / **D3-A2**（已获授权范围，仅此一步）  
结论：**D3-A2 实现与测试完成，等待评审；未进入 D3-E1 / D3-F，未启动 M6-B4、会话/任务/偏好、Qwen/Teacher/GPU。**

---

## 1. 范围与边界

本阶段只执行评审批准的 D3-A2：

- `knowledge_proposals` 裁决元数据与数据库级幂等唯一约束（schema v7 → v8 迁移）；
- 新原子审批 API `apply_proposal_once(proposal_id, approver, idempotency_key, decision=..., reason=..., expected_version=None)`；
- 请求指纹覆盖 `proposal_id`、裁决动作、审批主体和实际变更参数（并纳入 `kind`、`reason`、`expected_version`）；
- 持久化 `PROPOSAL_CREATED` / `PROPOSAL_APPLIED` / `PROPOSAL_REJECTED` / `PROPOSAL_APPLY_FAILED` 事件；
- 条件终态更新与真实 SQLite 并发/锁竞争/故障注入/重放测试；
- 旧 `apply_structure()` 兼容但委托同一原子引擎，不形成第二套审批路径。

明确**没有做**：

- 未实现 `tool_authorizations` 与工具授权消费（D3-E1 未授权）；
- 未实现 `RecoveryInspector`（D3-F 未授权）；
- 未实现 D2-B 会话持久化、D2-C 个人任务、D2-D 个人偏好；
- 未修改 M6-A/A4 与 M6-B 已冻结契约，未接入新 `AuditSource`、未新增审计表；
- 未启动 M6-B4；
- 未启动 Qwen / Teacher / GPU / 参数训练；
- 未对真实研究库 `data/ontomesh_evo.db` 执行 `init_schema`、迁移、写入或 `reset`；真实库仍为 `schema_version=7`，哈希未变。

---

## 2. Schema v8 与数据库级幂等约束

文件：`memory/database.py`

- `SCHEMA_VERSION`：7 → **8**。
- `knowledge_proposals` 新增列（均带非空默认值，兼容旧行）：
  - `decision TEXT NOT NULL DEFAULT ''`（`'' / APPROVED / REJECTED`）；
  - `decided_by TEXT NOT NULL DEFAULT ''`；
  - `decided_at TEXT NOT NULL DEFAULT ''`；
  - `execution_id TEXT NOT NULL DEFAULT ''`；
  - `idempotency_key TEXT NOT NULL DEFAULT ''`；
  - `request_fingerprint TEXT NOT NULL DEFAULT ''`；
  - `result_json TEXT NOT NULL DEFAULT '{}'`。
- `_migrate()` 对已有 `knowledge_proposals` 表逐列检查并 `ALTER TABLE` 补列（缺失才补），随后创建部分唯一索引：

```sql
CREATE UNIQUE INDEX IF NOT EXISTS uq_knowledge_proposals_idempotency_key
ON knowledge_proposals(idempotency_key)
WHERE idempotency_key <> ''
```

索引放在 `_migrate()` 而非 `SCHEMA_SQL`：旧表在 `executescript(SCHEMA_SQL)` 阶段还没有该列，提前建索引会报 `no such column`。旧行保持空串默认值，不补造历史审批元数据，也不参与唯一约束。

- 既有测试 `tests/test_m41_training.py` 中一处 `assert db.schema_version() == 7` 调整为 `assert db.schema_version() == SCHEMA_VERSION`（仅 schema 版本升级导致的期望同步；不是本轮业务结果）。
- 迁移验证只在 `tmp_path` 旧 v7 临时库执行，验证内容：旧 v7 库两个旧提议（含一个旧 APPLIED）升级后保留、新列默认值正确、部分唯一索引存在、两个空 key 可共存、直接 SQL 写入重复非空 key 被数据库索引拒绝。

---

## 3. Repository 条件更新与幂等查询

文件：`memory/repository.py`

- 新增 `ProposalStateConflict(RuntimeError)`：条件更新 `rowcount != 1` 时抛出。
- `get_proposal()` 增加返回：`decision`、`decided_by`、`decided_at`、`execution_id`、`idempotency_key`、`request_fingerprint`、`result_json`（读取旧表缺列时有列名防御）。
- 新增 `get_proposal_by_idempotency_key(idempotency_key, conn=None)`：全局按非空 key 查提议，供快速路径与事务内二次检查。
- 新增 `mark_proposal_terminal(conn, proposal_id, *, expected_status='PENDING', status, decision, decided_by, decided_at, execution_id, idempotency_key, request_fingerprint, result_json)`：
  - 执行 `UPDATE ... WHERE id=? AND status=?`；
  - 强制 `rowcount == 1`，否则抛 `ProposalStateConflict`；
  - 必须传入事务 `conn`，不自行提交。
- 旧 `set_proposal_status()` 改为仅允许 `WHERE id=? AND status='PENDING'` 条件迁移，否则抛 `ProposalStateConflict`，禁止无条件覆盖终态。

---

## 4. StructureManager 原子审批 API

文件：`cognitive/structure_manager.py`

### 4.1 新增异常

| 异常 | code | 场景 |
|---|---|---|
| `ProposalAlreadyDecided(ProposalError)` | — | 不同 key 审批已终态提议；携带 `proposal_id/status/decision/decided_by/decided_at` |
| `IdempotencyKeyConflict(ProposalError)` | `IDEMPOTENCY_KEY_CONFLICT` | 同一非空 key 被另一提议占用（或 DB 唯一索引兜底触发） |
| `IdempotencyRequestMismatch(ProposalError)` | `IDEMPOTENCY_KEY_MISMATCH` | 同一提议 + 同一 key 但请求指纹不同（同 key 不同请求拒绝） |
| `ApproverNotAuthorized(ProposalError)` | `APPROVER_NOT_AUTHORIZED` | approver 不是 `user` 或 `user:<非空无空白>` |
| `ProposalVersionConflict(ProposalError)` | `PROPOSAL_VERSION_CONFLICT` | `REVISE_NODE` 基线版本与当前节点版本不一致 |

保留既有 `ProposalError`；`ApproverNotAllowed` 作为 `ApproverNotAuthorized` 兼容别名。

### 4.2 `apply_proposal_once` 契约

签名：

```python
apply_proposal_once(proposal_id, approver, idempotency_key,
                    decision="APPROVE", reason="", expected_version=None) -> dict
```

- `decision` 归一化：`APPROVE/APPROVED` → 动作 `APPROVE`，持久列/结果 `decision="APPROVED"`；`REJECT/REJECTED` → 动作 `REJECT`，持久列/结果 `decision="REJECTED"`；其他抛 `ValueError`。
- `approver` 仅允许 `user` 或 `user:<非空无空白>`；空串、`system`、`assistant`、`model:*` 等抛 `ApproverNotAuthorized`，且在写库前拒绝。
- `idempotency_key` 必须非空字符串，strip 后使用；空/空白抛 `ValueError`，零写入。
- 请求指纹：

```text
request_fingerprint = SHA-256(canonical_json({
  proposal_id, action, approver, kind, payload, reason, expected_version
}))
```

canonical JSON 使用 `ensure_ascii=False, sort_keys=True, separators=(",", ":")`；`payload` 是当前提议实际变更参数，因此相同 key 的不同提议/动作/审批者/参数/原因/期望版本都不会被误认为同一操作。

- **只读快速路径**：先以只读 cursor 查提议与 key：
  - 同 key 且同指纹 → 解析 `result_json`，返回原结果并标 `replayed=True`，零写入；
  - 同 key 但指纹不同 → `IdempotencyRequestMismatch`；
  - 同 key 已绑定其他提议 → `IdempotencyKeyConflict`；
  - 不同 key 已终态 → `ProposalAlreadyDecided`。
- **写锁内复检**：进入单个 `WriteUnit`（`BEGIN IMMEDIATE`）后重新读取提议与 key，防止 TOCTOU；校验、版本检查、实体/修订/关系、校验记录、`PROPOSAL_*` 事件、`knowledge_proposals` 终态更新全部在同一连接/事务。
- `REVISE_NODE` 版本检查：`propose_structure` 在同一事务内读取目标节点当前版本并写入 payload `base_version`（仅当 payload 未提供 `base_version/expected_version`）；审批时优先使用显式 `expected_version`，否则 payload 基线；节点存在且版本不等抛 `ProposalVersionConflict`，零写入、不写失败事件。历史无 `base_version` 的旧提议不强制拒绝。
- 实体效果：
  - `CREATE_NODE`：校验失败仍按既有语义创建 `CANDIDATE` 节点且提议 `APPLIED`；校验通过创建 `VALIDATED` 节点；
  - `REVISE_NODE`：校验失败写校验记录并置提议 `REJECTED`、不修改节点；通过则修订并置 `APPLIED`；
  - `CREATE_RELATION`：校验失败创建 `CANDIDATE` 关系且提议 `APPLIED`；通过创建 `ACTIVE` 关系；
  - 人工 `decision=REJECT`：不写实体/关系/修订，提议 `REJECTED`。
- 返回结果（成功/拒绝）：`proposal_id/status/decision/kind/execution_id/attempt_id/idempotency_key/approver/decided_by/decided_at/request_fingerprint/replayed/legacy` 及对应 `node_id/node_status/version/relation_id/relation_status/validation/validation_passed/reason`；`result_json` 存储不含 `replayed` 的结果，重放时加 `replayed=True`。
- `get_proposal_outcome(proposal_id)` 只读聚合提议终态字段、`result_json` 与该提议的 `PROPOSAL_*` 事件。

### 4.3 事件契约

全部写入既有 `knowledge_events`（source 仍为 knowledge，不新增表、不改 A4 契约）：

| 事件 | 写入位置 | 关键 payload / 断言 |
|---|---|---|
| `PROPOSAL_CREATED` | `propose_structure` 与 proposal insert 同一事务 | `proposal_id/kind/proposed_by/payload_hash/created_at`；actor=proposed_by；target=proposal/pid |
| `PROPOSAL_APPLIED` | 与实体/修订/关系/校验/终态同一事务 | `attempt_id/execution_id/idempotency_key/decision=APPROVED/action/approver/decided_at/kind/validation_passed/result(entity id/status/version)/entity_effect=COMMITTED`；legacy 时附 `legacy=true` |
| `PROPOSAL_REJECTED` | 与提议终态同一事务；不写实体 | `attempt_id/execution_id/idempotency_key/decision=REJECT/action/approver/decided_at/kind/reason/validation/entity_effect=NONE`；legacy 时附 `legacy=true` |
| `PROPOSAL_APPLY_FAILED` | 主事务 `ROLLBACK` 后，独立短事务 best-effort 追加 | `attempt_id/proposal_id/idempotency_key/approver/failure_stage/error_code/error_summary/state_unchanged=true/created_at`；失败事件写入本身失败则返回 `failure_audit="NOT_RECORDED"` |

说明：

- **未引入 `PROPOSAL_APPLY_ATTEMPTED`**：D2 表将其标为“若采用”，本阶段按批准范围只实现 CREATED/APPLIED/REJECTED/APPLY_FAILED；主事务提交前崩溃不会留下 ATTEMPTED 行，提议保持 `PENDING` 且无 idempotency_key（由后续 D3-F RecoveryInspector 报告，当前未实现）。
- `PROPOSAL_REJECTED` 事件 payload 的 `decision` 按 D2 A.5 写 `"REJECT"`；提议持久列/结果/`decision` 字段写 `"REJECTED"`，测试中同时断言两者。
- 主事务失败时，业务表（节点/关系/修订/校验/提议终态/`knowledge_events` 中的主事务事件）全部回滚；若 `PROPOSAL_APPLY_FAILED` 写成功，`knowledge_events` 会多一条失败审计事实，但不改变业务表。
- `failure_stage` 取值包括 `validation`、`version_check`、`decision`、`entity_write`、`proposal_event`、`proposal_terminal_update`、`commit` 等；`NodeManager/RelationManager` 内部子写入（如 CREATE_NODE 中的校验记录写入）统一归在 `entity_write` 阶段。锁忙在 `begin_transaction` 阶段报错。
- 失败返回：`status="FAILED"`、`outcome="APPLY_FAILED_NO_CHANGE"`、`state_unchanged=True`、`failure_stage/error_code/error_summary/failure_audit/replayed=False`；`DATABASE_BUSY` 时 `retryable=True`，其余为 `False`。

### 4.4 旧 `apply_structure()` 兼容

- 旧入口不再自行拼装写入链，而是委托同一个 `_execute_decision_in_tx` 原子引擎（同一 WriteUnit/事件/终态字段）。
- 使用内部 key `legacy:<proposal_id>`、`execution_id=legacy:<proposal_id>`、请求指纹动作 `LEGACY_APPLY`；`decided_by` 记录旧 actor（默认 `system`），APPROVED/REJECTED 事件带 `legacy=true`。
- 第一次返回严格保持旧形状：
  - CREATE_NODE：`proposal_id/status/node_id/node_status/validation`；
  - REVISE_NODE 成功：`proposal_id/status/node_id/node_status/validation`；REVISE_NODE 校验失败：`proposal_id/status/node_id/validation`；
  - CREATE_RELATION：`proposal_id/status/relation_id/relation_status/validation`。
- 第二次调用在任何写入前抛 `ProposalError`，零写入；已由旧入口终态的提议再走新 API 抛 `ProposalAlreadyDecided`，零写入。
- 旧入口失败保持原异常传播，**不写 `PROPOSAL_APPLY_FAILED`**，以保持 D3-A1 全表快照一致的既有测试契约；新 API 才做失败事件 best-effort 追加。
- 旧历史 `APPLIED` 提议（无裁决元数据/无 APPLIED 事件）不补造事件、不重执行；旧历史 `PENDING` 提议（无 CREATED 事件、无 base_version）可由新 API 原子处理并产生 APPLIED 事件。

### 4.5 对 D3-A1 评审建议的维护说明

`WriteUnit` 活跃检测使用 `contextvars.ContextVar`，提供的是**同一执行上下文（线程/协程上下文）隔离**，不是全局线程锁。同一线程/协程上下文内禁止嵌套 `WriteUnit` 或绕过活跃事务另开连接；独立线程拥有各自上下文，可以各自打开连接并触发真实 SQLite `BEGIN IMMEDIATE` 锁竞争（本阶段并发测试即如此）。

---

## 5. 新增测试与结果

新增测试文件：`tests/test_d3_a2_atomic_proposal.py`（26 项）

覆盖清单：

1. **schema v7→v8 迁移**：旧表列缺失时迁移补列、保留旧行/默认元数据、部分唯一索引存在、旧空 key 可共存、直接 SQL 重复非空 key 被 SQLite `IntegrityError` 拒绝。
2. **PROPOSAL_CREATED 原子性**：创建事件 payload/哈希/时间；事件触发器注入失败时 proposal 行与事件一起回滚。
3. **三种 kind 原子 APPLY**：CREATE_NODE（VALIDATED v1）、REVISE_NODE（REVISED v2 + 1 条修订）、CREATE_RELATION（ACTIVE）；提议终态列、`result_json`、`PROPOSAL_APPLIED` 事件、校验记录、`get_proposal_outcome` 交叉一致。
4. **人工 REJECT**：提议 `REJECTED`、`PROPOSAL_REJECTED` 事件 `decision=REJECT/entity_effect=NONE`，不产生实体/校验/修订/关系。
5. **校验失败语义**：CREATE_NODE 伪造证据 → APPLIED + CANDIDATE + validation_passed=false；REVISE_NODE 清空标题 → REJECTED + 节点不变 + 校验记录落库；事件一致。
6. **审批者边界**：空/空白/`system`/`assistant`/`model:*`/`user:`/带空白/非字符串均被拒绝且零写入；无效尝试不占用 key，合法 `user:alice` 复用同一 key 成功；非法 decision/空 key 零写入。
7. **请求指纹字段覆盖**：直接断言 `proposal_id/action/approver/payload/reason/expected_version` 任一变化都会改变指纹；API 层面同 key 不同 approver/decision/reason/expected_version 抛 `IdempotencyRequestMismatch`；篡改已存 payload 后重放也抛 mismatch。
8. **同 key 同请求重放**：第二次调用 `replayed=True` 且返回相同结果，全表快照完全不变；重新打开新 `OntoMeshMemory`（新 Database 实例）重放仍返回原结果，模拟“提交成功但响应丢失”。
9. **跨提议 key 冲突**：同 key 用于另一 PENDING 提议（无论首提议 APPLIED 还是 REJECTED）抛 `IdempotencyKeyConflict` 且零写入；不同 key 审批已终态（APPLIED 或 REJECTED）抛 `ProposalAlreadyDecided` 且零写入。
10. **REVISE_NODE 版本冲突**：新提议捕获 base_version；外部先修订到 v2 后旧提议审批抛 `ProposalVersionConflict`（显式 expected_version 同冲突），零写入；成功重放不重复修订；显式 `expected_version` 等于当前版本时按显式优先成功。
11. **多写入点故障注入**：CREATE_NODE 的 node insert / validation insert / APPLIED event insert / proposal terminal update，REVISE_NODE 的 revision insert，CREATE_RELATION 的 relation insert，共 6 个注入点；每次返回 `FAILED/APPLY_FAILED_NO_CHANGE/state_unchanged=True`，业务表快照完全回滚，提议仍 PENDING、key/结果为空，`PROPOSAL_APPLY_FAILED` 可查且字段一致；移除触发器后用同一 key 重试成功，attempt_id/execution_id 新生成。
12. **失败审计不可写边界**：同时注入实体写入失败与 `PROPOSAL_APPLY_FAILED` 写入失败，返回 `failure_audit="NOT_RECORDED"`，全表快照（含事件）与调用前一致；移除触发器后同 key 重试成功。
13. **真实 SQLite 并发（不同 key）**：两线程各自完成只读快路径后通过 barrier 同时进入 `WriteUnit`，使用两个独立写连接（断言两个线程 ID、至少两个不同连接对象）、真实 `BEGIN IMMEDIATE` 锁竞争；恰好一个成功、一个 `ProposalAlreadyDecided`；只产生一个节点、一条 PROPOSAL_APPLIED 事件，提议终态 key 为胜出者 key。
14. **真实 SQLite 并发（同 key 同请求）**：同样双线程真实竞争；两者返回同一 execution_id/node_id，一个 `replayed=False`、一个 `replayed=True`，只执行一次实体写入/仅一条 PROPOSAL_APPLIED。
15. **数据库锁忙**：原始 sqlite 连接持有 `BEGIN IMMEDIATE`，将新连接 `busy_timeout` 调为 50ms；调用返回 `FAILED`、`error_code=DATABASE_BUSY`、`retryable=True`、`failure_stage=begin_transaction`、`failure_audit=NOT_RECORDED`，业务表零变化；释放锁后用同一 key 重试成功。
16. **单事务 trace**：新 API 成功路径 trace 中恰有一个 `BEGIN IMMEDIATE`、一个 `BEGIN`、一个 `COMMIT`、零 `ROLLBACK`，无 `executescript/DDL/PRAGMA`；顺序为 `BEGIN IMMEDIATE` → 节点 INSERT → `PROPOSAL_APPLIED` INSERT → `knowledge_proposals UPDATE` → `COMMIT`。
17. **旧入口兼容**：三种 kind 的旧返回键集合严格匹配；终态列/事件统一且 `legacy=true`；旧入口失败不新增失败事件、全表快照完全一致，可重试；第二次旧调用抛 `ProposalError` 零写入；旧入口终态后新 API 不同 key 抛 `ProposalAlreadyDecided` 零写入。
18. **历史旧提议兼容**：无 CREATED、无 base_version 的旧 PENDING REVISE 可由新 API 处理且不补造 CREATED；无裁决字段的旧 APPLIED 提议对新/旧入口均拒绝重执行、不补造事件。
19. **条件更新 rowcount=1**：`set_proposal_status` 对已终态再次更新抛 `ProposalStateConflict` 且零变化；`mark_proposal_terminal` 期望状态不符抛 `ProposalStateConflict` 且回滚；正常 PENDING→APPLIED 条件更新成功。

实际测试运行结果（均为本轮新运行）：

- `tests/test_d3_a2_atomic_proposal.py`：**26 passed in 1.79s**
- `tests/test_d3_a1_write_unit.py` 回归：**23 passed in 1.45s**
- `tests/test_structure_manager.py` + `tests/test_database.py` 回归：**12 passed in 0.66s**
- 全量：**353 passed in 75.62s**（304 项 M6-B3 历史基线 + 23 项 D3-A1 + 26 项 D3-A2 新增；无失败）

历史基线单列，不冒充本阶段结果：M6-B3 `304 passed in 74.76s`、D3-A1 `327 passed in 70.65s`。

---

## 6. 真实研究库只读核对

- 路径：`data/ontomesh_evo.db`
- SHA256：`e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（与 D3-A1 基线一致，未变化）
- 只读查询结果：`PRAGMA user_version = 7`、`knowledge_events = 84`、`knowledge_proposals = 0`、`knowledge_nodes = 42`
- 本阶段未对真实库调用 `init_schema`/`reset`/任何写入；schema v8 迁移只在临时库验证。真实研究库仍为 v7 属有意保持只读；后续若需在真实库启用 v8，应单独评审并先备份。

---

## 7. 诚实边界与未完成项

- **工具授权/恢复未实现**：D3-E1（`tool_authorizations`、MEDIUM/只读令牌消费）和 D3-F（`RecoveryInspector`）仍未授权、未实现。
- **`PROPOSAL_APPLY_ATTEMPTED` 未引入**：本阶段只按授权实现 CREATED/APPLIED/REJECTED/APPLY_FAILED；主事务提交前进程崩溃仍可能只留下 PENDING 提议（无 key/无失败事件），需要未来 Recovery 只读识别，当前不自动修复/不自动重放。
- **失败事件是事务外的 best-effort**：主事务失败回滚后若 `PROPOSAL_APPLY_FAILED` 写入也失败，API 明确返回 `failure_audit="NOT_RECORDED"`；不会伪成功，也不保证失败尝试必有审计行。
- **legacy 失败不写失败事件**：为保持 D3-A1 已冻结的“旧入口失败后全表快照完全一致”契约，旧 `apply_structure` 失败不追加 `PROPOSAL_APPLY_FAILED`；新 API 才追加。
- **failure_stage 为事务阶段级**：`NodeManager/RelationManager` 内部子写入归入 `entity_write`，未细分到每个内部 SQL；错误码、异常摘要、attempt_id 与回滚快照可定位问题。
- **未改真实库 schema**：源码 `SCHEMA_VERSION=8`；真实库仍为 v7、哈希不变。
- **未改业务范围**：会话/任务/偏好/偏好审批、M6-B4、Qwen/Teacher/GPU/参数训练均未启动；`tests/test_m41_training.py` 仅同步 schema 版本断言。

**D3-A2 完成，等待评审；未获批准前不进入 D3-E1 或任何后续实现。**
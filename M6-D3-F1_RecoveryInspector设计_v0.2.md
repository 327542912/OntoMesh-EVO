# M6-D3-F1：RecoveryInspector 第一阶段设计 v0.2（设计定稿稿）

日期：2026-12-23
范围：D3-F1 RecoveryInspector 第一阶段（只读恢复检查设计定稿）
状态：**设计定稿稿，待评审**；不批准 F1 代码实现、F2、D3 第二/三批或其他未授权阶段。
前置：D3-A1、A2、E1、E2 已冻结；v0.1 方向已通过评审，本稿按评审补齐五项技术约束与 F1-T01–T15 具体测试定义。保留 v0.1 文件不覆盖。

## 1. 范围与边界

### 1.1 本设计覆盖

1. **提议审批**（A2）：`knowledge_proposals`、`PROPOSAL_CREATED/APPLIED/REJECTED/APPLY_FAILED`、节点/关系/修订实体；
2. **工具授权与执行**（E1/E2）：`tool_authorizations`、`NODE_DEPRECATED`/`TOOL_EXECUTION_NOOP` 持久执行证据、领域状态；
3. **知识领域持久历史**（M1/A1/A2/E2）：节点、关系、修订、事件及关联；
4. **旧历史与缺失关联**：旧 schema、旧审批路径、缺 `proposal_id`/`execution_id` 的记录，报告 `LEGACY_UNVERIFIABLE`/`LEGACY_INCONSISTENT`；
5. **审计可恢复边界**：A4 `AuditQuery` 契约不变；`ToolRegistry.audit_log` 仍为 `VOLATILE`，不可恢复或冒充持久证据。

### 1.2 明确不做

- 不实现会话（D2-B）、个人任务（D2-C）、个人偏好（D2-D）；`scope=all` 仅表示 F1 当前已实现域，`limitations` 明示 `session/task/preference` 为 `DOMAIN_NOT_IMPLEMENTED`；
- 不实现 F2、自动修复/回滚/补事件/补状态/迁移历史/重新审批/自动重放/自动执行工具；
- 不新增表、不新增 `AuditSource`、不改 schema（仍 v9）、不改 A1/A2/E1/E2 冻结代码与测试、不改 A4；
- 不修改真实研究库（仅 `sha256sum` 与 `mode=ro` 只读访问）；不调用模型、handler、授权消费/签发/撤销接口、写事务；
- 不写检查审计事件；未来如要记录检查行为，需另行设计；
- 不启动 F1 代码实现、F2、M6-B4、Qwen、Teacher、GPU 或参数训练。

## 2. 定稿补充的五项技术约束

### 2.1 ① 快照一致性与并发写入

**硬保证：检查器自身零写入。** 该保证由连接与执行两层证明，而非由前后文件哈希单独证明：

- 始终使用 `Database(path, readonly=True)` 的 SQLite `mode=ro` 独立连接；
- 单次 `inspect()` 内只开启一个只读事务：`BEGIN` → 全部 SELECT → `ROLLBACK`；所有跨表读取共享同一事务快照；
- 执行层禁止写语句（`INSERT/UPDATE/DELETE/CREATE/DROP/ALTER/VACUUM`、写 `PRAGMA`、`BEGIN IMMEDIATE`、`COMMIT`）和临时表；
- 不调用 `init_schema/reset/write_unit/transaction`、写管理器、handler、模型；
- 以连接 trace 证明只出现只读语句（`SELECT`、`PRAGMA user_version/table_info` 等只读查询、`BEGIN`、`ROLLBACK`），并对每个测试断言无写语句。

**并发策略：允许其他进程同时写数据库，不把外部写入误判为检查器污染。**

- 检查器不获取写锁、不做 `BEGIN IMMEDIATE`、不阻止其他连接在 WAL 模式下并发提交；在 rollback journal 模式下读事务可能短暂持有共享锁，外部写者等待属于 SQLite 并发语义，不是检查器写入；
- 单次 `inspect()` 从同一只读快照读取所有表；外部并发提交要么在快照前可见、要么在快照后可见，不允许同一报告混用两个快照的行；
- **主数据库文件/WAL 文件哈希**
  - 仅在无并发写者的测试/基线核对中，前后哈希一致作为“无写入”的辅助观察；
  - WAL 模式下主数据库文件哈希可以保持不变而 `-wal` 文件变化，或主文件因 checkpoint 变化而 WAL 变化；因此不得把主文件哈希变化直接当成检查器写入；
  - 报告可包含 `source_observation` 诊断（主 DB 与 `-wal` 文件的存在/大小/可选哈希 before/after、`data_version` 变化、`concurrent_write_observed`、`hash_change_attribution`），但这些字段只作诊断，**不得作为快照一致性的唯一证明**；
  - 诊断归因：连接 trace 无写语句且 `data_version`/文件观察显示外部提交时，标 `hash_change_attribution="EXTERNAL_OR_CONCURRENT_WRITE"`，不得标成检查器污染；无法归因时标 `"UNKNOWN"` 并保留 trace 摘要与证据；
- 快照完整性核验使用**同一只读事务内读取到的业务行**做内存校验与稳定摘要（如按表主键排序的 row digest，存入报告 `snapshot_digest` 诊断），不使用文件哈希代替快照哈希；
- 不创建任何表、索引、触发器、临时对象；无并发写入时测试额外断言 `sqlite_master` 前后一致。

### 2.2 ② 证据关联必须严格匹配

**不能仅凭事件类型或“存在同类事件”判定执行成功；不能借用其他执行留下的同类型事件。**

- 工具执行证据关联键至少同时满足：
  1. 授权凭证行：`status='CONSUMED'`，`consumed_execution_id` 非空且与事件 `payload.execution_id` 完全相等；
  2. 事件类型与凭证工具匹配：`deprecate_node` 只接受 `NODE_DEPRECATED`（带非空 execution_id）或 `TOOL_EXECUTION_NOOP`；其他工具/事件类型不得互相借证；
  3. `payload.tool == auth.tool_name`；
  4. `payload.risk == auth.risk`；
  5. `payload.side_effect_scope == auth.side_effect_scope`；
  6. `payload.approved_by == auth.issued_by`；
  7. `payload.executor` 合法（仅 `assistant`/`user[:id]`）且等于事件 `actor`；
  8. 目标对象：`event.target_type == "node"`，`event.target_id == payload.domain_result.node_id`，且该节点真实存在；
  9. 领域状态：节点当前状态为 `DEPRECATED`，`payload.domain_result.node_status == "DEPRECATED"`，版本与 `domain_result.node_version` 一致；`NODE_DEPRECATED` 的 `previous_status` 不得为 `DEPRECATED`，`TOOL_EXECUTION_NOOP` 的 `previous_status` 必须为 `DEPRECATED`；`NODE_DEPRECATED` 还须存在与版本边界一致的 `TRANSITION` 修订证据（无法唯一匹配则判不确定/不一致，不借其他修订）；
  10. 唯一性：全局每个非空 `execution_id` 最多匹配一条 E2 持久执行事件；同一 execution_id 出现多条事件（即使其中一条字段恰好匹配）→ `AUTHORIZATION_STATE_MISMATCH`（重复/歧义关联），不得挑选匹配的一条充当成功；
  11. 孤立性：带非空 `execution_id` 的执行事件若找不到对应 `CONSUMED` 凭证行 → `ORPHAN_EXECUTION_EVIDENCE`（`AUTHORIZATION_STATE_MISMATCH`）；
  12. 无 `execution_id` 的旧 `NODE_DEPRECATED` 不当作 E2 证据，也不误报为孤立执行事件，只记 `LEGACY_EVENT_NO_EXECUTION_LINK` 限制；
  13. 任一字段缺失、类型错误、JSON 损坏或无法唯一匹配 → 保守降级为 mismatch/UNVERIFIABLE，不判成功。
- 提议审批证据关联键至少同时满足：
  1. 事件 `target_type='proposal'` 且 `target_id == proposal_id`；事件 payload 若含 `proposal_id` 必须相等；
  2. 终态事件必须与 proposal 行的 `execution_id/idempotency_key/decided_by/decided_at/decision/kind` 一致；事件 payload 的 `attempt_id`、`approver`、`action`、`entity_effect`、`result` 完整匹配；不得用同 kind 的另一 proposal 的事件借证；
  3. 实体关联：`CREATE_NODE` 必须 `node.meta.proposal_id == proposal_id` 且 `result_json.node_id`、事件 result 一致；`REVISE_NODE` 必须节点存在、版本边界符合结果且能唯一匹配对应 `REVISE` 修订，不许拿其他修订代替；`CREATE_RELATION` 必须 `relation_id`、source/target/type 与提案 payload 及结果一致；
  4. 失败事件必须匹配当前 proposal 的 `attempt_id/idempotency_key` 与载荷；不匹配的 `PROPOSAL_APPLY_FAILED` 不得作为当前 proposal 的确定失败证据；
  5. 缺字段/坏 JSON/多候选无法唯一匹配 → 保守降级，不补全、不猜关联。

### 2.3 ③ APPLY_FAILED 的证据等级

F1 在 finding 中增加 `failure_evidence`（`level` + `event_ids` + `reason_codes`），固定区分三级，禁止混算：

| 等级 | 持久证据形态 | F1 分类/结论 | 禁止行为 |
|---|---|---|---|
| `RECORDED_COMPLETE` | 存在至少一条完整、匹配当前 proposal 的 `PROPOSAL_APPLY_FAILED` 事件（proposal 仍 PENDING、无终态事件；事件 target/payload/attempt_id/idempotency_key/approver/failure_stage/error_code/error_summary/state_unchanged=true 齐全且一致） | finding `APPLY_FAILED_NO_CHANGE`、`failure_evidence.level=RECORDED_COMPLETE`、severity=INFO；列出全部失败事件 ID/attempt_id；`recommended_action=[RETRY_NEW_ATTEMPT]`（人工/调用方显式重新发起，不是自动） | 不得标 STATE_CHANGED；不得自动重试；若后续重试成功，保留历史失败事件，不当作矛盾 |
| `NOT_RECORDED_UNOBSERVABLE` | API 返回过 `failure_audit=NOT_RECORDED`，但按 A2 实现没有持久失败事件；数据库中仅表现为 PENDING 空白裁决元数据、无失败事件（与从未尝试不可区分） | finding `PENDING_UNVERIFIABLE_HISTORY`，`failure_evidence.level=NOT_RECORDED_UNOBSERVABLE`，severity=UNVERIFIABLE、coverage=UNVERIFIABLE、status 不得 CLEAN；`limitations` 含 `NO_PERSISTENT_ATTEMPT_MARKER`、`FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE`；`recommended_action=[MANUAL_REVIEW]` | 不得补造 `PROPOSAL_APPLY_FAILED`；不得报 APPLY_FAILED_NO_CHANGE；不得声称已回滚/未执行 |
| `UNRELIABLE_OR_ABSENT` | 只有异常/状态残留而没有可靠失败事件：例如 PENDING 却残留部分裁决列、存在损坏/不匹配的 APPLY_FAILED 事件、事件缺关键字段、或存在不一致的实体/事件残留 | finding `PROPOSAL_STATE_INCONSISTENT`（`CONTRADICTION`，若为明确残留矛盾）或 `PENDING_UNVERIFIABLE_HISTORY`（仅缺失且无矛盾时）并标 `failure_evidence.level=UNRELIABLE_OR_ABSENT`；`recommended_action=[MANUAL_REVIEW]`，保留原始证据引用 | 不得自动归类为确定失败（APPLY_FAILED_NO_CHANGE）；不得自动修复/补写/删除残留；无法判定时按不可验证降级 |

- 只有 `RECORDED_COMPLETE` 才能使用 `APPLY_FAILED_NO_CHANGE`；
- `failure_audit=NOT_RECORDED` 是 API 响应语义，不是持久事件；检查器不能从 DB 证明调用方曾收到该响应，只能报告上述不可观测限制；
- 异常抛出本身不等于持久失败事实，不能把“有异常/无事件”自动说成确定失败。

### 2.4 ④ 历史记录的保守降级

- 缺字段、坏 JSON、缺表、旧 schema、关联缺失，一律保留原始证据引用并显式报告限制；禁止为了报告整齐而补默认值、猜 proposal_id/execution_id、推断审批者/时间/结果；
- `RecoveryFinding.raw_evidence_refs` 保存原始证据定位（`table`、`rowid`/主键、`event_id`、字段名、原始字段 SHA-256；JSON 损坏时附 `parse_error`，不把坏内容改写成合法 JSON，不丢弃整条历史）；
- 未实现域、旧 schema、缺失关联、VOLATILE 丢失不崩溃、不迁移，其他域仍继续检查；无法判定时降级为 `UNVERIFIABLE/PARTIAL`，不加压成确定成功或失败；
- 多缺陷并存时分别产生 findings/limitations，聚合规则取最保守：存在 `CONTRADICTION` → `ISSUES_FOUND`；否则 `coverage=UNVERIFIABLE` → `UNVERIFIABLE`；否则 `coverage=PARTIAL` → `PARTIAL`；只有完整覆盖且无上述问题才 `CLEAN_VERIFIED`；
- 不因 `PENDING_UNVERIFIABLE_HISTORY`、`LEGACY_UNVERIFIABLE` 或坏 JSON 降低为 CLEAN；所有不确定报告必须能回溯到持久证据引用。

### 2.5 ⑤ 状态、覆盖、限制与建议分离

报告顶层与 finding 均严格区分以下四个维度，且**建议永不自动执行**：

- `status`：证据支持的实际判断（`CLEAN_VERIFIED` / `ISSUES_FOUND` / `PARTIAL` / `UNVERIFIABLE`）；由证据与覆盖决定，不受建议影响；
- `coverage`：检查覆盖范围（`FULL` / `PARTIAL` / `UNVERIFIABLE`），不表达好坏；
- `limitations`：无法判断/未覆盖原因的结构化列表（如 `NO_PERSISTENT_ATTEMPT_MARKER`、`FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE`、`NO_PERSISTENT_PROPOSAL_LINK`、`SCHEMA_PRE_A2`、`TABLE_MISSING_PRE_E1`、`DOMAIN_NOT_IMPLEMENTED`、`VOLATILE_TOOL_AUDIT_UNAVAILABLE`、`CONCURRENT_WRITE_OBSERVED`、`CORRUPT_EVENT_PAYLOAD`），不把限制等同于业务失败或成功；
- `recommended_action`：只表示人工后续建议，结构固定为 `{"action": "NONE"|"MANUAL_REVIEW"|"INSPECT_DOMAIN_STATE"|"RETRY_NEW_ATTEMPT", "automatic": false, "executed_by_inspector": false}`；`RETRY_NEW_ATTEMPT` 也只是建议调用方显式发起新尝试，Inspector 不调用审批/执行接口；
- 禁止出现 `auto_replay`、`auto_apply`、`auto_repair`、`auto_consume`、`auto_execute` 等动作或任何隐式写入；检查器返回后不持有可执行业务动作的对象。

## 3. 事实源、只读连接与 schema 兼容

### 3.1 读取表

- 只读元数据：`PRAGMA user_version`、`sqlite_master`、`PRAGMA table_info(...)`、`PRAGMA data_version`（并发诊断，只读）；
- 持久表：`knowledge_proposals`、`knowledge_events`、`knowledge_nodes`、`knowledge_relations`、`knowledge_node_revisions`、`tool_authorizations`（若存在）；
- 不读取信任 `ToolRegistry.audit_log` 作为持久事实源（只记 `VOLATILE_TOOL_AUDIT_UNAVAILABLE`）。

### 3.2 schema 兼容矩阵

| 数据库形态 | F1 行为 |
|---|---|
| schema 9，含 A2 列与 `tool_authorizations` | 可完整检查 proposal/tool/knowledge |
| schema 8 / 无 `tool_authorizations` | 不崩溃、不迁移；tool 域 `coverage=UNVERIFIABLE`，`limitations` 记 `TABLE_MISSING_PRE_E1`；其他域继续检查 |
| schema 7 / `knowledge_proposals` 无 A2 列 | 不崩溃、不迁移；提案转 legacy 规则，`limitations` 记 `SCHEMA_PRE_A2`；不把空列猜成新原子审批 |
| 真实研究库当前 v7（0 proposals、84 events、无 `tool_authorizations`） | 允许只读调用；报告 schema/tool 限制，状态不得 `CLEAN_VERIFIED`；零写入、零迁移、SHA256 不变 |

## 4. API 与报告 DTO（v0.2 调整）

### 4.1 接口（本轮不实现）

未来拟新增 `cognitive/recovery_inspector.py`：

- `RecoveryInspector(db_or_path)`
  - `inspect(scope="all", now=None) -> RecoveryReport`
  - `scope`：`all`（F1 已实现域）、`proposal:<id>`、`tool:<nonce|execution_id>`、`knowledge`；
  - `session:<id>`/`task:<id>`/`preference:<key>`/未知 scope → `UnsupportedRecoveryScopeError(code="SCOPE_NOT_IMPLEMENTED")`；
  - `tool/proposal` 目标不存在 → `RecoveryTargetNotFoundError(code="RECOVERY_TARGET_NOT_FOUND")`；
  - `now`：带时区 datetime 或 UTC ISO；naive/非法抛参数错误；默认当前 UTC，仅影响逻辑过期；
  - 不接收可写连接/管理器/handler/registry 写入入口，不暴露可执行业务方法；
- 未来测试文件拟为 `tests/test_d3_f1_recovery_inspector.py`（本轮不创建）。

### 4.2 `RecoveryReport` 顶层字段

| 字段 | 说明 |
|---|---|
| `report_version` | `"1"` |
| `generated_at` | UTC ISO，可用 `now` 固定用于确定性测试 |
| `scope` / `read_only` | 请求范围；`read_only=true` 固定 |
| `database_schema_version` | 只读 `PRAGMA user_version` |
| `status` / `coverage` | 见 2.5 与 4.4 |
| `findings` | 稳定排序的 `RecoveryFinding` 元组；含 INFO 正常/核验记录与问题/不可判定记录 |
| `summary` | 只读统计；四类语义分开计数，禁止 `success` 字段 |
| `limitations` | `RecoveryLimitation` 列表：`{code, domain, scope, explanation, evidence_refs}`；统一承载旧 schema/缺表/旧关联/未实现域/VOLATILE/不可观测/并发诊断，不再用含义模糊的“无问题”字段 |
| `recommended_action` | 顶层汇总的人工建议（`RecommendedAction` 对象，见 2.5）；仅建议，不执行 |
| `source_observation` | 可选诊断：主 DB/WAL 存在/大小/哈希前后、`data_version`、`concurrent_write_observed`、`hash_change_attribution`（`NO_CHANGE`/`EXTERNAL_OR_CONCURRENT_WRITE`/`UNKNOWN`）；辅助信息，不单独证明快照一致 |
| `snapshot_digest` | 单只读事务内业务行 canonical 排序摘要（诊断，不写库） |

### 4.3 `RecoveryFinding` 字段

`finding_id`（确定性只读 ID，如 `rfi_<12hex>`）、`domain`（proposal/tool/knowledge）、`target_type`、`target_id`、`classification`、`severity`（INFO/UNVERIFIABLE/CONTRADICTION）、`execution_semantics`、`coverage`、`requires_user_action`、`recommended_action`（RecommendedAction 对象）、`evidence_refs`、`raw_evidence_refs`、`failure_evidence`（适用时）、`replay_assessment`（仅适用时）、`explanation`、`limit_reason`（不可判定/旧记录必填）。

- `evidence_refs` 只含定位/关联 ID；**不回显原始 nonce、args、draft、reason、args_hash**；nonce 仅用 `authorization_ref="authref:<sha256前12>"`；
- `raw_evidence_refs` 保存原始表/行/字段哈希与解析错误，不伪造/补全历史值；
- `recommended_action` 与 `status/coverage` 独立，且 `automatic=false`、`executed_by_inspector=false`。

### 4.4 分类与四类执行语义（不合并 SUCCESS）

| classification | execution_semantics | 说明 |
|---|---|---|
| `COMMITTED` | `STATE_CHANGED` | 提案 APPLIED 已验证；或 E2 `NODE_DEPRECATED` 持久证据与领域变更一致 |
| `NOOP` | `NOOP` | 匹配 `TOOL_EXECUTION_NOOP`，授权/校验执行但领域状态无需改变；不得与 `COMMITTED` 合并 |
| `REJECTED_VERIFIED` | `NOT_APPLICABLE` | 提案 REJECTED，裁决/终态事件一致且无实体变更 |
| `APPLY_FAILED_NO_CHANGE` | `NOT_APPLICABLE` | 仅用于 `failure_evidence.level=RECORDED_COMPLETE` 的 PENDING 失败记录 |
| `PENDING_UNVERIFIABLE_HISTORY` | `UNVERIFIABLE` | 无可靠失败证据（含 `NOT_RECORDED` 不可观测）；不得称 CLEAN/已回滚 |
| `LEGACY_UNVERIFIABLE` | `UNVERIFIABLE` | 旧路径缺审批元数据/持久关联，无法证明是否孤写 |
| `LEGACY_INCONSISTENT` | `NOT_APPLICABLE`/`UNVERIFIABLE` | 有实证矛盾的旧历史 |
| `PROPOSAL_STATE_INCONSISTENT` | `NOT_APPLICABLE` | 新 A2 记录字段/事件/实体自相矛盾，或不可靠失败残留 |
| `AUTHORIZATION_ISSUED` | `NOT_APPLICABLE` | 有效/未过期 ISSUED，未执行 |
| `AUTHORIZATION_EXPIRED` | `NOT_APPLICABLE` | stored=ISSUED 且 `now >= expires_at` 的逻辑过期，只读判定 |
| `AUTHORIZATION_CANCELLED` | `NOT_APPLICABLE` | 已撤销，不可执行 |
| `AUTHORIZATION_STATE_MISMATCH` | `AUTHORIZATION_STATE_MISMATCH` | CONSUMED 缺/错/重复/孤立执行证据等需人工核对 |

- **REPLAYED 不伪造为持久历史**：精确重放不写库，报告只对已验证的 CONSUMED 凭证返回 `replay_assessment={"inspector_replayed":false,"expected_exact_retry_outcome":"REPLAYED","requires_original_binding":true,"replay_blocked":false}`；mismatch 返回 `replay_blocked=true`。`summary` 单独计 `replay_ready_consumed`，不统计历史重放次数，不与 `consumed_state_changed`/`consumed_noop` 合并；
- `summary` 分开统计：`proposals_checked/pending/applied_verified/rejected_verified/apply_failed_recorded/pending_unverifiable_history/proposal_inconsistent/legacy_proposals_unverifiable/legacy_inconsistent/tools_checked/authorizations_issued/authorizations_expired/authorizations_cancelled/consumed_state_changed/consumed_noop/consumed_mismatch/orphan_execution_evidence/replay_ready_consumed/legacy_tool_events_unlinked`，无 `success`。

**状态聚合**：任一 `CONTRADICTION` → `ISSUES_FOUND`；否则 `coverage=UNVERIFIABLE` → `UNVERIFIABLE`；否则 `coverage=PARTIAL` → `PARTIAL`；否则 `CLEAN_VERIFIED`（仅表示范围内无问题且覆盖完整，不表示无历史/无待办/无失败记录）。`coverage` 按最弱项聚合：`UNVERIFIABLE` < `PARTIAL` < `FULL`。

## 5. 提议审批恢复检查（A2/legacy）

### 5.1 APPLIED / REJECTED / PENDING

- **APPLIED**：核验行字段（`status=APPLIED`、`decision=APPROVED`、人类 `decided_by`、合法 UTC `decided_at`、非空 `execution_id/idempotency_key/request_fingerprint`、`result_json` 可解析且与行一致）、唯一 `PROPOSAL_APPLIED` 终态事件严格匹配（见 2.2）、无 `PROPOSAL_REJECTED`；按 CREATE_NODE/REVISE_NODE/CREATE_RELATION 核验实体（节点/meta.proposal_id、版本/唯一修订边界、关系字段）；通过 → `COMMITTED`/`STATE_CHANGED`/INFO；矛盾 → `PROPOSAL_STATE_INCONSISTENT`（CONTRADICTION，manual_review），零修改；
- **REJECTED**：核验 `status/decision/result_json`、唯一 `PROPOSAL_REJECTED` 事件（`entity_effect=NONE`）、无 APPLIED 事件、无 `node.meta.proposal_id` 实体；通过 → `REJECTED_VERIFIED`/`NOT_APPLICABLE`；矛盾 → `PROPOSAL_STATE_INCONSISTENT`；
- **PENDING**：必须无裁决元数据/终态事件/实体终态；按 2.3 失败证据三级处理：`RECORDED_COMPLETE` → `APPLY_FAILED_NO_CHANGE`；无失败事件/仅 NOT_RECORDED 不可观测 → `PENDING_UNVERIFIABLE_HISTORY`（`NO_PERSISTENT_ATTEMPT_MARKER`、`FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE`，coverage UNVERIFIABLE，manual_review）；不可靠残留 → `PROPOSAL_STATE_INCONSISTENT` 或 `PENDING_UNVERIFIABLE_HISTORY`，绝不 `APPLY_FAILED_NO_CHANGE`；允许先失败后成功，不把历史失败事件当矛盾。

### 5.2 legacy 保守降级

- 检测线索：缺 A2 列、A2 列全空且无 A2 终态事件、事件 `legacy:true` 或 key 以 `legacy:` 开头；
- 旧 `CREATE_NODE` + `node.meta.proposal_id` 可关联但无终态/审批元数据 → `LEGACY_UNVERIFIABLE`（PARTIAL，`LEGACY_MISSING_APPROVAL_METADATA`）；
- 旧 PENDING 的 proposal 已存在指向它的实体（如 `node.meta.proposal_id`）且无 APPLIED 事件 → `LEGACY_INCONSISTENT`（PARTIAL，manual_review，不自动补状态/删节点）；
- 旧 `REVISE_NODE`/`CREATE_RELATION` 无 `proposal_id` 持久关联 → `LEGACY_UNVERIFIABLE`（UNVERIFIABLE，`NO_PERSISTENT_PROPOSAL_LINK`，保留原始引用，不猜关联、不迁移）。

## 6. 工具授权与执行证据检查（E1/E2）

- 凭证行：`ISSUED`（逻辑过期判定）、`CANCELLED`、`CONSUMED` 字段/审批者/时间完整性检查；异常 → `AUTHORIZATION_STATE_MISMATCH`；
- `CONSUMED` 严格按 2.2 匹配唯一持久执行证据：
  - `NODE_DEPRECATED`（带 execution_id）全部匹配且节点/修订一致 → `COMMITTED`/`STATE_CHANGED`/INFO，`replay_assessment` 标预期 `REPLAYED` 但不执行；
  - `TOOL_EXECUTION_NOOP` 全部匹配且节点/version 一致 → `NOOP`/`NOOP`/INFO，不并入 STATE_CHANGED；
  - 缺失 → `AUTHORIZATION_STATE_MISMATCH`（`MISSING_DOMAIN_EVIDENCE`）；重复/多事件 → `DUPLICATE_EXECUTION_EVIDENCE`；字段错配 → `PAYLOAD_BINDING_MISMATCH`/`DOMAIN_EVIDENCE_MISMATCH`；孤立 → `ORPHAN_EXECUTION_EVIDENCE`；全部 manual_review、replay_blocked、零修改；
- 旧无 execution_id 的 `NODE_DEPRECATED` 只记 `LEGACY_EVENT_NO_EXECUTION_LINK`；`TOOL_EXECUTION_NOOP` 缺 execution_id 视为损坏/不一致而非 legacy；`tool_authorizations` 缺失 → tool 域 UNVERIFIABLE + `TABLE_MISSING_PRE_E1`，其他域继续；VOLATILE 工具日志 → `VOLATILE_TOOL_AUDIT_UNAVAILABLE`，不参与判定。

## 7. 只读安全不变量

- 每次 `inspect()` 独立 `mode=ro` 连接、单只读事务快照、结束 `ROLLBACK`；不写、不迁移、不建表/索引/临时对象；
- 不调用 `AuthorizedToolExecutor`、`ToolAuthorizationManager` 写方法、`StructureManager` 写方法、`AuditSinkAdapter`、模型或任何 handler；
- 不写检查审计；报告序列化不泄原始 nonce/args/draft/reason/hash；
- 文件哈希在主库无并发写入测试中作为辅助验证；并发场景依据 trace/只读连接/业务行快照说明归因，不误判检查器污染。

## 8. F1-T01–T15 具体测试定义（未来实现验收；本轮不写测试）

统一前置：临时库夹具；每个测试记录 `inspect()` 前后全表业务行快照、`sqlite_master` 对象清单、文件哈希（无并发写入子场景）；记录连接 trace。除特别说明外，断言检查器不写库、不调用 handler/模型/写管理器。

| ID | 测试定义与具体断言 |
|---|---|
| **F1-T01** | **只读不变量与并发写入归因**。① 无并发写者：对含代表数据的 v9 临时库执行 `scope=all`/`proposal:<id>`/`tool:<nonce>`/`knowledge`；断言 trace 仅 `BEGIN`、`SELECT`、只读 `PRAGMA`（`user_version/table_info/data_version`）、`ROLLBACK`，无任何写语句/DDL/COMMIT；所有业务表行数与全表快照、`sqlite_master` 对象清单、DB 文件哈希前后不变；无 `tool_authorizations` 新建表/索引/触发器。② WAL 并发写者：用测试屏障让外部线程在检查器持有只读快照期间提交一条写入；断言报告只反映单一快照（不混合前后两份行），trace 仍无写语句；允许主 DB/WAL 哈希变化，但 `source_observation.hash_change_attribution` 只能归因为 `EXTERNAL_OR_CONCURRENT_WRITE`（若 `data_version` 检测到）或 `UNKNOWN`，不得报告为检查器写入污染；检查器自身不创建任何 schema 对象。 |
| **F1-T02** | **APPLIED 三类型完整核验**。分别用 A2 `apply_proposal_once` 创建 CREATE_NODE、REVISE_NODE、CREATE_RELATION 的 APPLIED 记录及实体/修订/事件；执行 `inspect()`。断言每条 finding：`classification=COMMITTED`、`execution_semantics=STATE_CHANGED`、`severity=INFO`、`coverage=FULL`，证据引用含匹配 proposal_id/event_id/execution_id/实体 ID/版本；`summary.applied_verified=3`、`consumed_state_changed=0`；报告无 `SUCCESS` 聚合键；检查前后零写入。 |
| **F1-T03** | **REJECTED 与无实体约束**。原子 `decision="REJECT"` 生成 REJECTED 提案；断言 `REJECTED_VERIFIED`/`NOT_APPLICABLE`/INFO，终态事件为 `PROPOSAL_REJECTED` 且 `entity_effect=NONE`，无指向该 proposal 的节点；再合成“REJECTED 但存在 `node.meta.proposal_id` 指向它”夹具，断言 `PROPOSAL_STATE_INCONSISTENT`（CONTRADICTION，`ISSUES_FOUND`，manual_review），零修改。 |
| **F1-T04** | **有记录的 APPLY_FAILED 与后续重试**。注入实体写入故障并保证失败审计事件写入成功，A2 返回 `failure_audit=RECORDED`；断言检查结果：PENDING 提案 finding `APPLY_FAILED_NO_CHANGE`、`failure_evidence.level=RECORDED_COMPLETE`、列出失败 `event_id/attempt_id`、`severity=INFO`、不标 STATE_CHANGED、不标 mismatch；`summary.apply_failed_recorded=1`。再移除故障用同一 idempotency_key 重试成功：断言最终为 APPLIED/COMMITTED，历史失败事件仍保留且不构成矛盾，`failure_audit` 事件不被删除/改写。 |
| **F1-T05** | **failure_audit=NOT_RECORDED 不可观测性**。同时注入主事务故障与 `PROPOSAL_APPLY_FAILED` 写入故障，A2 返回 `failure_audit=NOT_RECORDED`；数据库仅有 PENDING 且无失败事件。断言：finding `PENDING_UNVERIFIABLE_HISTORY`、`severity=UNVERIFIABLE`、`execution_semantics=UNVERIFIABLE`、`coverage=UNVERIFIABLE`、顶层 `status=UNVERIFIABLE`（不得 CLEAN/ISSUES）；`failure_evidence.level=NOT_RECORDED_UNOBSERVABLE`；`limitations` 同时包含 `NO_PERSISTENT_ATTEMPT_MARKER`、`FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE`；`recommended_action.action=MANUAL_REVIEW` 且 `automatic=false`；数据库无伪造的失败事件，前后快照一致。 |
| **F1-T06** | **新记录终态/失败残留矛盾**。参数化夹具：① APPLIED 但缺 `PROPOSAL_APPLIED` 事件；② APPLIED 事件 `execution_id`/idempotency_key/approver 与行不一致；③ PENDING 却残留部分 `decision/execution_id/result_json` 或终态事件；④ 损坏/缺字段/不匹配 proposal 的 `PROPOSAL_APPLY_FAILED` 事件。断言每个均产出 `PROPOSAL_STATE_INCONSISTENT`（CONTRADICTION、`status=ISSUES_FOUND`、manual_review）或无法判定时 `PENDING_UNVERIFIABLE_HISTORY`，`failure_evidence.level=UNRELIABLE_OR_ABSENT`；不得误报为 `APPLY_FAILED_NO_CHANGE`/CLEAN；保留原始 `raw_evidence_refs`；零修改。 |
| **F1-T07** | **legacy 实证不一致**。合成旧 v7/v8 形态 PENDING CREATE_NODE，且节点 `meta.proposal_id` 指向它但无 APPLIED 事件；断言 `LEGACY_INCONSISTENT`、`coverage=PARTIAL`、`status=ISSUES_FOUND`、`recommended_action=MANUAL_REVIEW`、`limitations` 含 `NO_PERSISTENT_PROPOSAL_LINK`/关联缺失说明；不得自动补状态/删节点/写入或迁移；原始行/事件引用保留。 |
| **F1-T08** | **legacy 不可判定保守降级**。合成旧 PENDING REVISE_NODE、旧 PENDING CREATE_RELATION、旧 APPLIED 无 A2 元数据的 legacy 记录；断言 `LEGACY_UNVERIFIABLE`、`execution_semantics=UNVERIFIABLE`、`coverage=UNVERIFIABLE`（或有限关联时 `PARTIAL`）、`limitations` 含 `NO_PERSISTENT_PROPOSAL_LINK`/`SCHEMA_PRE_A2`/`LEGACY_MISSING_APPROVAL_METADATA`；`status` 不得 CLEAN，不猜 proposal/实体关联，不迁移、不补字段，零修改。 |
| **F1-T09** | **CONSUMED→STATE_CHANGED 严格关联**。临时 v9 库用 E2 执行 `deprecate_node` 成功，节点/修订/`NODE_DEPRECATED` 同事务提交；`inspect(tool:<nonce>)` 与 `scope=all`。断言 `classification=COMMITTED`、`execution_semantics=STATE_CHANGED`、`summary.consumed_state_changed=1`、`replay_ready_consumed=1`、`replay_assessment.inspector_replayed=false` 且 `expected_exact_retry_outcome=REPLAYED`；证据含 `authorization_ref/execution_id/event_id/node_id`；序列化报告不含原始 nonce/args/reason/args_hash；零写入、不消费不执行。 |
| **F1-T10** | **NOOP 与 STATE_CHANGED 分离**。先旧路径废弃节点，再对同节点执行 E2 授权 `deprecate_node` 得 NOOP/`TOOL_EXECUTION_NOOP`；检查断言 `classification=NOOP`、`execution_semantics=NOOP`、`summary.consumed_noop=1`、`consumed_state_changed=0`、`applied_verified=0`；不合并为 COMMITTED/SUCCESS；`replay_assessment` 仍只作预期 REPLAYED；节点/修订未再改变，旧 `NODE_DEPRECATED` 无 execution_id 只记 legacy limit 不误报孤立。 |
| **F1-T11** | **凭证/证据错配与重复/孤立**。参数化合成的 CONSUMED 夹具：缺 execution_id 或 consumed_at；无对应持久事件；事件 `tool/risk/side_effect_scope/approved_by/executor/target/domain_result` 任一不匹配；节点不存在/非 DEPRECATED/版本不符；同一 execution_id 有两条执行事件（即使一条匹配）；`TOOL_EXECUTION_NOOP` 缺 execution_id。断言全部不得判成功，分类 `AUTHORIZATION_STATE_MISMATCH`、语义 `AUTHORIZATION_STATE_MISMATCH`、`severity=CONTRADICTION`、`status=ISSUES_FOUND`、`recommended_action=MANUAL_REVIEW`、`replay_blocked=true`；不得借用同类型其他 execution_id 事件；零写入。 |
| **F1-T12** | **孤立执行事件与旧事件**。① 插入带 execution_id 的 NODE_DEPRECATED/TOOL_EXECUTION_NOOP 但无对应 CONSUMED 授权行 → `ORPHAN_EXECUTION_EVIDENCE`/`AUTHORIZATION_STATE_MISMATCH`、`summary.orphan_execution_evidence` 计数正确；② 旧 NODE_DEPRECATED 无 execution_id → 不作为 mismatch，仅 `LEGACY_EVENT_NO_EXECUTION_LINK` 限制与原始引用；③ 事件 payload 坏 JSON/缺必填字段 → 对应目标 mismatch 或 UNVERIFIABLE，不崩溃、不补写，零修改。 |
| **F1-T13** | **ISSUED/EXPIRED/CANCELLED 只读语义**。签发后以 `now` 在有效期内检查 → `AUTHORIZATION_ISSUED`/INFO；以 `now>=expires_at` 检查 → `AUTHORIZATION_EXPIRED`/INFO，stored 仍 `ISSUED`、未撤销/未消费/未执行；显式撤销过期凭证后检查 → `AUTHORIZATION_CANCELLED`/INFO；撤销有效凭证后检查 → CANCELLED；断言检查前后凭证行/业务表/文件哈希不变，`replay_assessment` 不提供执行成功预期；非法/缺失字段构造 → mismatch/manual_review。 |
| **F1-T14** | **schema 与损坏容错、历史保守降级**。① 临时 v7 库（无 A2 列）、v8 库（无 tool_authorizations）、v9 库 `knowledge_events.payload`/`result_json` 损坏、缺字段/缺表；执行 inspect 断言不崩溃、不迁移（`user_version`/表/列结构不变、文件哈希不变）；其他可检查域仍产出结果；`limitations` 含 `SCHEMA_PRE_A2`/`TABLE_MISSING_PRE_E1`/`CORRUPT_EVENT_PAYLOAD`/`CORRUPT_RESULT_JSON`；状态不得 CLEAN；损坏记录保留 `raw_evidence_refs`（表/行/字段哈希/parse_error），不补全历史值。② 真实研究库只读回归（若运行）断言 SHA256 不变、schema_version=7、无新表，报告不声称 CLEAN。 |
| **F1-T15** | **范围、报告契约、确定性与建议分离**。断言：① `scope=all` 的 `limitations` 必列 `DOMAIN_NOT_IMPLEMENTED`（session/task/preference）；显式 `session:/task:/preference:` 抛 `UnsupportedRecoveryScopeError`；未知 proposal/tool 抛 `RecoveryTargetNotFoundError`；非法 scope/naive now 抛参数错误；② 同一 DB 快照同一 `scope/now` 重复 `inspect()` 的 `to_dict()` 完全相等，findings 排序 `(domain,target_type,target_id,classification,limit_reason,finding_id)` 稳定，`finding_id` 确定性；③ `RecoveryReport`/`RecoveryFinding` 为 frozen，顶层/top finding 明确分离 `status`、`coverage`、`limitations`、`recommended_action`；无 `success` 键，四类 `execution_semantics` 分开计数；`recommended_action` 仅白名单且 `automatic=false/executed_by_inspector=false`，不含自动 replay/apply/repair/consume/execute；④ monkeypatch 哨兵断言未调用任何模型、工具 handler、授权 consume/issue/cancel、A2 apply API；报告字段不含原始 nonce/args/draft/reason/args_hash。 |

## 9. 设计定稿评审边界

- 本文件仅完成 F1 设计定稿；未新增/修改 `cognitive/recovery_inspector.py`、测试文件、业务代码、schema、冻结报告或真实研究库。
- 等待评审对本稿五项定稿约束与 F1-T01–T15 给出接受/修改/拒绝决定；在明确批准 F1 实现前，不写实现代码、不跑新测试、不迁移真实库。
- F2、D3 第二/三批、M6-B4、Qwen、Teacher、GPU、参数训练仍未授权；真实研究库保持只读，SHA256 基线仍为 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`。
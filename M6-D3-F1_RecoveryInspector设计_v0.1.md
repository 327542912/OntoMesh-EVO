# M6-D3-F1：RecoveryInspector 第一阶段设计 v0.1

日期：2026-12-22
范围：D3-F1 RecoveryInspector 第一阶段（只读恢复检查设计）
状态：**仅设计，待评审**；不批准 F1 实现、F2、D3 第二/三批或其他未授权阶段。
前提：D3-A1、A2、E1、E2 已通过评审并整体冻结（见 `M6-D3_第一批冻结记录_v1.0.md`）。

## 1. 范围与边界

### 1.1 本设计覆盖

F1 第一阶段只解决：**崩溃或状态不一致后，能否只读地判断哪些操作已完成、哪些无法证明、哪些需要人工核对。**

本阶段检查以下已实现领域：

1. **提议审批**（A2）：`knowledge_proposals`、`PROPOSAL_CREATED/APPLIED/REJECTED/APPLY_FAILED`、对应节点/关系/修订实体；
2. **工具授权与执行**（E1/E2）：`tool_authorizations`、`NODE_DEPRECATED`/`TOOL_EXECUTION_NOOP` 持久执行证据、领域状态；
3. **知识领域持久历史**（M1/A1/A2/E2）：节点、关系、修订、事件及其可追溯关联；
4. **旧历史与缺失关联**：旧 schema、旧审批路径、缺少 `proposal_id` 或 `execution_id` 关联的记录，明确 `LEGACY_UNVERIFIABLE`/`LEGACY_INCONSISTENT`；
5. **审计可恢复边界**：A4 `AuditQuery` 只读查询契约不变；`ToolRegistry.audit_log` 仍是 `VOLATILE`，不可由 RecoveryInspector 恢复或冒充持久证据。

### 1.2 本设计明确不覆盖/不做

- 未实现会话（D2-B）、个人任务（D2-C）、个人偏好（D2-D），因此 F1 第一阶段不检查这些域；`scope=all` 仅表示“F1 当前已实现域”，并在 `scope_limits` 明示 `session/task/preference` 未实现，不得把未检查域报告为干净；
- 不实现 D3-F2、自动修复、自动回滚、自动重新审批、自动重放、自动重新执行工具、自动补事件/补状态/迁移历史数据；
- 不新增表、不新增 `AuditSource`、不改 schema（仍为 v9）、不改 A1/A2/E1/E2 冻结代码或测试、不改 A4 契约；
- 不修改真实研究库：只允许 `sha256sum` 与 SQLite `mode=ro` 只读访问；
- 不调用模型、不构造/调用 `AuthorizedToolExecutor.execute_authorized`、不调用任何 handler、不调用 `ToolAuthorizationManager.issue/consume/cancel`、不调用 `StructureManager.apply_proposal_once/apply_structure`；
- 不写恢复审计事件：检查行为本身不落库；若未来要记录检查动作，必须另行设计为独立可审计操作，不得修改业务状态；
- 不启动 F1 代码实现、F2、M6-B4、Qwen、Teacher、GPU 或参数训练。

## 2. 事实源、只读连接与 schema 兼容

### 2.1 读取的持久表

F1 实现（未来阶段）只读取：

- `PRAGMA user_version`、`sqlite_master`、`PRAGMA table_info(...)`（只读元数据）；
- `knowledge_proposals`（含 A2 裁决列，若存在）；
- `knowledge_events`（提议事件、领域事件、E2 执行证据）；
- `knowledge_nodes`、`knowledge_relations`、`knowledge_node_revisions`；
- `tool_authorizations`（若存在；旧 schema 不存在时不得报错崩溃、不得迁移）；
- 现有校验/审计表仅在需要核验引用时只读，不修改。

不读取/不信任：`ToolRegistry.audit_log` 作为持久事实源（可为空/重启丢失）；任何进程内缓存、内存审批表、未提交事务状态。

### 2.2 只读快照要求

- 每次都通过 `Database(path, readonly=True)` 重新打开独立 `mode=ro` 连接，不接收可写连接替代；
- 在一次 `inspect()` 内使用单个只读事务快照（`BEGIN` 后所有 SELECT，结束 `ROLLBACK`），保证跨表读取一致视图；
- 禁止 `init_schema()`、DDL、`PRAGMA` 写入、`INSERT/UPDATE/DELETE`、`COMMIT`、临时表、迁移脚本；
- 不因检查而打开写事务；不因检查而改变 SQLite 文件字节（`sha256` 前后一致）；
- 对缺表/缺列/坏 JSON 容错：转换为报告中的 `schema_limits`/`legacy_limits`/finding，不抛出半截结果，不自动修复。

### 2.3 schema 兼容矩阵

| 数据库形态 | F1 行为 |
|---|---|
| schema 9 且 `tool_authorizations` 存在、`knowledge_proposals` 含 A2 列 | 可按本设计完整检查三个已实现域 |
| schema 8 / 无 `tool_authorizations` | 不崩溃、不迁移；`tool` 域返回 `coverage=UNVERIFIABLE` + `legacy_limits`（`TABLE_MISSING_PRE_E1`）；已存在的 proposals/knowledge 仍按只读规则检查 |
| schema 7 或 `knowledge_proposals` 无 A2 列 | 不崩溃、不迁移；提案按 legacy 规则检查，`legacy_limits` 记录 `SCHEMA_PRE_A2`；不得把旧空白字段猜成新原子审批结果 |
| 真实研究库当前 v7（0 proposals、84 events、无 `tool_authorizations`） | 只读检查可运行；明确报告 schema/tool 覆盖限制，不得声称 `CLEAN_VERIFIED`，不得写入/迁移 |

## 3. 只读 API 与报告 DTO

### 3.1 未来实现的接口边界（本轮不创建文件）

拟新增 `cognitive/recovery_inspector.py`（仅设计目标，未实现），提供：

- `RecoveryInspector(db_or_path)`
  - `inspect(scope="all", now=None) -> RecoveryReport`
  - `scope` 接受：`all`（F1 已实现域）、`proposal:<id>`、`tool:<nonce|execution_id>`、`knowledge`（知识域全局只读检查）。
  - `session:<id>`、`task:<id>`、`preference:<key>` 及其他未识别 scope 显式抛 `UnsupportedRecoveryScopeError(code="SCOPE_NOT_IMPLEMENTED")`，不得静默返回干净报告。
  - `tool:<execution_id>` / `tool:<nonce>` 未找到对象抛 `RecoveryTargetNotFoundError(code="RECOVERY_TARGET_NOT_FOUND")`；不得自动搜索猜测或降格为干净。
  - `now` 支持带时区 datetime 或 UTC ISO 字符串（用于可重复测试过期判定），naive/非法时间抛参数错误；默认当前 UTC。`now` 只影响逻辑过期判断，不改变数据库行。
  - `inspect()` 不接收可写连接/管理器/handler/registry 作为写入入口；不暴露可调用业务写方法。

### 3.2 `RecoveryReport` 顶层字段（报告格式版本 1）

frozen/不可变 DTO，`to_dict()` 仅输出 JSON 安全值，字段如下：

| 字段 | 语义 |
|---|---|
| `report_version` | 固定 `"1"` |
| `generated_at` | UTC ISO；测试可注入 `now` |
| `scope` | 实际检查 scope 字符串 |
| `read_only` | 固定 `true` |
| `database_schema_version` | 只读 `PRAGMA user_version` 值（缺失为 `0`/`None` 并说明） |
| `status` | `CLEAN_VERIFIED` / `ISSUES_FOUND` / `PARTIAL` / `UNVERIFIABLE` |
| `coverage` | `FULL` / `PARTIAL` / `UNVERIFIABLE`，按最弱证据聚合 |
| `findings` | `RecoveryFinding` 稳定排序元组；含已验证正常记录（INFO）与问题/不可判定记录 |
| `summary` | 只读统计计数；禁止出现笼统 `success` 字段，四类结果分开计数（见 3.4） |
| `legacy_limits` | 旧历史/缺 schema/缺关联限制列表，如 `NO_PERSISTENT_PROPOSAL_LINK`、`LEGACY_EVENT_NO_EXECUTION_LINK`、`VOLATILE_TOOL_AUDIT_UNAVAILABLE`、`SCHEMA_PRE_A2`、`TABLE_MISSING_PRE_E1`、`FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE` |
| `scope_limits` | 未实现/未检查域说明；F1 `scope=all` 固定列出 `session`、`task`、`preference` 为 `NOT_IMPLEMENTED_IN_F1` |

状态聚合优先级（固定，不因报告实现调整而改变）：

1. 任一 finding 为 `CONTRADICTION`（存在实证矛盾）→ `status=ISSUES_FOUND`；
2. 否则 `coverage=UNVERIFIABLE` → `status=UNVERIFIABLE`；
3. 否则 `coverage=PARTIAL` → `status=PARTIAL`；
4. 否则 `coverage=FULL` 且无 `CONTRADICTION`/`UNVERIFIABLE` finding → `status=CLEAN_VERIFIED`（表示“已检查范围内无需要人工处理的问题且覆盖完整”，不表示没有历史记录、没有失败尝试或没有待审批项；正常记录以 INFO finding 呈现）。

`coverage` 聚合：`FULL`（schema 支持、范围内记录均可核验）→ `PARTIAL`（部分可核验/旧记录有限关联/部分域不可用但有可核验部分）→ `UNVERIFIABLE`（存在无法证明的范围内记录、缺关键表或坏 payload 使该目标无法判定）；取最弱项。

### 3.3 `RecoveryFinding` 字段

- `finding_id`：稳定的只读定位 ID（由 `domain/target_type/target_id/classification/limit_reason/evidence_ids` 的确定性哈希生成，如 `rfi_<12hex>`；不写库、不作为业务 ID）；
- `domain`：`proposal` / `tool` / `knowledge`（F1 范围内）；
- `target_type` / `target_id`：准确对象（`proposal`/`node`/`relation`/`authorization`/`event`/`knowledge`）；不可关联的旧记录只写类别与缺失原因，不猜测对象；
- `classification`：见 3.4；
- `severity`：`INFO` / `UNVERIFIABLE` / `CONTRADICTION`；
- `execution_semantics`：`STATE_CHANGED` / `NOOP` / `REPLAYED` / `AUTHORIZATION_STATE_MISMATCH` / `NOT_APPLICABLE` / `UNVERIFIABLE`；
- `coverage`：`FULL` / `PARTIAL` / `UNVERIFIABLE`；
- `requires_user_action`：布尔；只有 `CONTRADICTION` 或需要人工确认的不可判定记录为 `true`；
- `safe_next_actions`：白名单动作名列表：`manual_review`、`inspect_domain_state`、`retry_new_attempt`；**绝不包含** `auto_replay`、`auto_apply`、`auto_repair`、`auto_consume`、`auto_execute`；
- `evidence_refs`：只含定位/关联证据（`proposal_id`、`node_id`、`relation_id`、`version`、`event_id`、`execution_id`、`authorization_ref`、`attempt_id`、`idempotency_key` 等）；**不输出原始 nonce、args、draft、reason、args_hash 或完整用户参数**；nonce 只以 `authorization_ref`（nonce 的 SHA-256 前 12 位，前缀 `authref:`）出现；
- `explanation`：非误导性中文/结构化解释；不得把不可判定说成“已回滚/未发生”，不得把 no-op 说成“已改变状态”；
- `limit_reason`：不可判定/旧记录必填，如 `NO_PERSISTENT_PROPOSAL_LINK`、`NO_PERSISTENT_EXECUTION_EVIDENCE`、`MISSING_DOMAIN_EVIDENCE`、`PAYLOAD_BINDING_MISMATCH`、`DUPLICATE_EXECUTION_EVIDENCE`、`ORPHAN_EXECUTION_EVIDENCE`、`CORRUPT_EVENT_PAYLOAD`、`TABLE_MISSING_PRE_E1`、`NO_PERSISTENT_ATTEMPT_MARKER`、`FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE`、`LEGACY_MISSING_APPROVAL_METADATA`。

### 3.4 分类与四类执行语义（不可合并为 SUCCESS）

F1 不定义笼统 `SUCCESS` 分类。固定区分：

| classification | execution_semantics | 含义 |
|---|---|---|
| `COMMITTED` | `STATE_CHANGED` | 有持久证据证明领域状态实际发生变更：提案 APPLIED 且实体/事件一致；或 E2 `NODE_DEPRECATED` 已提交并绑定 execution_id |
| `NOOP` | `NOOP` | 有持久 `TOOL_EXECUTION_NOOP` 执行证据；授权/校验已执行但领域状态无需改变；不得与 `COMMITTED`/`STATE_CHANGED` 合并 |
| `REJECTED_VERIFIED` | `NOT_APPLICABLE` | 提案 REJECTED，裁决/事件一致且无实体变更 |
| `APPLY_FAILED_NO_CHANGE` | `NOT_APPLICABLE` | 有持久 `PROPOSAL_APPLY_FAILED`、提案仍 PENDING、无终态/无实体变更；`failure_audit=RECORDED`（事件存在） |
| `PENDING_UNVERIFIABLE_HISTORY` | `UNVERIFIABLE` | 提案 PENDING 且无持久失败证据；A2 无 `PROPOSAL_APPLY_ATTEMPTED`，无法区分“从未尝试 / 提交前崩溃未记录 / `failure_audit=NOT_RECORDED`”；不得称为 CLEAN 或 INTERRUPTED_NO_CHANGE |
| `LEGACY_UNVERIFIABLE` | `UNVERIFIABLE` | 旧路径缺审批元数据或实体持久关联，无法证明上次执行是否落盘；coverage 为 UNVERIFIABLE/PARTIAL |
| `LEGACY_INCONSISTENT` | `NOT_APPLICABLE`/`UNVERIFIABLE`（按证据） | 有实证矛盾的旧历史（例如节点 meta 指向 PENDING proposal 且无 APPLIED 事件） |
| `PROPOSAL_STATE_INCONSISTENT` | `NOT_APPLICABLE` | 新 A2 记录字段/终态事件/实体链接自相矛盾（非正常旧格式） |
| `AUTHORIZATION_ISSUED` | `NOT_APPLICABLE` | 有效或未过期 ISSUED 凭证，尚未执行；不得自动消费/执行 |
| `AUTHORIZATION_EXPIRED` | `NOT_APPLICABLE` | stored=ISSUED 且 `now >= expires_at` 的逻辑过期；只读报告，不撤销/不重置 |
| `AUTHORIZATION_CANCELLED` | `NOT_APPLICABLE` | 已撤销凭证；执行不可用 |
| `AUTHORIZATION_STATE_MISMATCH` | `AUTHORIZATION_STATE_MISMATCH` | 授权状态与持久领域证据不一致：`CONSUMED` 缺证据/错配、重复执行证据、孤立执行事件等；只读报告需人工核对 |

**REPLAYED 的恢复语义**：E2 的精确重放不写任何表，因此数据库中没有“曾经重放过”的持久痕迹；RecoveryInspector 不得伪造/推断历史 `REPLAYED` 记录。对已核验的 `CONSUMED` 凭证，在 finding 的 `replay_assessment` 中返回：

```json
{
  "inspector_replayed": false,
  "expected_exact_retry_outcome": "REPLAYED",
  "requires_original_binding": true,
  "replay_blocked": false
}
```

其中 `expected_exact_retry_outcome="REPLAYED"` 仅表示“调用方持原始完整请求再次调用 E2 时的预期语义”，不表示检查器已执行重放；对 `AUTHORIZATION_STATE_MISMATCH` 返回 `replay_blocked=true` 且不提供成功预期。`summary` 单独统计 `replay_ready_consumed`，不统计历史 REPLAYED 次数，不与 `consumed_state_changed`/`consumed_noop` 合并。

`summary` 计数固定分开：`proposals_checked`、`pending`、`applied_verified`、`rejected_verified`、`apply_failed_recorded`、`pending_unverifiable_history`、`proposal_inconsistent`、`legacy_proposals_unverifiable`、`legacy_inconsistent`、`tools_checked`、`authorizations_issued`、`authorizations_expired`、`authorizations_cancelled`、`consumed_state_changed`、`consumed_noop`、`consumed_mismatch`、`orphan_execution_evidence`、`replay_ready_consumed`、`legacy_tool_events_unlinked`；无 `success` 字段。

## 4. 提议审批恢复检查（D2-A / A2）

### 4.1 新原子审批记录（A2，schema 含裁决列）

对每个 proposal 读取行、`PROPOSAL_*` 事件、`result_json` 与关联实体，按状态处理：

**APPLIED**

- 字段必须满足：`status='APPLIED'`、`decision='APPROVED'`、`decided_by` 为人类 `user[:id]`（legacy 标记除外）、`decided_at` 为合法 UTC ISO、`execution_id`/`idempotency_key`/`request_fingerprint` 非空、`result_json` 解析为 dict 且 `proposal_id/status/decision` 与行一致；
- 恰好存在一个 `PROPOSAL_APPLIED` 终态事件，target 为 `proposal:<id>`，payload 的 `execution_id/idempotency_key/attempt_id/approver/decided_at/decision/action/kind/entity_effect=COMMITTED/result` 与 proposal 行和 `result_json` 一致；不存在 `PROPOSAL_REJECTED` 终态事件；
- 允许历史上存在先失败后成功的 `PROPOSAL_APPLY_FAILED`（重试同 key 正常产生新 attempt_id/execution_id）；不允许 APPLIED 之后又出现 `PROPOSAL_APPLY_FAILED`（按时间/事件顺序报告不一致）；
- 实体证据按 kind：
  - `CREATE_NODE`：`result_json.node_id` 节点存在，`node.meta.proposal_id == proposal_id`，节点版本不小于结果 version；无节点/meta 不符 → `PROPOSAL_STATE_INCONSISTENT`；
  - `REVISE_NODE`：`result_json.node_id` 节点存在，当前 version 不小于结果 version，且存在与结果版本边界一致的 `knowledge_node_revisions` 记录；否则不一致（若记录为 legacy 无 A2 元数据则转 4.2）；
  - `CREATE_RELATION`：`result_json.relation_id` 关系存在，source/target/type 与提案 payload 一致；否则不一致（legacy 转 4.2）；
- 全部通过：finding `classification=COMMITTED`、`execution_semantics=STATE_CHANGED`、`severity=INFO`、`requires_user_action=false`；`evidence_refs` 包含 `proposal_id`、`event_id`、`execution_id`、实体 ID 与版本；`summary.applied_verified += 1`；
- 任意字段/终态事件/实体证据矛盾：`PROPOSAL_STATE_INCONSISTENT`（`CONTRADICTION`，`requires_user_action=true`，`safe_next_actions=[manual_review, inspect_domain_state]`），不补写事件、不修改 proposal/实体。

**REJECTED**

- 字段：`status='REJECTED'`、`decision='REJECTED'`、审批者/时间/执行字段与 A2 记录规则一致、`result_json` 状态/决定一致；
- 恰好一个 `PROPOSAL_REJECTED` 终态事件，`entity_effect=NONE`，payload 与行一致；不存在 `PROPOSAL_APPLIED`；不得存在 `node.meta.proposal_id` 指向该 proposal 的节点（有则视为矛盾）；
- 通过：`REJECTED_VERIFIED`、`severity=INFO`、`semantics=NOT_APPLICABLE`；矛盾：`PROPOSAL_STATE_INCONSISTENT`（CONTRADICTION，manual_review）。

**PENDING**

- 行必须保持 A2 未裁决形态：`decision/decided_by/decided_at/execution_id/idempotency_key/request_fingerprint` 为空串，`result_json` 为 `{}`；不得存在 `PROPOSAL_APPLIED`/`PROPOSAL_REJECTED` 终态事件（存在则 `PROPOSAL_STATE_INCONSISTENT`）；部分裁决列非空也判 `PROPOSAL_STATE_INCONSISTENT`；
- 存在至少一个合法 `PROPOSAL_APPLY_FAILED` 事件（target 为该 proposal，payload 包含 `proposal_id/attempt_id/idempotency_key/approver/failure_stage/error_code/error_summary/state_unchanged=true`，且无终态事件）：
  - finding `APPLY_FAILED_NO_CHANGE`，`severity=INFO`，`execution_semantics=NOT_APPLICABLE`，`requires_user_action=false`（提示可重新发起审批；安全动作保留 `retry_new_attempt`、`manual_review`），`evidence_refs` 列出全部失败事件 ID 与 attempt_id；
  - 多个合法失败事件可依次保留；若事件坏 payload/`state_unchanged` 非 true/字段不匹配 → `PROPOSAL_STATE_INCONSISTENT`；
- **无任何失败事件**：A2 未引入 `PROPOSAL_APPLY_ATTEMPTED`，因此无法在数据库中证明是否曾失败且 `failure_audit=NOT_RECORDED`，也无法区分“从未尝试”和“提交前崩溃且失败事件未写入”：
  - finding `PENDING_UNVERIFIABLE_HISTORY`，`severity=UNVERIFIABLE`、`coverage=UNVERIFIABLE`、`requires_user_action=true`、`limit_reason=NO_PERSISTENT_ATTEMPT_MARKER`；
  - `legacy_limits` 同时补充 `FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE`（说明响应中的 `failure_audit=NOT_RECORDED` 没有持久记录，检查器不得补造 `PROPOSAL_APPLY_FAILED`）；
  - **禁止**将该 PENDING 标为 `CLEAN_VERIFIED`、`INTERRUPTED_NO_CHANGE` 或声称“从未执行”；安全动作仅 `manual_review`、`retry_new_attempt`（新尝试由用户显式发起，检查器不调用 API）。

### 4.2 旧版/legacy 提议（无 A2 裁决元数据或旧路径产物）

判定 legacy 的只读线索：A2 列全空/表缺列、`result_json='{}'` 且无 A2 终态事件、事件带 `legacy:true` 或 `idempotency_key` 以 `legacy:` 开头。legacy 记录永不标 `CLEAN_VERIFIED`；按其可关联证据区分：

| 旧记录形态 | 分类 | coverage / limit_reason / 动作 |
|---|---|---|
| legacy `CREATE_NODE`，节点 `meta.proposal_id` 指向该 proposal，proposal 状态 APPLIED 且无终态事件 | `LEGACY_UNVERIFIABLE`（实体存在但不证明原子审批/审批者） | `PARTIAL`，`LEGACY_MISSING_APPROVAL_METADATA`；`safe_next_actions=[manual_review, inspect_domain_state]` |
| legacy PENDING `CREATE_NODE`（或任何 kind），已有节点 `meta.proposal_id` 指向该 proposal 且无 APPLIED 事件 | `LEGACY_INCONSISTENT` | `PARTIAL`，`NO_PERSISTENT_PROPOSAL_LINK`/`ENTITY_LINK_WITHOUT_TERMINAL_EVENT`；`manual_review`，不自动补状态/删节点 |
| legacy `REVISE_NODE`/`CREATE_RELATION`（APPLIED 或 PENDING），修订/关系无 `proposal_id` 持久关联 | `LEGACY_UNVERIFIABLE` | `UNVERIFIABLE`，`NO_PERSISTENT_PROPOSAL_LINK`；列入 `legacy_limits`，不得推断未执行，零修改 |
| legacy core 表（v7）缺 A2 列 | 同上按状态判断，`legacy_limits` 加 `SCHEMA_PRE_A2` | 不因缺列崩溃，不迁移 |

`PROPOSAL_CREATED` 缺失/损坏只在其与当前新原子记录矛盾时报告 `PROPOSAL_STATE_INCONSISTENT`；旧历史缺失 `PROPOSAL_CREATED` 记 legacy limit，不猜测创建者。

## 5. 工具授权与执行证据恢复检查（E1/E2）

### 5.1 凭证行基础检查

读取 `tool_authorizations`（若存在）：

- `ISSUED`：`consumed_execution_id/consumed_at/cancelled_by/cancelled_at` 必须为空；`expires_at` 可解析；`now < expires_at` → `AUTHORIZATION_ISSUED`（INFO），`now >= expires_at` → `AUTHORIZATION_EXPIRED`（INFO，只读逻辑判定，不撤销/不改成 CANCELLED）；`issued_by` 对 HIGH_LOCAL 必须是人类 `user[:id]`，否则 `AUTHORIZATION_STATE_MISMATCH`/需人工核对；
- `CANCELLED`：`cancelled_by`（人类 `user[:id]`）、`cancelled_at` 合法非空，`consumed_execution_id/consumed_at` 为空；否则 `AUTHORIZATION_STATE_MISMATCH`；分类 `AUTHORIZATION_CANCELLED`（INFO，不消费、不执行）；
- `CONSUMED`：`consumed_execution_id` 非空、`consumed_at` 合法 UTC、`cancelled_*` 为空（E1 CHECK/触发器保证，但检查器仍核验）；否则 `AUTHORIZATION_STATE_MISMATCH`；
- 其他 status/非法字段/损坏时间 → `AUTHORIZATION_STATE_MISMATCH`，不尝试修正。

### 5.2 CONSUMED 与持久领域执行证据一致性

在同一个只读快照中，建立索引：`knowledge_events` 中 payload 解析为 dict 且含非空 `execution_id` 的事件。对每个 `CONSUMED` 凭证的 `consumed_execution_id`：

1. 查找匹配的持久执行事件，仅接受 E2 已知执行事件类型：`NODE_DEPRECATED`、`TOOL_EXECUTION_NOOP`；旧 `NODE_DEPRECATED` 没有 `execution_id` → 属于 legacy 领域历史，不算 E2 证据，列入 `legacy_limits: LEGACY_EVENT_NO_EXECUTION_LINK`；
2. 0 条匹配 → `AUTHORIZATION_STATE_MISMATCH`，`limit_reason=MISSING_DOMAIN_EVIDENCE`、`coverage=UNVERIFIABLE`、`requires_user_action=true`、`safe_next_actions=[manual_review, inspect_domain_state]`，**禁止**根据 `CONSUMED` 声称成功或重新执行；
3. 多于 1 条匹配 → `AUTHORIZATION_STATE_MISMATCH`，`limit_reason=DUPLICATE_EXECUTION_EVIDENCE`（除非可证明是历史损坏，仍只报告人工核对）；
4. 恰好 1 条：逐项校验 payload 绑定：
   - `payload.tool == auth.tool_name`；
   - `payload.risk == auth.risk`；
   - `payload.side_effect_scope == auth.side_effect_scope`；
   - `payload.approved_by == auth.issued_by`；
   - `payload.executor` 非空且等于事件 `actor`（E2 handler 以 executor 写 actor）；
   - `payload.domain_result` 是 dict；`event.target_type == "node"` 时 `target_id` 等于 `domain_result.node_id` 且节点存在；
   - 任一不匹配 → `AUTHORIZATION_STATE_MISMATCH`，`limit_reason=PAYLOAD_BINDING_MISMATCH`；不把该事件当作成功证据；
5. 证据类型分支：
   - **`NODE_DEPRECATED`**（含 execution_id）：要求节点存在、当前状态 `DEPRECATED`、`domain_result.node_status == "DEPRECATED"`、`node.id == domain_result.node_id`；`domain_result.previous_status` 与 `node_version` 合理一致；存在与本次废弃对应的 `TRANSITION` 修订（若记录可唯一匹配）；全部满足 → `classification=COMMITTED`、`execution_semantics=STATE_CHANGED`、`severity=INFO`，`replay_assessment` 设置为精确重试预期 `REPLAYED`（但 `inspector_replayed=false`）；节点不存在/状态矛盾/版本矛盾 → `AUTHORIZATION_STATE_MISMATCH`（`DOMAIN_EVIDENCE_MISMATCH`），不自动补写/重执行；
   - **`TOOL_EXECUTION_NOOP`**：要求节点存在、状态 `DEPRECATED`、`domain_result.node_status/previous_status` 均为 `DEPRECATED`、`domain_result.node_version` 与节点当前 version 一致（DEPRECATED 后不可再修订）；满足 → `classification=NOOP`、`execution_semantics=NOOP`、`severity=INFO`；`replay_assessment` 同样给出精确重试预期 `REPLAYED`；不把 noop 记入 `consumed_state_changed`，也不记入 `applied_verified`；
6. 事件类型/JSON 损坏、payload 缺 `execution_id` 但类型为 `TOOL_EXECUTION_NOOP`、或执行证据无对应 `CONSUMED` 凭证（`ORPHAN_EXECUTION_EVIDENCE`）→ `AUTHORIZATION_STATE_MISMATCH` + `manual_review`；不得自动删除/补写授权行或事件。

### 5.3 孤立事件与旧历史

- 全量扫描 `knowledge_events`：任何带非空 `payload.execution_id` 的 E2 执行事件，若在 `tool_authorizations.consumed_execution_id` 中找不到匹配 CONSUMED 行 → `ORPHAN_EXECUTION_EVIDENCE`（`AUTHORIZATION_STATE_MISMATCH`，CONTRADICTION，manual_review）；
- 旧 `NODE_DEPRECATED` 不带 `execution_id`：仅作为 legacy 领域历史，列入 `legacy_limits: LEGACY_EVENT_NO_EXECUTION_LINK`，不作为 E1/E2 授权不一致；
- `tool_authorizations` 表缺失：tool 域 `coverage=UNVERIFIABLE`、`legacy_limits: TABLE_MISSING_PRE_E1`，不崩溃、不创建表/迁移；
- `ToolRegistry.audit_log` 内存日志：报告 `legacy_limits: VOLATILE_TOOL_AUDIT_UNAVAILABLE`；F1 不从它推断持久执行结果，也不写回；若重启后丢失，不将其当作新的异常 finding（只是不可恢复限制）。

## 6. 范围解析与只读安全约束

### 6.1 范围语义

- `scope=all`：检查 F1 已实现域（proposal/tool/knowledge）并做跨域执行证据关联；`scope_limits` 明示未实现会话/任务/偏好，不能把未实现域当作 CLEAN；
- `scope=proposal:<id>`：只检查该 proposal 及其关联实体/事件，不扫描无关对象；目标不存在抛 `RecoveryTargetNotFoundError`；
- `scope=tool:<nonce|execution_id>`：按凭证行（nonce 或 consumed_execution_id）或孤立执行事件定位；输出不得回显原始 nonce；目标不存在抛 `RecoveryTargetNotFoundError`；
- `scope=knowledge`：知识域全局只读一致性检查（不检查未实现域）；
- 所有范围内查找均为纯 SELECT；无写入、无锁表升级、不执行 `BEGIN IMMEDIATE`。

### 6.2 只读不变量

未来实现必须满足并测试：

- 每次 `inspect()` 打开独立 `mode=ro` 连接；trace 中只允许 `BEGIN`、`SELECT`、`PRAGMA user_version`/`table_info` 等只读语句与最终 `ROLLBACK`；禁止 `INSERT/UPDATE/DELETE/COMMIT/DDL/CREATE/DROP/ALTER/VACUUM`；
- 不允许调用 `Database.init_schema/reset/transaction/write_unit`、`AuthorizedToolExecutor`、`ToolAuthorizationManager` 写方法、`StructureManager` 写方法、`AuditSinkAdapter` 写方法；
- 不调用模型/工具 handler/回声适配器；不执行任何“确认后再试”的副作用；
- 检查前后真实/临时数据库文件 `sha256`、全表快照、row count 完全一致；
- 坏 payload 的容错不通过写临时表实现，纯内存解析并输出显式 finding/limit；
- 报告本身不写 `knowledge_events`/`tool_authorizations`/任何审计表。

### 6.3 与 A4 审计的边界

- `AuditQuery`/`AuditQueryAdapter` 的 A4 契约、来源映射和 `TOOL_AUDIT=VOLATILE` 不变；F1 可在只读结果中引用 `knowledge:<event_id>` 作为证据，不新增 `AuditSource`；
- F1 不把 `TOOL_EXECUTION_NOOP` 与 `NODE_DEPRECATED` 混成单一 `SUCCESS`；事件/报告分类必须保留 `STATE_CHANGED`、`NOOP`、`REPLAYED`（仅重试预期）、`AUTHORIZATION_STATE_MISMATCH` 的区分；
- 没有持久 `execution_id` 的旧事件保留其原始语义，不补造关联。

## 7. F1 未来实现测试契约（本轮不写测试）

以下是批准 F1 实现后必须覆盖的测试契约，当前仅设计冻结：

| ID | 场景 | 必须断言 |
|---|---|---|
| F1-T01 | 只读不变量 | `inspect()` 前后数据库 `sha256`/全表快照/行数不变；trace 只有只读 SELECT/READ PRAGMA/BEGIN/ROLLBACK；不调用 handler/模型/写管理器；无审计写入 |
| F1-T02 | APPLIED 全类型 | CREATE_NODE/REVISE_NODE/CREATE_RELATION 原子审批后：分类 `COMMITTED`、`STATE_CHANGED`、字段/终态事件/实体链接一致、`coverage=FULL`；不自动写任何行 |
| F1-T03 | REJECTED | 原子拒绝后：`REJECTED_VERIFIED`、`NOT_APPLICABLE`、无实体关联；有实体关联则 `PROPOSAL_STATE_INCONSISTENT` + manual_review |
| F1-T04 | APPLY_FAILED 记录 | 主事务故障回滚且失败事件成功写入：PENDING + `APPLY_FAILED_NO_CHANGE`、`failure_audit` 事件存在；之后同 key 重试成功时允许历史失败事件，最终仍可核验 APPLIED |
| F1-T05 | failure_audit=NOT_RECORDED | 主事务与失败审计均失败后，数据库只有 PENDING、无失败事件；Recovery 必须 `PENDING_UNVERIFIABLE_HISTORY` + `NO_PERSISTENT_ATTEMPT_MARKER` + `FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE`，不得声称干净/已回滚，不得编造事件 |
| F1-T06 | 新提议终态矛盾 | 伪造 APPLIED 但缺 PROPOSAL_APPLIED/实体链接错误、或 PENDING 却带终态事件 → `PROPOSAL_STATE_INCONSISTENT`（CONTRADICTION，manual_review），零修改 |
| F1-T07 | legacy 不一致 | 旧 schema/旧数据：节点 `meta.proposal_id` 指向 PENDING proposal 且无 APPLIED 事件 → `LEGACY_INCONSISTENT`、`coverage=PARTIAL`、零修改、不自动补状态/删除节点 |
| F1-T08 | legacy 不可判定 | 旧 PENDING REVISE_NODE/CREATE_RELATION 或旧 APPLIED 缺 A2 元数据/持久关联 → `LEGACY_UNVERIFIABLE`、`coverage=UNVERIFIABLE/PARTIAL`、`legacy_limits` 含 `NO_PERSISTENT_PROPOSAL_LINK`/`SCHEMA_PRE_A2`、不得 CLEAN |
| F1-T09 | CONSUMED → STATE_CHANGED | E2 成功废弃节点后：确认 `COMMITTED`/`STATE_CHANGED`、事件/节点/修订/execution_id 绑定一致；`replay_assessment` 预期精确重试为 `REPLAYED` 但检查器未重放、未写库；不输出原始 nonce/args |
| F1-T10 | CONSUMED → NOOP 区分 | E2 已废弃节点 noop 后：`NOOP`/`NOOP` 语义与 `consumed_state_changed==0`、`consumed_noop==1` 分开；不得合并为 COMMITTED/SUCCESS；精确重试预期独立标记 |
| F1-T11 | 授权状态不一致 | 合成 CONSUMED 缺 execution_id/缺事件/事件错 tool/risk/scope/approved_by/executor/节点状态不一致/重复事件 → 全部 `AUTHORIZATION_STATE_MISMATCH` + manual_review，零修改、不重放 |
| F1-T12 | 孤立执行事件 | 合成带 execution_id 的 NODE_DEPRECATED/TOOL_EXECUTION_NOOP 但无 CONSUMED 授权行 → `ORPHAN_EXECUTION_EVIDENCE`，`AUTHORIZATION_STATE_MISMATCH`，零修改；无 execution_id 的旧 NODE_DEPRECATED 不误报为不一致而是 legacy limit |
| F1-T13 | ISSUED/EXPIRED/CANCELLED | 只读检查正确区分三种授权状态；注入 `now` 判定 EXPIRED 不改行；CANCELLED 字段核验；不消费/不撤销/不执行 |
| F1-T14 | schema/损坏容错 | v7/v8/缺 `tool_authorizations`、缺 A2 列、坏 payload JSON、坏 result_json 均输出 `legacy_limits`/UNVERIFIABLE 或 mismatch，不崩溃、不迁移；真实库只读兼容且 `sha256` 不变 |
| F1-T15 | scope/报告契约 | `scope=all` 列出未实现域限制；`session/task/preference` 显式 `UnsupportedRecoveryScopeError`；未知目标抛 not found；findings 稳定排序/稳定 finding_id；四类语义分开计数、无 `SUCCESS` 聚合、安全动作白名单无自动动作 |

## 8. 设计评审关注点

请评审以下取舍后再决定是否批准 F1 实现：

1. **A2 未引入 `PROPOSAL_APPLY_ATTEMPTED`**：F1 无法从数据库区分“从未尝试”和“失败审计未记录/提交前崩溃但无失败事件”，因此设计将其统一报告为 `PENDING_UNVERIFIABLE_HISTORY` + `NO_PERSISTENT_ATTEMPT_MARKER`，不假冒 `INTERRUPTED_NO_CHANGE`，也不新增 marker。
2. **`REPLAYED` 不落盘**：恢复报告只把精确重放作为 `expected_exact_retry_outcome` 预测，不把历史重放次数写入 summary；如评审希望持久化重放审计，需要另行设计（会涉及写入，不属于 F1）。
3. **旧记录边界**：旧 `REVISE_NODE`/`CREATE_RELATION` 无持久 `proposal_id` 关联，只能 `LEGACY_UNVERIFIABLE`；不迁移旧数据、不猜关联；旧 `NODE_DEPRECATED` 无 `execution_id` 只记 legacy limit。
4. **F1 `scope=all` 的阶段含义**：只表示当前已实现的 proposal/tool/knowledge 域，未实现 session/task/preference 由 `scope_limits` 明示；如要求 `all` 覆盖六域，需等会话/任务/偏好实现后再扩展，当前不会把未实现域报告为干净。
5. **实现授权**：本文件只完成设计；F1 代码、测试文件、schema 改动、真实库迁移均未获批准。
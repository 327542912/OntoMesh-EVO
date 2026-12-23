# M6-D3-F1：RecoveryInspector 第一阶段实现报告 v0.1

日期：2026-12-23  
状态：F1 实现完成，待用户评审；未批准 F2，未进入自动修复/自动重放/自动审批/工具执行。  
实现依据：`M6-D3-F1_RecoveryInspector设计_v0.2.md`（用户已评审通过并批准 F1 实现）。

## 1. 代码变更清单

| 文件 | 变更 | 说明 |
|---|---|---|
| `cognitive/recovery_inspector.py` | 新增（2188 行） | F1 只读 RecoveryInspector 实现：只读快照、领域检查、证据关联、`raw_evidence_refs`、报告契约与确定性 finding id |
| `tests/test_d3_f1_recovery_inspector.py` | 新增（887 行） | F1-T01–T15 共 15 项专项测试，覆盖 trace/状态不变、外部并发写、三种提议、失败审计、legacy、工具授权与执行关联、生命周期、schema 兼容、真实库只读回归、scope/契约/哨兵 |
| `README.md` | 追加版本条目 | 记录 F1 实现完成、测试结果与边界 |
| `OntoMesh-EVO_任务计划_v1.0.md` | 追加 v1.55 条目 | 同步 F1 实现阶段状态 |
| `M6-D3-F1_RecoveryInspector实现_v0.1.md` | 新增 | 本阶段报告 |

未修改：
- D3-A1/A2/E1/E2 已冻结业务实现（未改 `memory/repository.py`、`cognitive/structure_manager.py`、`cognitive/node_manager.py`、`cognitive/tool_authorization.py`、`cognitive/tool_execution.py` 等）；
- `memory/database.py` 的 schema（`SCHEMA_VERSION` 仍为 9，未新增表/列/触发器/索引）；
- A4 审计 DTO/查询契约；
- 真实研究库 `data/ontomesh_evo.db`（未迁移、未写入）。

新增文件摘要：
- `cognitive/recovery_inspector.py` SHA256：`3e4f1707da922759eb5c503710a40a2fb1e87afede877c29445cb57e437fbb3c`
- `tests/test_d3_f1_recovery_inspector.py` SHA256：`9e999558297a6c4e70d07d9f4853ff94ddd71da98281748f13d9d1e8a745768e`

## 2. 实现要点

### 2.1 只读边界与单快照

- `RecoveryInspector(db_or_path)` 永远内部创建 `Database(path, readonly=True)`，使用 `mode=ro` URI 连接，不接收写连接/管理器/handler。
- 每次 `inspect` 只使用一个只读连接：
  `PRAGMA data_version` → `BEGIN` → `PRAGMA user_version` / `sqlite_master` / `PRAGMA table_info` / 表 SELECT → `ROLLBACK` → `PRAGMA data_version`。
- 不调用 `init_schema()`、`write_unit()`、DDL/DML、临时表、`COMMIT`，不写检查审计事件，不调用模型、工具 handler、授权消费/签发/撤销接口或审批 API。
- `snapshot_digest` 是同一只读事务内业务行的规范 JSON SHA-256；文件/WAL 哈希和 `data_version` 仅写入 `source_observation` 作为诊断，不充当快照证明。
- 外部并发写在 `source_observation` 标记为 `concurrent_write_observed=true`、`hash_change_attribution="EXTERNAL_OR_CONCURRENT_WRITE"`，并记录 `CONCURRENT_WRITE_OBSERVED` limitation，不归因为检查器污染。

### 2.2 状态分类、覆盖与报告

- `RecoveryReport` 字段固定：`report_version="1"`、`generated_at`、`scope`、`read_only=true`、`database_schema_version`、`status`、`coverage`、`findings`、`summary`、`limitations`、`recommended_action`、`source_observation`、`snapshot_digest`。
- `status` 优先级：存在 `CONTRADICTION` → `ISSUES_FOUND`；否则 coverage `UNVERIFIABLE` → `UNVERIFIABLE`；coverage `PARTIAL` → `PARTIAL`；否则 `CLEAN_VERIFIED`。
- 覆盖合并取最弱；`scope="all"` 仅为 F1 已实现 proposal/tool/knowledge 域，并显式列出 session/task/preference 的 `DOMAIN_NOT_IMPLEMENTED` limitation。
- 所有 finding 与顶层 `recommended_action` 都固定 `automatic=false`、`executed_by_inspector=false`；仅提供人工提示（`NONE` / `MANUAL_REVIEW` / `INSPECT_DOMAIN_STATE` / `RETRY_NEW_ATTEMPT`）。
- `finding_id` 为确定性 `rfi_<12hex>`；不含生成时间，同快照同参数报告可重复。
- nonce 只以 `authorization_ref="authref:<sha256前12>"` 出现；当 scope 使用 nonce 时，报告 scope 也替换为 `tool:authref:...`。原始 nonce、args、draft、reason、args_hash 不回显。
- `raw_evidence_refs` 保存原始表名、rowid/主键、字段名、字段值 SHA-256 与 parse_error 等定位信息，不保存原始 payload 文本。

### 2.3 领域关联规则

- **提议域**：区分 `COMMITTED`（`STATE_CHANGED`）、`REJECTED_VERIFIED`、`APPLY_FAILED_NO_CHANGE`、`PENDING_UNVERIFIABLE_HISTORY`、`LEGACY_UNVERIFIABLE`、`LEGACY_INCONSISTENT`、`PROPOSAL_STATE_INCONSISTENT`。
  - APPLIED 严格核对：行裁决元数据、`result_json`、唯一 `PROPOSAL_APPLIED` 事件、无 `PROPOSAL_REJECTED`、无晚于终态的失败事件；CREATE_NODE 核对节点 `meta.proposal_id`，REVISE_NODE 核对唯一匹配版本/actor/reason/snapshot 的 REVISE 修订，CREATE_RELATION 核对 relation_id/source/target/type。
  - REJECTED 核对唯一 `PROPOSAL_REJECTED`、`entity_effect="NONE"` 且无实体 `meta.proposal_id` 指向。
  - APPLY_FAILED 三级：`RECORDED_COMPLETE`（完整失败事件）→ `APPLY_FAILED_NO_CHANGE` INFO + 人工 `RETRY_NEW_ATTEMPT`；`NOT_RECORDED_UNOBSERVABLE`（只有 PENDING）→ `PENDING_UNVERIFIABLE_HISTORY` UNVERIFIABLE + `NO_PERSISTENT_ATTEMPT_MARKER`/`FAILURE_AUDIT_NOT_RECORDED_UNOBSERVABLE`，不补事件、不称已回滚；`UNRELIABLE_OR_ABSENT`（异常/残留/不匹配失败事件）→ `PROPOSAL_STATE_INCONSISTENT` CONTRADICTION。
  - 旧 schema/无 A2 元数据/旧路径记为 legacy：可关联实体仍为 `LEGACY_UNVERIFIABLE`（不判 COMMITTED）；实体 meta 指向 PENDING 且无 APPLIED 终态事件为 `LEGACY_INCONSISTENT`。
- **工具域**：ISSUED 按 `now` 区分 `AUTHORIZATION_ISSUED`/`AUTHORIZATION_EXPIRED`；CANCELLED 核对取消字段；CONSUMED 必须唯一匹配持久执行事件，且 execution_id、tool、risk、side_effect_scope、approved_by、executor/actor、node 目标、domain_result、节点状态/版本、修订边界全部一致：
  - `NODE_DEPRECATED` → `COMMITTED` / `STATE_CHANGED`；
  - `TOOL_EXECUTION_NOOP` → `NOOP` / `NOOP`（绝不与 STATE_CHANGED 合并）；
  - 缺失/错配/重复/孤立/缺 execution_id 的 NOOP 证据 → `AUTHORIZATION_STATE_MISMATCH`（CONTRADICTION，需人工调查，禁止自动重放）；
  - 已核验 CONSUMED 在 `replay_assessment` 返回 `inspector_replayed=false`、`expected_exact_retry_outcome="REPLAYED"`、`requires_original_binding=true`、`replay_blocked=false`；mismatch 时 `replay_blocked=true`；
  - 旧 `NODE_DEPRECATED` 无 `execution_id` 只记 `LEGACY_EVENT_NO_EXECUTION_LINK` limitation，不冒充 mismatch/成功。
- **知识域与 schema 兼容**：坏 event payload/meta/result_json 解析失败不崩溃，记录 `CORRUPT_*` limitation 与不可验证/矛盾 finding；缺 `tool_authorizations` 表返回 `TABLE_MISSING_PRE_E1` + coverage UNVERIFIABLE，不建表不迁移；pre-A2 schema 返回 `SCHEMA_PRE_A2` + legacy 规则；真实 v7 库不会 CLEAN。
- **SUMMARY**：不含 `success` 字段；分别统计 `pending_unverifiable_history`、`apply_failed_recorded`、`consumed_state_changed`、`consumed_noop`、`consumed_mismatch`、`orphan_execution_evidence`、`replay_ready_consumed`、`legacy_tool_events_unlinked` 等；`REPLAYED` 仅作为持久 CONSUMED 凭证的预期重放评估，不伪称历史重放次数。

## 3. F1-T01–T15 测试结果

命令：`cd /home/user/Doubao/chats/33564837938779394/ontomesh_evo && python -m pytest tests/test_d3_f1_recovery_inspector.py -v`

结果：**15 passed in 1.63s**。

| 测试 | 覆盖重点 | 结果 |
|---|---|---|
| F1-T01 | 只读 SQL trace（无写语句）、连接 readonly、检查前后业务行/文件哈希不变；WAL 外部并发写归因而不误判检查器污染 | PASSED |
| F1-T02 | APPLIED 三类型（CREATE_NODE/REVISE_NODE/CREATE_RELATION）严格证据核验；`raw_evidence_refs` 行/rowid/字段 SHA-256 可定位 | PASSED |
| F1-T03 | REJECTED 核验、无实体副作用、无 secret reason 泄露 | PASSED |
| F1-T04 | 有记录 `APPLY_FAILED` → `APPLY_FAILED_NO_CHANGE`；同 key 重试成功后保留历史失败事件不矛盾 | PASSED |
| F1-T05 | `failure_audit=NOT_RECORDED` 只有 PENDING → `PENDING_UNVERIFIABLE_HISTORY`，不补事件、不称 CLEAN/已回滚 | PASSED |
| F1-T06 | 新记录终态残留、损坏/不匹配失败事件 → `PROPOSAL_STATE_INCONSISTENT`/`UNRELIABLE_OR_ABSENT`，不判成功 | PASSED |
| F1-T07 | legacy node meta 指向 PENDING 无 APPLIED → `LEGACY_INCONSISTENT` CONTRADICTION | PASSED |
| F1-T08 | legacy APPLIED/REJECTED 无 A2 元数据/事件 → `LEGACY_UNVERIFIABLE`，不降级 CLEAN | PASSED |
| F1-T09 | CONSUMED→STATE_CHANGED 严格关联、重放评估、不泄露 nonce/args/reason/args_hash、检查前后快照不变 | PASSED |
| F1-T10 | NOOP 与 STATE_CHANGED 分开统计、NOOP 保留 TOOL_EXECUTION_NOOP 执行证据 | PASSED |
| F1-T11 | 缺领域证据、错配、重复 execution 事件、缺 execution_id 的 NOOP → mismatch，不判成功、replay_blocked=true | PASSED |
| F1-T12 | 孤立 execution 证据 → mismatch；旧无 execution_id 事件只记 legacy limitation | PASSED |
| F1-T13 | ISSUED/EXPIRED/CANCELLED 生命周期只读，字段完整，不消费不撤销 | PASSED |
| F1-T14 | v7/v8 旧 schema、缺 tool 表、坏 JSON 容错不迁移不建表；真实研究库只读回归 | PASSED |
| F1-T15 | scope 边界/未实现域限制、报告契约与 finding 字段、确定性、人工建议分离、禁止调用写/执行/审批哨兵 | PASSED |

## 4. 全量回归结果

命令：`cd /home/user/Doubao/chats/33564837938779394/ontomesh_evo && python -m pytest -q`

结果：**406 passed in 82.55s (0:01:22)**。  
其中包含 F1-T01–T15 及此前 D3-A1/A2/E1/E2 与既有测试；无失败、无跳过新增回归。

## 5. 真实研究库只读核验

核验对象：`/home/user/Doubao/chats/33564837938779394/ontomesh_evo/data/ontomesh_evo.db`  
只使用 `sha256sum`、SQLite URI `file:...?mode=ro` 查询及 `RecoveryInspector` 独立 `mode=ro` 连接；未执行 `init_schema()`、迁移或任何写入。

| 项目 | 实测结果 |
|---|---|
| 检查前 SHA256 | `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad` |
| 检查后 SHA256 | `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（未变） |
| `PRAGMA user_version` | `7`（未迁移） |
| 表行数（只读查询） | `knowledge_events=84`、`knowledge_proposals=0`、`knowledge_nodes=42` |
| `tool_authorizations` | 表不存在（E1 前 schema） |
| RecoveryInspector 报告 | `status=UNVERIFIABLE`、`coverage=UNVERIFIABLE`、`findings=0`、`recommended_action.action=NONE` |
| 报告 limitations | `DOMAIN_NOT_IMPLEMENTED`、`SCHEMA_PRE_A2`、`TABLE_MISSING_PRE_E1`、`VOLATILE_TOOL_AUDIT_UNAVAILABLE` |
| source_observation | `concurrent_write_observed=false`、`hash_change_attribution=NO_CHANGE`、前后 SHA256 相同 |

结论：真实研究库未被迁移、建表或写入，检查器没有把缺少 A2/E1 元数据的真实库降级为 CLEAN。

## 6. 边界与未授权事项

- 本轮只交付 F1 第一阶段只读 RecoveryInspector 实现；**未进入 F2**，未实现自动修复、自动重放、自动审批、自动执行、会话/个人任务/偏好域。
- 未新增 schema，未修改 A4 审计契约，未修改已冻结 D3 第一批业务代码。
- 未更新真实研究库；真实库保持 v7 与 SHA256 `e4a1759b...b2bad`。
- 等待用户评审 F1 实现与报告；评审通过前不视为已冻结，也不继续未授权阶段。
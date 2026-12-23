# M6-D3-F2：RecoveryInspector 第二阶段实现报告 v0.1

日期：2026-12-23  
状态：F2 实现完成，待用户最终验收；D3 第二批/第三批及其他扩展仍未授权。  
实现依据：`M6-D3-F2_RecoveryInspector第二阶段设计_v0.2.md`（用户已评审通过并批准 F2 实现）。

## 1. 代码变更清单

| 文件 | 变更 | 说明 |
|---|---|---|
| `cognitive/recovery_workflow.py` | 新增（1333 行） | F2 实现：不可变报告信封与规范哈希、可比较差异、跨域可证明键关联、观察时间线、追加式人工核对记录、append-only 制品存储、人工处置边界 |
| `tests/test_d3_f2_recovery_workflow.py` | 新增（836 行） | F2-T01–T15 共 15 个专项测试，另加 1 个制品存储故障测试，共 16 项 |
| `README.md` | 追加条目 | 记录 F2 实现完成、测试结果与边界 |
| `OntoMesh-EVO_任务计划_v1.0.md` | 追加 v1.58 条目 | 同步 F2 实现阶段状态 |
| `M6-D3-F2_RecoveryInspector第二阶段实现_v0.1.md` | 新增 | 本阶段报告 |

未修改：
- F1 已冻结的 `cognitive/recovery_inspector.py` 与 `tests/test_d3_f1_recovery_inspector.py`（前后 SHA256 不变）；
- D3-A1/A2/E1/E2 已冻结业务实现；
- `memory/database.py` 的 schema（`SCHEMA_VERSION` 仍为 9，未新增 F2 表/列/触发器/索引）；
- A4 审计 DTO/查询契约；
- 真实研究库 `data/ontomesh_evo.db`（未迁移、未写入、未新增 F2 表）。

新增文件摘要：
- `cognitive/recovery_workflow.py` SHA256：`56d99919e3ab523f1805d2de57a5a1c5e65c87143fdabf23025d40e2d2f8f7c3`
- `tests/test_d3_f2_recovery_workflow.py` SHA256：`b863476ac879f872cbd203183c4278535f39c82ac75eb320e23b330a31b0bf67`

## 2. 实现要点

### 2.1 报告不可变身份与规范哈希

- 新增 `RecoveryReportEnvelope` 与 `build_report`、`verify_report`。
- 报告固定字段：`contract_version`、`report_version`、`report_id`、`created_at`、`inspector_version`、`schema_version`、`database_fingerprint`、`scope`、`status`、`coverage`、`findings`、`summary`、`limitations`、`recommended_action`、`source_observation`、`snapshot_digest`、`implemented_domains`、`read_only`，以及信封字段 `report_hash`。
- 规范 JSON 规则：
  - UTF-8 编码，`ensure_ascii=False`，中文不转义；
  - 递归 `sort_keys=True`，固定分隔符 `(",", ":")`，无多余空白；
  - 空值显式保留为 JSON `null`，不省略字段；
  - 拒绝 `NaN`/`Infinity` 与非 JSON 类型；
  - 报告 `created_at` 使用带时区时间并规范化为 UTC ISO-8601；
  - `report_id` 与 `report_hash` 不进入规范负载；`report_hash="sha256:<64hex>"` 仅对规范负载计算，`report_id="rpt_<hash前24hex>"`。
- `RecoveryReportEnvelope` 内部只保存规范 JSON 与身份字段；`to_dict()`、`findings`、`summary` 等访问均返回拷贝，不能原地修改。
- `verify_report` / `from_dict` 校验字段集合、规范可复现性、完整哈希和派生 ID；篡改状态、ID、哈希或缺少必填 null 字段均抛 `ReportIntegrityError`。
- 相同快照、scope、显式 `now`、版本产生确定性相同报告；字段输入顺序、等价 UTC 时间表示不影响哈希；逻辑升级通过新的 `inspector_version`/`contract_version` 等生成新报告，不原地修改旧报告。
- `InMemoryRecoveryArtifactStore.append_report` 对同 ID 同内容幂等返回已存在报告；同 ID 不同内容走 `ReportIdConflict` 冲突保护，不覆盖。

### 2.2 COMPARABLE / INCOMPARABLE 与观察差异

- 新增 `compare_reports` 与不可变 `ComparableReportDiff`。
- 完整性校验失败，或 `contract_version`、`report_version`、`inspector_version`、`schema_version`、`scope`、实现域声明不一致时返回 `INCOMPARABLE`。
- `INCOMPARABLE` 时只返回原因、双报告身份与指纹是否变化等元信息；`status_change`、`coverage_change` 为 `null`，`finding_changes`、`limitation_changes` 为空，`summary_deltas` 为 `null`，不输出未经比较支持的业务状态/实体差异。
- `COMPARABLE` 时使用中性观察词：`STATUS_CHANGED`/`STATUS_UNCHANGED`、`COVERAGE_CHANGED`/`COVERAGE_UNCHANGED`、`APPEARED`/`DISAPPEARED`/`CHANGED`/`UNCHANGED`、`ADDED`/`REMOVED`/`UNCHANGED`；不把观察差异解释成非法操作、数据损坏或业务回滚。

### 2.3 跨域可证明键关联

- 新增 `RecoveryCase`、`build_recovery_case`、`RecoveryCaseBuilder`。
- 只从 F1 finding 的显式持久键构造关联：
  - proposal 域：`proposal_id` + `node_id`/`revision_id`/`relation_id`；
  - tool 域：`execution_id` + `node_id` + `authorization_ref`；
  - 不使用时间、文本、标题或模糊匹配。
- 只有键齐全且 F1 已核验的 `COMMITTED`/`NOOP` finding 进入 `VERIFIED_LINK`；缺少任一必要键降为 `MISSING_LINK`，且 `correlation_key` 为 `null`，用 `missing_keys` 明确缺失项，不伪造关联。
- 重复执行证据（`DUPLICATE_EXECUTION_EVIDENCE` 等）保持独立 `AMBIGUOUS_LINK`，保留全部重复 `event_ids`，不合并成已验证成功。
- 孤立执行证据保持独立 `ORPHAN_EVIDENCE` finding/link，不与正常执行链接合并。
- 历史矛盾/不一致保持 `AMBIGUOUS_LINK`；每个 link 保留 `finding_id`、`link_id`、`correlation_key`、`missing_keys`、`evidence_refs`、`raw_evidence_refs`，便于人工核对。

### 2.4 多次检查时间线与观察语义

- 新增 `RecoveryTimeline`：按追加顺序保存报告引用与事件。
- 事件观察类型：`FIRST_OBSERVED`、`NO_CHANGE`、`OBSERVED_STATUS_CHANGE`、`OBSERVED_COVERAGE_CHANGE`、`OBSERVED_FINDING_CHANGE`、`OBSERVED_LIMITATION_CHANGE`、`OBSERVED_TEMPORAL_LIFECYCLE_CHANGE`、`INCOMPARABLE`。
- `observed_delta` 仅携带中性差异字段；不包含人工核对记录，不输出业务结论字段。
- 例如 `CONSUMED → AUTHORIZATION_STATE_MISMATCH` 只记录观察到的状态/证据差异，不推断非法操作、数据损坏或业务回滚；时间线事件可重复追加，不修改原报告。

### 2.5 追加式人工核对记录与 `supersedes_review_id`

- 新增不可变 `ManualReviewRecord`、`build_manual_review`、`verify_review`、`record_manual_review`。
- 记录字段：`contract_version`、`report_id`、`finding_id`（可为明确 `null`）、`reviewer`、`reviewed_at`、`review_status`、`reason`、`evidence_refs`、`supersedes_review_id`（明确 `null`）、固定隔离标志 `advisory_only=true`、`automatic=false`、`executed_by_inspector=false`，以及 `review_id`、`review_hash`。
- 枚举约束：`CONFIRMED_FINDING`、`FALSE_POSITIVE_REPORTED`、`NEEDS_MORE_EVIDENCE`、`NO_ACTION`、`MANUAL_ACTION_RECOMMENDED`、`UNRECOVERABLE`、`INSUFFICIENT_EVIDENCE`。
- `review_id="rev_<规范哈希前24hex>"`，`review_hash` 只覆盖规范内容、排除自身与 ID；记录字段校验含报告存在性、finding 归属、时间 UTC 规范化、证据 JSON 安全化。
- 只追加、不提供修改/删除接口；重复 `review_id` 拒绝；`supersedes_review_id` 必须指向已存在且同一 report/finding 的记录；被替代记录已有替代者时拒绝，形成线性更正链。
- 并发防分叉：存储锁内完成“重复检查 + 被替代者唯一后继检查 + 追加”，两个并发请求替代同一记录时仅一个成功，另一个返回 `REVIEW_SUPERSEDES_CONFLICT`。
- 人工核对不覆盖原报告/finding，不写领域表，不调用审批、授权消费、执行或迁移入口；`case_view` 将 `observed` 与 `manual_reviews` 分离呈现，并带 `observation_only=true`、`business_state_modified=false`。

### 2.6 Append-only 制品存储与持久化失败语义

- 定义 `RecoveryArtifactStore` 协议与 `InMemoryRecoveryArtifactStore` 参考实现：`append_report`、`get_report`、`list_reports`、`append_review`、`get_review`、`list_reviews`；不触碰领域数据库。
- 新增 `publish_report` 与 `ReportPublicationResult`：
  - 生成成功：`generation_status="GENERATED"`；
  - 持久化成功：`persistence_status="PERSISTED"`、`persisted=true`；
  - 存储异常（`ArtifactStoreError` 或底层异常）：`persistence_status="PERSIST_FAILED"`、`persisted=false`，保留已生成报告但明确未持久化，绝不返回“已保存”假象；
  - 未提供存储：`persistence_status="NOT_REQUESTED"`、`persisted=false`。
- 明确保留信任边界：`report_hash`/`review_hash` 只检测内容完整性，不证明来源真实性、reviewer 身份认证、可信时间戳或数据库历史未篡改；append-only 是逻辑存储约束，不等于物理介质绝对不可篡改。

### 2.7 人工处置边界与只读边界

- 新增 `disposition_for_finding`、`disposition_for_report`：
  - `APPLY_FAILED_NO_CHANGE` → `MANUAL_RETRY_NEW_ATTEMPT`（只允许人类经受控入口新建 attempt/授权，检查器不重试）；
  - `PENDING_UNVERIFIABLE_HISTORY` / `LEGACY_UNVERIFIABLE` → `INSUFFICIENT_EVIDENCE` + `MANUAL_DOMAIN_CHECK`；
  - `AUTHORIZATION_STATE_MISMATCH` / `PROPOSAL_STATE_INCONSISTENT` / `LEGACY_INCONSISTENT` → `MANUAL_DOMAIN_CHECK` / `HUMAN_INVESTIGATION`；
  - 环境/证据不完整 → `BLOCKED_BY_MISSING_EVIDENCE`；
  - 未知/无法建立唯一恢复路径 → `UNRECOVERABLE_OR_MANUAL_ESCALATION`；
  - 所有处置固定 `automatic=false`、`executed_by_inspector=false`。
- `RecoveryWorkflow` 只通过 F1 `RecoveryInspector` 读取数据库；不调用 `Database.write_unit`、`init_schema`、`reset`、工具执行/签发/取消/消费、提议审批/执行或节点写入接口。

## 3. F2 专项测试结果

命令：`cd /home/user/Doubao/chats/33564837938779394/ontomesh_evo && python -m pytest tests/test_d3_f2_recovery_workflow.py -v`

结果：**16 passed in 1.32s**（F2-T01–T15 共 15 项 + 1 项制品存储故障测试）。

| 测试 | 覆盖重点 | 结果 |
|---|---|---|
| F2-T01 | 不可变报告身份/字段、规范 JSON 排序/UTF-8/null 保留/哈希字段排除、篡改与 ID 篡改拒绝、追加同 ID 幂等 | PASSED |
| F2-T02 | 相同快照/scope/now/版本确定性；等价 UTC 表示与字段输入顺序不影响哈希；不同 now 仅产生新身份不改变快照分类 | PASSED |
| F2-T03 | contract/report/inspector/schema/scope 不同判 `INCOMPARABLE`；不可比时业务差异字段全部抑制；相同报告中性 `UNCHANGED` | PASSED |
| F2-T04 | 提议与工具跨域 `VERIFIED_LINK` 仅使用显式 `proposal_id`/`node_id`/`execution_id`/`authorization_ref` 键，不猜测额外关联 | PASSED |
| F2-T05 | 重复 `execution_id` 证据保持 `AMBIGUOUS_LINK`，保留两份事件证据，不合并成 `VERIFIED_LINK` | PASSED |
| F2-T06 | 孤立执行证据保持独立 `ORPHAN_EVIDENCE` finding/link，不与正常已执行链接合并 | PASSED |
| F2-T07 | 缺关联键的 NOOP 降为 `MISSING_LINK`，`correlation_key=null` 且 `missing_keys` 明确；legacy 矛盾保持 `AMBIGUOUS_LINK`，不伪造 VERIFIED | PASSED |
| F2-T08 | 两次检查时间线记录中性观察差异；`CONSUMED → AUTHORIZATION_STATE_MISMATCH` 不出现非法/损坏/回滚等因果结论词；重复追加 `NO_CHANGE` | PASSED |
| F2-T09 | 人工核对记录追加后原报告/finding 不变；`case_view` 中 observed 与 manual_reviews 分离，隔离标志正确 | PASSED |
| F2-T10 | 人工记录追加、更正链 `supersedes_review_id`、重复/缺目标/重复替代拒绝；并发替代同一记录仅一个成功、另一返回冲突 | PASSED |
| F2-T11 | 篡改报告/人工记录字典（含缺少必填 null）校验失败；人工核对不覆盖原报告，归属错误 finding 拒绝 | PASSED |
| F2-T12 | SQL trace 只读；报告生成/发布/人工记录/案件视图/处置映射前后领域表快照与文件哈希不变，无 F2 表 | PASSED |
| F2-T13 | 不可恢复/证据不足/历史矛盾/未知情况给出明确人工处置边界，全部 `automatic=false`、`executed_by_inspector=false` | PASSED |
| F2-T14 | 禁止 Database 写入口/工具执行/授权/审批/节点写入哨兵下完成全部 F2 流程；无自动恢复执行 | PASSED |
| F2-T15 | 真实研究库只读核验：schema v7、SHA256 不变、未迁移、无 `tool_authorizations`/F2 表；报告保持 `UNVERIFIABLE` 不降级 CLEAN | PASSED |
| 制品存储故障（附加） | `ArtifactStoreError`/底层异常时区分为 `GENERATED` + `PERSIST_FAILED`、`persisted=false`，存储中无假报告；无存储时为 `NOT_REQUESTED` | PASSED |

## 4. 全量回归结果

命令：`cd /home/user/Doubao/chats/33564837938779394/ontomesh_evo && python -m pytest -q`

结果：**422 passed in 80.95s (0:01:20)**。  
包含 F2 新增 16 项、F1-T01–T15 及此前 D3-A1/A2/E1/E2 与既有测试；无失败、无跳过。

## 5. 真实研究库只读核验

对象：`/home/user/Doubao/chats/33564837938779394/ontomesh_evo/data/ontomesh_evo.db`  
仅使用 `sha256sum`、SQLite URI `file:...?mode=ro` 查询及 F1/F2 只读检查；未执行 `init_schema()`、迁移或任何写入。

| 项目 | 实测结果 |
|---|---|
| 检查前 SHA256 | `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad` |
| 检查后 SHA256 | `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`（未变） |
| `PRAGMA user_version` | `7`（未迁移） |
| 行数（只读查询） | `knowledge_events=84`、`knowledge_proposals=0`、`knowledge_nodes=42` |
| `tool_authorizations` | 表不存在 |
| F2 报告结果 | `schema_version=7`、`status=UNVERIFIABLE`、`coverage=UNVERIFIABLE`；含 `SCHEMA_PRE_A2`、`TABLE_MISSING_PRE_E1` limitations；未降级 CLEAN |
| 表集合 | 与检查前完全一致，无 `recovery_*`/`f2_*` 或其他新增 F2 表 |

结论：真实研究库未被迁移、建表或写入；真实库只读基线不变。

## 6. 边界与未授权事项

- 本轮只交付 F2 实现；**未批准/未实现 D3 第二批、第三批及其他扩展**。
- 未实现自动修复、自动重放、自动审批、自动消费授权、工具执行或自动改变业务状态；人工核对只追加为独立制品。
- 未新增 F2 数据库表，未修改 A4 契约，未修改 F1/第一批冻结代码，未迁移真实研究库。
- 哈希仅证明内容完整性，不证明来源真实性或 reviewer 身份认证；append-only 仅为逻辑追加约束，不等于物理不可篡改。
- 等待用户最终验收 F2；验收前不视为已冻结，不继续未授权阶段。
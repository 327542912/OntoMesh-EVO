# M6-D3-F2：RecoveryInspector 第二阶段设计 v0.2

日期：2026-12-23  
状态：**设计定稿稿（按用户评审补齐六项约束与 F2-T01–T15 可测试契约；尚未批准 F2 代码实现）**。  
范围：在 F1 已冻结只读 `RecoveryInspector` 之上，设计不可变报告、报告比较、观察语义、追加式人工核对记录与人工恢复边界。  
本轮约束：**仅设计；不写业务代码/测试，不改 schema，不新增持久化表，不迁移或写入真实研究库**。

> 历史版本：`M6-D3-F2_RecoveryInspector第二阶段设计_v0.1.md` 保留。本 v0.2 接受其方向，并落实评审提出的六项约束与 15 项测试契约。

## 1. 目标与既有冻结基线

F1 已冻结并继续作为唯一原始检查来源：`RecoveryInspector` 以独立 `Database(readonly=True)` 的 `mode=ro` 连接，在单次 `BEGIN → SELECT/只读 PRAGMA → ROLLBACK` 快照内检查 proposal/tool/knowledge 三域；证据不足保持 `UNVERIFIABLE`/`PARTIAL`，不降级 `CLEAN_VERIFIED`；不自动修复、重放、审批或执行。

F2 仅增加**人工恢复工作流的契约设计**：

1. 不可变报告身份与内容完整性；
2. 有明确可比性判定的报告差异；
3. 保留“观察语义”的多检查状态追踪；
4. 跨域关联只使用可证明键；
5. 追加式、可追溯的人工核对记录；
6. 人工核对与恢复执行彻底分离，以及明确的信任边界。

F2 不改变 F1 的原始检查结果，不把人工结论注入 F1 的 `classification`、`status`、`coverage` 或原始证据。

## 2. 不可变报告身份（评审约束①）

### 2.1 报告信封字段

F2 报告以 F1 只读报告为输入，产生不可变 `RecoveryReportEnvelope`（概念名，未来实现可冻结为具体类）。每份报告至少固定：

| 字段 | 定义 |
|---|---|
| `contract_version` | F2 报告契约版本，固定字符串；契约变更产生新版本 |
| `report_version` | 底层 F1 报告版本（当前为 `"1"`），用于兼容性判定 |
| `report_id` | 由规范内容派生的内容寻址身份，唯一标识一份不可变报告 |
| `created_at` | 报告生成时间；由显式 `now` 决定并规范化 UTC ISO-8601；生成后不得改动 |
| `inspector_version` | 产生该报告所使用的检查器实现版本，例如 `"m6-d3-f1/1"`；F1 检查逻辑升级必须改变此版本并产生新报告 |
| `schema_version` | 检查时数据库 `PRAGMA user_version`，对应 F1 `database_schema_version` |
| `database_fingerprint` | 同一次 F1 只读快照的规范化内容指纹，定义为 `dbf:sha256:<F1 snapshot_digest>`；仅代表观测到的业务行内容，不宣称数据库全部历史已证明 |
| `scope` | 规范化检查范围；tool scope 使用 nonce 时仅保留 `authref:` 脱敏形式 |
| `status` / `coverage` | 直接取自 F1 报告，不在 F2 重写或重新解释 |
| `findings` / `summary` / `limitations` / `recommended_action` | F1 原始输出的不可变副本/引用，保持 F1 语义与 `automatic=false`、`executed_by_inspector=false` |
| `source_observation` | F1 快照诊断信息的不可变副本；不作为报告来源真实性的证明 |
| `report_hash` | 对规范报告内容计算的 SHA-256 完整性哈希，格式 `sha256:<hex>` |

### 2.2 规范哈希与身份派生

报告生成时按确定性规范 JSON（UTF-8、键排序、无多余空白、明确字段顺序/集合）计算：

1. **canonical report payload** 包含除 `report_id`、`report_hash` 之外的所有固定字段，包括 `contract_version`、`report_version`、`created_at`、`inspector_version`、`schema_version`、`database_fingerprint`、`scope`、`status`、`coverage`、`findings`、`summary`、`limitations`、`recommended_action`、`source_observation`、`snapshot_digest` 等；
2. `report_hash = "sha256:" + sha256(canonical_json(payload)).hexdigest()`；
3. `report_id = "rpt_" + report_hash_hex[:24]`；
4. `verify_report(report)` 重新计算 canonical payload 与 hash，必须同时匹配 `report_hash` 与由 hash 派生的 `report_id`；任何不匹配报 `REPORT_INTEGRITY_ERROR`（具体错误码可在实现阶段冻结），不得将损坏报告用于差异或人工记录引用。

同一底层数据库快照、scope、显式 `now` 与 `inspector_version` 下，报告内容、`database_fingerprint`、`report_hash`、`report_id` 必须完全一致；同一 `report_id` 不得对应不同内容（若发生截断碰撞，必须比较完整 `report_hash` 并拒绝注册）。

### 2.3 不可变性与升级规则

- 报告生成后禁止原地修改 `status`、`coverage`、`findings`、`limitations`、`summary`、`recommended_action`、任何证据引用或时间字段；
- 追加同一 `report_id` 必须幂等返回已存在报告，不得覆盖；不同内容产生新 `report_id`/`report_hash`；
- 检查逻辑、F1 规则、报告契约或比较规则升级时：**产生新 `inspector_version` / `contract_version` 的新报告**，旧报告保持原样；
- 人工核对记录、后续检查结果、人工处置决定都不得回写或改写旧报告；报告历史存储只能追加和按 `report_id` 读取。

## 3. 报告比较与可比性判定（评审约束②）

### 3.1 `ComparableReportDiff` 的外壳

`compare_reports(previous, current)` 必须首先执行完整性验证与可比性判定，再决定是否输出差异：

- `comparability`：`COMPARABLE` 或 `INCOMPARABLE`；
- `incomparable_reasons`：不满足条件时的稳定原因列表（为空表示可比）；
- `previous_report_id` / `current_report_id`；
- `snapshot_changed`：`previous.database_fingerprint != current.database_fingerprint`，这是事实观察，不等于业务状态变化；
- 仅当 `COMPARABLE` 时输出字段/发现/限制/摘要差异；`INCOMPARABLE` 时不得输出“改善/恶化/修复/损坏/回滚”类结论，只允许展示报告元数据与 `incomparable_reasons`。

### 3.2 `COMPARABLE` 的必要条件

必须同时满足：

1. 两份报告均通过 `verify_report`（哈希与报告身份完整）；
2. `contract_version` 相同；
3. `report_version` 相同；
4. `inspector_version` 相同；
5. `schema_version` 相同；
6. `scope` 规范化后完全相同（同目标的 `authref:` 与 `execution_id` 是否等价不在 F2 隐式猜测；无法确定时 INCOMPARABLE）；
7. `implemented_domains`/覆盖域声明兼容（例如均为 F1 的 proposal/tool/knowledge；不能把 `scope=all` 与只检查子集却使用相同覆盖声明的报告强行比较）；
8. 两份报告均包含比较所需的完整字段；缺失必要数据条件（例如缺少 findings/coverage/报告哈希）时 `INCOMPARABLE`，不得补齐猜测。

任一不满足即为 `INCOMPARABLE`。`database_fingerprint` 不同、`created_at` 不同、`status`/`coverage` 不同、finding 集合不同，**本身不导致 INCOMPARABLE**：它们正是可比报告之间要观察和比较的内容。

稳定原因建议：`REPORT_INTEGRITY_INVALID`、`CONTRACT_VERSION_MISMATCH`、`REPORT_VERSION_MISMATCH`、`INSPECTOR_VERSION_MISMATCH`、`SCHEMA_VERSION_MISMATCH`、`SCOPE_MISMATCH`、`COVERAGE_DOMAIN_MISMATCH`、`REQUIRED_FIELD_MISSING`。

### 3.3 可比报告的差异语义

可比时，差异只使用中性观察词：

- 状态/覆盖：`STATUS_CHANGED`、`COVERAGE_CHANGED`、`STATUS_UNCHANGED`、`COVERAGE_UNCHANGED`；
- finding：按稳定 `finding_id` 与 `(domain, target_type, target_id, classification, limit_reason)` 比较，输出 `APPEARED`、`DISAPPEARED`、`CHANGED`、`UNCHANGED`；`explanation` 文本变化不自动等同业务变化；
- limitation：`ADDED`/`REMOVED`/`UNCHANGED`；
- summary：逐字段数字差异，零值也保留中性说明；
- snapshot：`snapshot_changed=true/false`，`previous_database_fingerprint`/`current_database_fingerprint`；
- 不输出 `FIXED`、`BROKEN`、`ILLEGAL`、`ROLLED_BACK`、`SUCCESS` 等未经证明的业务结论。

字段差异不能被直接解释成业务状态改变；业务状态只能由 F1 的证据核验结论表达，F2 只描述两次观察的差异。

## 4. 多次检查的状态追踪与观察语义（评审约束③）

### 4.1 时间线事件

`RecoveryTimeline` 对同一逻辑案件/scope 追加不可变的观察记录，每个点引用一个 `report_id`：

- `FIRST_OBSERVED`；
- `NO_CHANGE`（观察字段与前一报告相同）；
- `OBSERVED_STATUS_CHANGE`、`OBSERVED_COVERAGE_CHANGE`、`OBSERVED_FINDING_CHANGE`、`OBSERVED_LIMITATION_CHANGE`；
- `OBSERVED_TEMPORAL_LIFECYCLE_CHANGE`（例如授权在检查基准时间下由 ISSUED 变 EXPIRED）；
- `TARGET_DISAPPEARED` / `INCOMPARABLE`（目标不再出现或不可比）。

每个事件保存：`report_id`、`report_hash`、`previous_report_id`、`observed_at`（引用报告 `created_at`）、摘要级变化；不保存或改写原始事件内容。

### 4.2 观察不等于因果结论

明确示例：若某 scope 的观察从 `CONSUMED` 相关 finding 变为 `AUTHORIZATION_STATE_MISMATCH`，时间线只能报告：

> 两次检查观察到的状态或证据关系不同：`CONSUMED` 观察 → `AUTHORIZATION_STATE_MISMATCH` 观察。

**不能自动推断**发生了非法操作、数据损坏、业务回滚、审批绕过或恢复成功。即使 F1 finding 的 `severity=CONTRADICTION`，F2 的叙述仍是“需要人工调查”的观察结果，而不是因果判决。

### 4.3 业务结论与观察分离

- 观察层字段：`observed_status`、`observed_coverage`、`observed_finding_classes`、`observed_delta`，只引用 F1 报告；
- 人工结论层字段：`manual_review`/`manual_disposition`，单独保存在追加式人工记录中；
- 两者在序列化结构、查询结果与展示中分离；人工处置不得覆盖 `observed_*`、F1 `classification`、`status`、`coverage`；
- 任何“已核对/误报/确认/建议重试”的文字都不能变成 F1 原始判定或领域状态变更。

## 5. 跨域关联契约（评审约束④的前置）

跨域关联只允许 F1 已证明的持久键，严禁按时间接近、标题/正文相似、文本或“最可能目标”推断：

- proposal → CREATE_NODE 实体：`knowledge_nodes.meta.proposal_id == proposal.id`（仅 CREATE_NODE 路径且有匹配结果时）；
- proposal → REVISE_NODE 证据：proposal id + 唯一匹配的节点/版本边界/`knowledge_node_revisions` 的 `REVISE` 修订（snapshot 版本、actor、reason 必须一致）；
- proposal → CREATE_RELATION：`result_json.relation_id` + 关系存在 + `source_id/target_id/relation_type` 一致；
- proposal ↔ 终态/失败事件：`target_type='proposal'`、`target_id=proposal.id`、唯一事件类型与 payload 绑定；
- tool authorization ↔ execution：`tool_authorizations.consumed_execution_id == event.payload.execution_id`（仅 CONSUMED 授权）；
- execution → 领域目标：`event.target_type='node'`、`event.target_id == payload.domain_result.node_id`、节点存在且状态/版本/修订匹配；
- 缺少键、重复键、孤立事件、多个候选、payload 损坏均输出独立 `AMBIGUOUS_LINK`/`MISSING_LINK`/`ORPHAN_EVIDENCE`/`UNVERIFIABLE` finding，不得合并到任一“主人”对象；重复执行证据不得合并为单次成功；
- 旧路径无 `execution_id` 的事件保留 `LEGACY_EVENT_NO_EXECUTION_LINK`；旧 proposal 无持久终态关联保留 `NO_PERSISTENT_PROPOSAL_LINK`/`LEGACY_UNVERIFIABLE`；不得猜测补全。

每个恢复案件展示 `primary_targets` 与 `related_evidence` 时，每个关联边必须带 `link_kind`（`VERIFIED_LINK`/`AMBIGUOUS_LINK`/`MISSING_LINK`/`ORPHAN_EVIDENCE`/`UNRELATED`）及原始 `raw_evidence_refs` 定位；无 `VERIFIED_LINK` 的边不得进入“已验证恢复链”。

## 6. 追加式人工核对记录（评审约束④、⑤）

### 6.1 记录字段（最低要求）

`ManualReviewRecord` 必须包含并持久化：

| 字段 | 约束 |
|---|---|
| `review_id` | 唯一、不可复用；追加式记录的稳定身份 |
| `report_id` | 指向被核对的那份不可变报告；不得指向不存在或哈希不匹配的报告 |
| `finding_id` | 针对某条 finding 时必填；报告级核对时显式为 `null` |
| `reviewer` | 人类身份标识（字符串，不自动认证真实性）；不得用模型/handler 代替 |
| `reviewed_at` | 带时区 UTC ISO-8601 时间 |
| `review_status` | 受控枚举：`CONFIRMED_FINDING` / `FALSE_POSITIVE_REPORTED` / `NEEDS_MORE_EVIDENCE` / `NO_ACTION` / `MANUAL_ACTION_RECOMMENDED` / `UNRECOVERABLE` / `INSUFFICIENT_EVIDENCE` |
| `reason` | 人工说明（非空文本） |
| `evidence_refs` | 只引用报告 `finding_id`/`raw_evidence_refs` 或明确数据库定位摘要；不复制/改写原始 payload，不泄露 nonce/args/draft/reason/args_hash |
| `supersedes_review_id` | 可选；仅表示与既有人工记录的新旧关系，不删除/覆盖旧记录 |
| `advisory_only` | 固定 `true`；人工结论是建议/核对记录，不替代 Inspector 判定 |
| `automatic` / `executed_by_inspector` | 固定 `false`；不触发审批、授权消费、重试或领域写入 |
| `review_hash` | 对规范记录内容计算 SHA-256，用于完整性检测；不宣称证明来源真实 |

### 6.2 追加、覆盖与追溯规则

- 人工记录只能追加；不提供 `update_review`/`delete_review`；重复 `review_id` 或覆盖同一记录必须拒绝（`REVIEW_ALREADY_EXISTS`/`REVIEW_STORE_APPEND_ONLY`）；
- 更正只能追加新记录并通过 `supersedes_review_id` 指向旧记录；旧记录、原报告、原 finding 全部保留；
- 即使人工核对结论是“误报/确认”，也只能形成新的人工记录；**不能修改原报告 finding 的 classification/severity/evidence_refs**，不能改 F1 report，也不能改变领域节点、修订、关系、提议、事件或授权凭证；
- 人工记录与恢复执行彻底分离：不提供也禁止从人工记录自动调用审批、授权消费、授权撤销、工具执行、领域写入、schema 迁移接口；若未来需要人工重新尝试，必须由人类通过既有受控入口创建**新的**尝试/授权并另行审计，不自动复用失败尝试或旧授权；
- 记录引用报告时必须校验报告完整性与存在性；引用失败（损坏/未知 `report_id` 或 `finding_id`）拒绝写入人工记录，不猜测对应关系；
- 人工记录自身不可变；完整性验证失败时拒绝用于后续展示/决策结论并标记 `REVIEW_INTEGRITY_ERROR`。

## 7. 人工处置边界与不可恢复事项

| 情况 | F2 处置边界 | 允许的人工动作 | 明确禁止 |
|---|---|---|---|
| F1 `CLEAN_VERIFIED` | `NO_ACTION`；可追加人工核对留档 | 留档、关闭案件 | 自动重放/重复消费/无故重试 |
| `APPLY_FAILED_NO_CHANGE`（完整失败事件） | `MANUAL_RETRY_NEW_ATTEMPT`（仅建议） | 人类通过受控入口发起新 attempt/新授权 | 检查器自动重试、复用旧 attempt 绕过审计 |
| `PENDING_UNVERIFIABLE_HISTORY` / `LEGACY_UNVERIFIABLE` | `INSUFFICIENT_EVIDENCE` + `MANUAL_DOMAIN_CHECK` | 人工核对实体/修订/历史；必要时走全新人工流程 | 补写失败事件、宣称已回滚、把不可验证降级 CLEAN |
| `AUTHORIZATION_STATE_MISMATCH` / `PROPOSAL_STATE_INCONSISTENT` / `LEGACY_INCONSISTENT` | `MANUAL_DOMAIN_CHECK`（优先人工调查） | 人工比对原始证据；记录核对与后续决策 | 自动重放、自动覆盖状态、自动重新审批 |
| 无法建立唯一关联 / 历史缺失 / 损坏 payload | `UNRECOVERABLE_OR_MANUAL_ESCALATION` 或 `INSUFFICIENT_EVIDENCE` | 明确记录不可恢复边界、保留原始证据引用 | 猜测性修复、静默忽略、伪造关联 |
| 缺 schema/表/坏 JSON/未实现域 | `BLOCKED_BY_MISSING_EVIDENCE`，F1 limitation 原样透传 | 人工确认环境/数据完整性；走独立授权流程 | 为 F2 自动迁移真实库、建表、把缺失当无异常 |

所有输出固定 `automatic=false`、`executed_by_inspector=false`；人工 `review_status` 不能回写为 F1 的 `status`/`classification`。

## 8. 报告哈希与人工记录的信任边界（评审约束⑥）

必须在设计、接口文档和输出中明确：

1. **报告哈希能检测什么**：若报告内容在生成后被改动（哪怕一个字段），重算的 `report_hash`/`report_id` 不再匹配，`verify_report` 应拒绝；它也能检测人工记录引用与报告内容不一致、存储层面意外截断/替换。
2. **报告哈希不能证明什么**：
   - 不能单独证明报告来源真实（任何人都可以重算一份自洽的规范 JSON 与 hash）；
   - 不能证明检查器运行时环境或代码未被篡改；
   - 不能证明底层数据库历史从未被篡改——`database_fingerprint` 只覆盖本次只读快照中观测到的业务行，不能恢复被删除/从未存在的历史证据；
   - 不能证明 `reviewer` 身份经过认证，也不能提供可信时间戳或不可否认性；
   - 若攻击者拥有报告/人工记录存储的写权限，可以同时改写内容并重算哈希；需要签名、外部锚定、独立审计存储或身份认证时必须另行设计/授权。
3. **人工记录的信任边界**：`review_hash` 同样只用于完整性检测，不是来源真实性证明；`evidence_refs` 是对报告/原始证据的引用，不是原始证据本身；人工结论 `advisory_only=true`，不能反过来作为恢复成功、失败或业务状态已改变的证据。
4. **快照/文件指纹边界**：F1 `source_observation` 的 DB/WAL 文件哈希和 `data_version` 仅用于诊断及外部并发写归因，不替代快照内容 digest，也不证明数据库历史真实完整。

## 9. 持久化边界（不迁移真实库、不新增 F2 表）

- F2 v0.2 设计**不批准**为报告历史、diff 或人工核对记录新增 SQLite 表、列、触发器或迁移真实研究库；
- 报告信封、diff、时间线和人工核对记录设计为不可变序列化制品（规范 JSON），由调用方提供的追加式 `RecoveryArtifactStore` 接口承载；接口最小能力为 `append_report`、`get_report`、`append_review`、`list_reviews`，必须是 append-only 且无领域表写入；若存储不可用或未授权，拒绝写入并报 `ARTIFACT_STORE_NOT_AUTHORIZED`，不得降级写入领域数据库；
- 未来实现可使用内存/临时目录/独立只读可审计制品存储做测试；任何持久化到研究库或新增 schema 的提议必须单独评审授权，不得作为 F2 实现默认前提；
- F2 的检查、比较、追踪与人工记录流程不得修改 `knowledge_*`、`tool_authorizations`、`evidence` 等业务表；真实研究库继续保持 schema_version=7 与现有内容，不因 F2 设计或实现前准备而改变。

## 10. F2-T01–T15 可测试契约（设计定稿）

以下 15 项为未来 F2 实现的验收最小集合；本轮仅定义契约，**未实现、未运行**，不冒充测试结果。未来实现阶段需在临时库/临时制品存储运行，并保留真实库只读核验。

| 测试 | 必须验证的性质 | 设计验收口径 |
|---|---|---|
| F2-T01 | 报告身份唯一、内容不可变 | 不同快照/scope/版本生成不同 `report_id` 与 `report_hash`；同一 `report_id` 不可对应不同内容；生成后原地修改任何字段被 `verify_report` 拒绝，旧报告/历史记录保持原样；追加同 id 幂等不覆盖 |
| F2-T02 | 相同检查条件产生确定性报告内容 | 同一只读快照、scope、显式 `now`、`inspector_version` 下重复生成得到相同 `report_id`/`report_hash`/findings/limitations/`database_fingerprint`；不依赖哈希随机化或集合迭代顺序；不同 `now` 仅改变 `created_at`/身份，不改变观察内容与 `database_fingerprint` |
| F2-T03 | 不同版本正确判定 INCOMPARABLE | 分别改变 `inspector_version`、`schema_version`、`scope`、`contract_version`、report_version 或制造无效报告哈希；`compare_reports` 均返回 `INCOMPARABLE` 与对应稳定原因；不输出业务“改善/恶化/修复/回滚”结论；相同版本不同快照可 `COMPARABLE` 且仅记录 `snapshot_changed` |
| F2-T04 | 跨域关联只使用明确的可证明键 | 按 `proposal_id`、`execution_id`、`node_id`、`relation_id` 等持久键形成 `VERIFIED_LINK`；故意构造时间相近/文本相同但无键的对象不得关联；关联边必须带 `link_kind` 与 `raw_evidence_refs` |
| F2-T05 | 重复证据不被合并 | 同一 `execution_id` 两条事件、同一 execution_id 多授权行、重复 proposal 终态事件等输出重复/歧义 finding，不以“取第一条”或合并为一次成功；保留全部原始证据定位 |
| F2-T06 | 孤立证据保留独立 finding | 有 execution_id 事件但无 CONSUMED 授权，或有授权无对应事件，均保留独立 `ORPHAN_EVIDENCE`/`AUTHORIZATION_STATE_MISMATCH` finding，不挂接到邻近 proposal/授权，不静默丢弃 |
| F2-T07 | 缺失关联键不猜测 | 旧事件缺 `execution_id`、旧 proposal 缺 A2 关联、REVISE 修订边界不唯一、缺列/缺表/坏 JSON 时输出 `MISSING_LINK`/`LEGACY_UNVERIFIABLE`/`INCOMPARABLE`/limitation；不根据内容相似补键、不称 CLEAN、不自动修复 |
| F2-T08 | 两次检查的状态变化只作为观察记录 | 构造 `CONSUMED` 相关观察转为 `AUTHORIZATION_STATE_MISMATCH`、或 ISSUED 随时间过期等场景；时间线仅输出 `OBSERVED_*_CHANGE`/`TEMPORAL_LIFECYCLE_CHANGE` 与报告引用；不出现 `ILLEGAL_ACTION`/`DATA_CORRUPTION`/`ROLLED_BACK` 等因果结论 |
| F2-T09 | 业务结论与观察变化分离 | 人工记录写 `FALSE_POSITIVE_REPORTED` 或 `CONFIRMED_FINDING` 后，F1 原报告 `classification/status/coverage` 与原始领域表保持不变；查询结果将 `observed_*` 与 `manual_review` 分开；人工 review 不覆盖原 finding |
| F2-T10 | 人工核对采用追加式记录 | 对同一 report/finding 追加两条 review 并通过 `supersedes_review_id` 关联；`list_reviews` 返回两条且顺序稳定；旧记录内容不变；重复 `review_id` 或覆盖/删除操作被拒绝；记录带必需字段与固定 `advisory_only=true`/`automatic=false` |
| F2-T11 | 人工核对不能覆盖原始报告 | 尝试通过人工记录修改报告/finding 字段或重新生成同 `report_id` 不同内容被拒绝；`verify_report` 前后一致；review 仅引用 `report_id`/`finding_id`/`evidence_refs`；原始 finding 文本与哈希保持不变 |
| F2-T12 | 人工核对不能写入领域表 | 创建/追加人工记录前后，`knowledge_*`、`tool_authorizations`、`evidence` 等业务表全表快照与真实/临时 DB 文件哈希不变；SQL trace 无业务表 INSERT/UPDATE/DELETE/DDL；制品存储与领域库分离；哨兵写入口不被调用 |
| F2-T13 | 不可恢复事项明确给出人工处置边界 | 构造 `PENDING_UNVERIFIABLE_HISTORY`、`LEGACY_UNVERIFIABLE`、`LEGACY_INCONSISTENT`、缺表/坏 JSON 等场景；输出明确 `INSUFFICIENT_EVIDENCE`/`UNRECOVERABLE_OR_MANUAL_ESCALATION`/`BLOCKED_BY_MISSING_EVIDENCE` 与限制说明；不生成假修复结论，不自动补事件 |
| F2-T14 | 检查器没有自动执行任何恢复操作 | 对 `Database.write_unit/init_schema`、`AuthorizedToolExecutor.execute_authorized`、`ToolAuthorizationManager.issue/cancel/consume`、`StructureManager.apply_proposal_once/apply_structure`、`NodeManager.deprecate_for_execution_in_tx` 等哨兵在 F2 检查/比较/记录流程全期间禁止调用；所有建议 `automatic=false`/`executed_by_inspector=false`；只读 trace 与领域表快照验证无写 |
| F2-T15 | 真实研究库保持只读 | 对真实研究库执行 F2 检查/报告/比较流程前后 SHA256 完全一致；`PRAGMA user_version=7`；`knowledge_events=84`、`knowledge_proposals=0`、`knowledge_nodes=42`、无 `tool_authorizations` 表；未迁移、未建表、未写入；报告为 `UNVERIFIABLE` 不降级 CLEAN；人工记录制品不写入真实库 |

## 11. 待实现前冻结的接口清单（仅设计）

未来 F2 实现评审通过后，至少冻结以下只读/追加接口的签名和错误码：

- `RecoveryReportEnvelope.build(f1_report, *, now, inspector_version, contract_version) -> RecoveryReportEnvelope`
- `verify_report(report) -> None`（失败抛完整性错误，不修复）
- `compare_reports(previous, current) -> ComparableReportDiff`
- `RecoveryTimeline.append_report(report) -> TimelineEvent`
- `RecoveryWorkflow.inspect_case(case, now=None) -> RecoveryReportEnvelope`（仅调用 F1 只读检查）
- `RecoveryArtifactStore.append_report/get_report/append_review/list_reviews`（append-only；不写领域库）
- `record_manual_review(store, *, report_id, finding_id, reviewer, reviewed_at, review_status, reason, evidence_refs, supersedes_review_id=None) -> ManualReviewRecord`

接口不得包含 `repair`、`replay`、`apply`、`approve`、`consume_authorization`、`execute_tool`、`migrate`、`write_domain`。

## 12. 本轮边界声明

- 本文件仅为 **D3-F2 设计定稿稿**，等待用户评审；
- 未新增/修改任何业务代码或测试；
- 未修改 `memory/database.py`、schema（仍为 v9），未新增持久化表；
- 未修改 F1 或 D3-A1/A2/E1/E2 冻结产物；
- 未迁移、未写入真实研究库，真实库保持 SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`、schema_version=7；
- F2 代码实现、D3 第二/三批、M6-B4、Qwen/Teacher/GPU/参数训练均未获授权。
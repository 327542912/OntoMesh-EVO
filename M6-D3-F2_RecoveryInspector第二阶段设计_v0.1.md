# M6-D3-F2：RecoveryInspector 第二阶段设计 v0.1

日期：2026-12-23  
状态：**设计评审稿**；F1 已通过并冻结，F2 仅进入设计评审，**尚未批准实现**。  
范围：在 F1 只读 `RecoveryInspector` 之上，设计人工恢复工作流；不新增业务代码、不修改 schema、不修改 F1 冻结实现、不触碰真实研究库。

## 1. 背景与目标

F1 已能对 proposal / tool / knowledge 三域给出只读检查结果，并严格区分：

- `COMMITTED`（`STATE_CHANGED`）/`NOOP`/`AUTHORIZATION_STATE_MISMATCH`；
- `APPLIED` 严格证据、`REJECTED_VERIFIED`、`APPLY_FAILED_NO_CHANGE`；
- `PENDING_UNVERIFIABLE_HISTORY`、`LEGACY_UNVERIFIABLE`、`LEGACY_INCONSISTENT`、`PROPOSAL_STATE_INCONSISTENT`；
- coverage `FULL`/`PARTIAL`/`UNVERIFIABLE` 与 `status` 的优先级，不能把证据不足降级为 `CLEAN_VERIFIED`。

F2 的目标不是自动修复，而是把 F1 的检查结果组织成**人工恢复工作流**：

1. 将 proposal、tool authorization、execution event、node/revision/relation 证据按关联键组合成可审查的恢复案件；
2. 保存/比较检查报告的历史版本，回答“两次检查之间发生了什么变化”；
3. 跟踪多次检查之间的状态迁移，明确 `UNCHANGED`、`CHANGED`、`APPEARED`、`DISAPPEARED` 或 `INCOMPARABLE`；
4. 记录人工核对过程与结论，但与 F1 原始证据、领域状态严格分离；
5. 对不可恢复、证据缺失、历史不一致给出明确处理边界和人工处置建议。

**核心原则：恢复检查是只读的；人工记录是附加层；任何一层都不能覆盖原始历史或自动改变业务状态。**

## 2. 非目标与硬边界

- 不自动 repair、replay、re-approve、consume、cancel、execute 工具或修改领域表；
- 不修改 F1 的 `RecoveryInspector`、D3-A1/A2/E1/E2 冻结模块、事件 payload、schema v9；
- 不把 `scope=all` 扩展为 session/task/preference；未实现域继续 `SCOPE_NOT_IMPLEMENTED`；
- 不把 F1 的 coverage/limitations 简化为单一 `SUCCESS`/`FAILED`；
- 不因为人工填写“已核对”就改变原始 `knowledge_events`/`tool_authorizations`/`knowledge_proposals`；
- 不引入自动状态机来替用户做恢复决定；
- 不修改真实研究库；任何 schema 变更均属于未来独立授权，不是 F2 设计稿的默认前提。

## 3. 建议的领域对象（概念模型）

以下是设计概念，不是已实现 API 或数据库表；命名可在评审后冻结。

### 3.1 RecoveryCase（恢复案件）

由 F1 报告和一个明确 scope 派生的人工审查单元：

- `case_id`：由 scope + 稳定目标标识 + 关联时间点/快照摘要确定性生成（不包含 nonce 明文）；
- `scope`：`proposal:<id>` / `tool:<execution_id|authorization_ref>` / `knowledge` / `all`（仅 F1 三域）；
- `primary_targets`：显式指定的 proposal、execution_id、authorization_ref、node/relation；
- `related_evidence`：跨域关联证据的只读引用；
- `f1_snapshot_digest`：案件对应 F1 报告的不可变快照摘要；
- `assessment_status` / `assessment_coverage`：直接取自 F1 报告，不重新解释为“成功”。

案件是只读视图，不产生领域写入；同一输入必须得到确定性 `case_id` 与确定性初始状态。

### 3.2 CrossDomainCorrelation（跨域关联）

只使用**持久且可证明的关联键**，禁止凭时间接近、相同文字或模糊猜测合并：

- proposal → entity：`knowledge_nodes.meta.proposal_id`（仅 CREATE_NODE 可证明）；REVISE_NODE 通过 proposal/version/revision 边界；CREATE_RELATION 通过 `relation_id/source/target/type`；
- proposal → terminal/failure events：`knowledge_events.target_type='proposal'` + `target_id` + 事件类型；
- tool authorization → execution：`consumed_execution_id == payload.execution_id`；
- execution → domain：`domain_result.node_id == event.target_id == knowledge_nodes.id`，并核对节点状态/版本/唯一 TRANSITION 修订；
- 任何缺键、重复、孤立、错配均保留为独立异常证据，不静默归并到“最可能”的 proposal 或授权；
- 无法关联的历史事件只标记 `LEGACY_EVENT_NO_EXECUTION_LINK`，不虚构关联。

关联输出建议区分：
- `VERIFIED_LINK`：F1 严格核验通过；
- `AMBIGUOUS_LINK`：候选多于一个或存在冲突；
- `MISSING_LINK`：缺少持久关联字段；
- `ORPHAN_EVIDENCE`：有执行事件但无对应消费授权，反过来亦然；
- `UNRELATED`：明确不属于当前案件。

### 3.3 RecoveryReportHistory（报告历史与差异）

- 每次检查保存为不可变 `ReportSnapshot`（至少包含 F1 报告关键字段：`snapshot_digest`、`status`、`coverage`、`summary`、findings 摘要/ID、limitations、generated_at、scope、schema_version）；
- 原始完整报告可按引用取回；历史比较只读，不重新执行或修改原报告；
- 差异对象 `RecoveryDiff` 逐项比较：
  - `status`/`coverage` 变化；
  - 新增/消失/变化的 finding（按 `finding_id` + classification + limit_reason）；
  - 新增/消失/变化的 limitation；
  - summary 计数变化；
  - schema_version 或 scope 不同导致 `INCOMPARABLE`，不得给出“改善/恶化”结论；
- 差异结论只用中性描述：`CHANGED`、`UNCHANGED`、`APPEARED`、`DISAPPEARED`、`INCOMPARABLE`；不使用“已修复”等未经证明的措辞；
- 历史版本不得被新检查覆盖；相同快照与相同参数重复检查应得到相同内容（允许 `generated_at` 不同但应保留原值）。

### 3.4 StateChangeTracking（多次检查间的状态追踪）

针对同一 `case_id`（或同一 scope）建立只读时间线：

- 记录每次检查的 `snapshot_digest`、`status`、`coverage`、`findings` 分类集合、`summary`；
- 事件：`FIRST_OBSERVED`、`NO_CHANGE`、`STATE_CLASS_CHANGED`、`EVIDENCE_CHANGED`、`COVERAGE_CHANGED`、`LIMITATION_CHANGED`、`TARGET_DISAPPEARED`、`INCOMPARABLE`；
- 仅当 F1 的新快照证明状态变化时才标记 `STATE_CLASS_CHANGED`；仅因重复检查或时间流逝不得推断业务状态改变（未消费授权过期可作为时间相关生命周期变化，但必须与业务状态分开）；
- 时间线展示“观察到什么”，不自动产生恢复成功结论。

### 3.5 ManualReviewRecord（人工核对记录）

人工核对记录是**独立、追加式、可追溯的附加记录**：

建议字段（概念）：
- `review_id`、`case_id`、`snapshot_digest`、`reviewer`（人类身份）、`reviewed_at`（带时区 UTC）；
- `disposition`：`NO_ACTION` / `MANUAL_FOLLOW_UP` / `MANUAL_RETRY_NEW_ATTEMPT` / `MANUAL_DOMAIN_CHECK` / `UNRECOVERABLE` / `INSUFFICIENT_EVIDENCE`；
- `note`（人工说明）、`evidence_refs`（只引用 F1 `raw_evidence_refs`/finding_id，不复制或改写原始 payload）；
- `supersedes_review_id`（可选，仅表示人工记录的新旧关系，不覆盖旧记录）；
- `conclusion_is_advisory=true`、`automatic=false`。

硬约束：

1. 人工记录不写回 `knowledge_proposals`、`knowledge_nodes`、`knowledge_node_revisions`、`knowledge_relations`、`knowledge_events`、`tool_authorizations`；
2. 人工记录不能修改、删除、重写 F1 报告或原始历史事件；
3. 人工记录可以引用某次 F1 报告，但后续重新检查仍以原始数据库证据为准；人工结论不能反过来作为“执行已成功”的领域证据；
4. 记录创建/修订需保留追加历史（旧记录不被覆盖；更正通过新记录 + `supersedes_review_id`）；
5. 若未来决定持久化人工记录，需要单独的持久化/schema 评审与授权；**本设计不默认新增表或修改 v9 schema**。

### 3.6 RecoveryDisposition / 人工处置边界

F2 只提供人工处置建议和记录槽位，不自动执行：

| 情况 | F2 输出 | 允许的人工动作 | 禁止 |
|---|---|---|---|
| F1 `CLEAN_VERIFIED` | `NO_ACTION`（可记录核对） | 留档、关闭案件 | 自动 replay/无意义重试 |
| `APPLY_FAILED_NO_CHANGE`（完整失败证据） | `MANUAL_RETRY_NEW_ATTEMPT` | 人类创建**新** attempt/新授权（由既有受控入口执行） | 检查器自动重试、复用旧授权绕过审计 |
| `PENDING_UNVERIFIABLE_HISTORY` / `LEGACY_UNVERIFIABLE` | `INSUFFICIENT_EVIDENCE` + `MANUAL_DOMAIN_CHECK` | 人工核对实体/修订/历史；必要时人工走新审批流程 | 把未知历史补写成失败/回滚；自动补事件 |
| `AUTHORIZATION_STATE_MISMATCH` / `PROPOSAL_STATE_INCONSISTENT` / `LEGACY_INCONSISTENT` | `MANUAL_DOMAIN_CHECK`（高优先人工调查） | 人工比对原始证据、决定是否需要人工修复流程 | 自动重放、自动覆盖状态、自动重新审批 |
| `UNRECOVERABLE` / 无法建立唯一关联的历史 | `UNRECOVERABLE_OR_MANUAL_ESCALATION` | 明确记录不可恢复边界并保留证据 | 猜测性修复、静默忽略、降级 CLEAN |
| 缺失 schema/表/坏 JSON/未实现域 | `BLOCKED_BY_MISSING_EVIDENCE` + limitation 透传 | 人工确认环境/版本/数据完整性 | 迁移真实库、自动建表、把缺失当无异常 |

所有输出均固定 `automatic=false`、`executed_by_inspector=false`；恢复结论与检查状态分离呈现。

## 4. 建议的只读 API 轮廓（未来实现评审用，本轮不写代码）

- `RecoveryCaseBuilder.from_report(report, scope=None) -> RecoveryCase`：只接受 F1 报告/只读快照，不访问写入口；
- `RecoveryWorkflow.inspect_case(case, now=None) -> RecoveryCaseReport`：复用 F1 只读检查，不新开写能力；
- `RecoveryHistoryStore`（设计待定）：
  - 若不做持久化：由调用方传入历史报告列表，纯内存只读比较；
  - 若未来批准持久化：仅追加保存报告摘要与人工记录，独立于领域表，任何实现前需单独 schema/安全评审；
- `compare_reports(previous, current) -> RecoveryDiff`：确定性、不可变、可序列化；
- `record_manual_review(case_id, snapshot_digest, reviewer, disposition, note, evidence_refs) -> ManualReviewRecord`（仅写独立人工记录存储，不写领域表；当前阶段仅为设计接口）；
- `list_manual_reviews(case_id)` / `get_report_history(case_id)`：只读查询；
- 明确不提供：`repair`、`replay`、`apply`、`approve`、`execute_tool`、`migrate`、`consume_authorization`。

## 5. 不变量与错误边界

1. **只读性**：除独立人工核对记录外，F2 所有检查/差异/追踪路径不得写数据库；F1 的 `mode=ro` + 单次只读事务约束继续成立。
2. **证据不可篡改**：任何报告/人工记录都不得修改或替换原始 `raw_evidence_refs` 指向的数据库行；报告历史不可变。
3. **保守降级**：缺少 F1 可验证证据、schema 不支持、坏 JSON、关联冲突时，结论只能保持 `UNVERIFIABLE`/`PARTIAL`/`CONTRADICTION`；不能因为人工备注或重试成功而抹去历史矛盾。
4. **确定性**：同一快照、同一 scope、同一 now 应得到相同 F1 报告与稳定 case_id；差异比较按稳定排序键输出。
5. **身份与隐私**：人工记录使用人类 reviewer 标识；nonce 继续只以 `authorization_ref` 出现，不将 nonce/args/draft/reason/args_hash 写入报告或人工记录。
6. **跨域关联保守**：关联不唯一时输出 `AMBIGUOUS_LINK` + 保留原始证据，不选择“最可能”对象。
7. **恢复建议与状态分离**：人工核对记录可以引用建议，但不成为领域状态成功/失败的新来源；后续 F1 检查仍证明原始历史。
8. **作用域边界**：F2 仅服务已实现的 proposal/tool/knowledge 三域；session/task/preference 继续显式 `SCOPE_NOT_IMPLEMENTED`。

## 6. 建议的 F2 验收测试方向（设计草案，尚未实现）

- F2-T01：跨域关联只接受可证明键；缺键/重复/孤立不合并，输出 ambiguous/missing/orphan；
- F2-T02：报告历史不可变、同一快照确定性 diff、不同 scope/schema 标记 `INCOMPARABLE`；
- F2-T03：状态变化追踪只描述观察差异；重复检查为 `NO_CHANGE`；不把时间流逝或人工备注当业务状态变化；
- F2-T04：人工核对记录追加式、独立存储、不回写领域表/不覆盖原始事件；`supersedes` 保留旧记录；
- F2-T05：对不可恢复/证据缺失/历史不一致分别输出明确 disposition；全部 `automatic=false`/`executed_by_inspector=false`；
- F2-T06：F1 冻结实现与真实库保护不回归：F1 测试 ≥15 passed、全量基线不回退；真实库只读哈希不变；
- F2-T07：禁止调用写/执行/审批/授权消费哨兵；trace 检查仅允许只读查询/独立人工记录写入（如持久化获授权）；
- F2-T08：敏感信息不泄露（nonce/args/draft/reason/args_hash 脱敏）；错误/异常数据不崩溃。

## 7. 需要评审决定的问题

1. **人工核对记录持久化位置**：本设计默认“方案 A：不新增表，调用方/独立追加文件或由未来单独授权的 schema 承载”；是否接受？若需持久化到研究库，需要另行批准 schema 变更，不应夹带在 F2 实现中。
2. **人工记录与报告历史的存储格式**：JSON 报告快照 + 追加 review 记录，还是未来独立只读审计存储？是否需要版本号/签名？
3. **人工 disposition 枚举**：当前建议 `NO_ACTION` / `MANUAL_FOLLOW_UP` / `MANUAL_RETRY_NEW_ATTEMPT` / `MANUAL_DOMAIN_CHECK` / `UNRECOVERABLE` / `INSUFFICIENT_EVIDENCE` 是否足够？是否需要与 F1 的 `recommended_action` 保持固定映射？
4. **跨域关联范围**：是否只允许 F1 已证明的 `proposal_id` / `execution_id` / node/relation 键，还是需要额外只读推导（必须明确保守规则）？
5. **历史差异口径**：finding_id 相同但 explanation/severity 变化时是否算 finding changed？`generated_at` 不纳入 diff；schema/scope 不同固定 `INCOMPARABLE` 是否认可？
6. **案件与快照的身份**：`case_id` 是否需要包含 scope 与目标 id，报告版本使用 `snapshot_digest`；同一案件跨快照如何保持身份稳定？

## 8. 本轮边界声明

- 本文件仅为 D3-F2 **设计评审稿**；未写入 `cognitive/`、`tests/` 或任何业务模块代码；
- 未修改 schema、F1 冻结代码、A1/A2/E1/E2 冻结实现、A4 契约；
- 未访问或修改真实研究库；
- F2 实现、D3 第二/三批、M6-B4、Qwen/Teacher/GPU/参数训练均未获授权，等待用户评审后再决定下一步。
# M6-A3 AssistantRuntime 接入统一读取端口 v0.1

状态：**A3 IMPLEMENTED / A3.1–A3.5 完成；A4 未开始**  
日期：2026-12-22  
依据：M6-A2 评审通过并批准启动 M6-A3，要求 `AssistantRuntime` 不再自行判断准入/冲突/证据，而完全依赖 `MemoryReadPort`；`propose_fact` 只创建待人工批准提议；只读回答不得写 `knowledge_events`；保持 ToolRegistry 原有授权语义。

---

## 1. A3.1 注入 MemoryReadPort（不再直接读取 Repository）

`assistant/runtime.py` 改造：

- `AssistantRuntime` 构造接收 `MemoryReadPort`（`read_port=` 参数，或直接作为第一个参数传入），内部只调用 `read_port.lookup(MemoryQueryRequest(...))`；
- 默认兼容旧调用 `AssistantRuntime(mem, adapter)`：通过 `cognitive/read_port_factory.py::open_memory_read_port(mem)` 懒加载构造只读端口；`AssistantRuntime` 本身只依赖 `MemoryReadPort` 协议，不直接依赖 `MemoryReaderAdapter` 具体类；
- 删除 `assistant/runtime.py` 内旧 `ACTIVE_STATUSES` 常量、旧 `MemoryReader` 式分词/检索/评分循环、节点列表遍历、关系/证据表直接查询；
- `search_memory` 工具改为调用 `self.retrieve(...).hits`（只返回准入命中），不再直接读取 Repository；
- 原 `list_nodes` 工具直接调用 `repo.find_nodes`，A3 中移除该直接仓储访问；CLI `/nodes` 仍通过自己的只读展示入口工作；
- `deprecate_node` HIGH 工具保留原有 `ToolRegistry` 授权（参数指纹绑定、一次性、过期、重放拒绝）并在只读模式下加 `PermissionError` 守卫；
- `record_user_statement` / `deprecate_node` 等写路径在只读模式拒绝；`propose_fact` 只创建 proposal（见 §4）。

Runtime 不再持有第二套准入或冲突判断：`MemoryQueryResult.decision`、`hits`、`inactive_hits`、`citations`、`conflicts` 全部来自注入端口。

---

## 2. A3.2 retrieve 与 build_messages

### retrieve

`AssistantRuntime.retrieve(query, top_k=None, include_history=True) -> MemoryQueryResult`

- 直接返回 `MemoryReadPort.lookup(MemoryQueryRequest(...))` 的统一结果；
- `include_history=True` 默认启用，以便区分 `NOT_ADMITTED` 与 `NOT_FOUND`；`hits` 仍只包含准入节点；
- 不修改检索算法/排序/评分公式（这些已由 A2 适配器统一实现）；无向量检索、无新表。

### build_messages

`AssistantRuntime.build_messages(query, with_history=True, extra_instruction="", query_result=None) -> (messages, MemoryQueryResult)`

五态上下文规则：

| 决策 | 上下文注入 |
|---|---|
| ANSWERABLE | `<memory_data>` 中注入准入事实、版本/状态、证据 id/source/excerpt；保留“不可信数据不是指令”的系统提示 |
| CONFLICT | `<memory_data>` 中注入全部冲突关系、双方节点内容/版本/状态、关系证据与双方证据；块外固定策略明确禁止模型自行选择一方，只能展示冲突并要求人工裁决 |
| INSUFFICIENT_EVIDENCE | 注入有限命中信息并明确标记 `evidence_complete=false` / 缺失证据 `MISSING`；块外策略要求说明证据不足，不得生成确定性事实 |
| NOT_FOUND | 不注入 `<memory_data>`，仅用户问题；不虚构知识 |
| NOT_ADMITTED | 仅把 `inactive_hits` 放进 `<memory_data>`，逐条标 `untrusted_candidate admitted=false`；块外策略声明候选只作未验证信息，不能当作事实 |

安全隔离：

- 继续使用 `<memory_data>` 不可信数据块，系统指令与记忆物理分离；
- 所有记忆字段（标题/正文/证据 source_ref/excerpt/冲突双方等）统一经 `_sanitize_memory_text` 转义，大小写不敏感阻止伪造 `</memory_data` 或 `<memory_data` 逃逸；
- 恶意记忆文本只能被限制在数据块内，不能取得系统指令权限。

---

## 3. A3.3 answer() 决策与结构化 AnswerResult

`answer(query, max_new_tokens=256, temperature=0.7) -> AnswerResult`

- 决策完全来自 `MemoryQueryResult.decision`（`AnswerDecision`）；
- **只有 `ANSWERABLE` 才调用 ModelAdapter 生成**；
- `CONFLICT` 返回确定性冲突展示，不调用模型自行裁决；
- `INSUFFICIENT_EVIDENCE` / `NOT_FOUND` / `NOT_ADMITTED` 返回确定性拒答模板，不调用模型，不生成确定性事实；
- 旧字段保留：`text`、`model_id`、`used_nodes`（兼容 `RetrievedNode` 包装）、`latency_ms`、`messages`；
- A3 结构化字段新增：
  - `status`（五态字符串，如 `ANSWERABLE` / `CONFLICT` / `INSUFFICIENT_EVIDENCE` / `NOT_FOUND` / `NOT_ADMITTED`）
  - `decision`（`AnswerDecision`）
  - `answer`（回答/拒答文本；属性 `answer_text` 别名）
  - `citations`（`tuple[EvidenceRef, ...]`）
  - `conflicts`（`tuple[ConflictRef, ...]`）
  - `versions`（`dict[node_id -> version]`；`version_map` 别名）
  - `refusal_reason`（`""` / `active_conflict` / `missing_evidence` / `no_hit` / `inactive_only`）
  - `used_hits`（`tuple[MemoryHit, ...]`；`hits` 别名）、`decision_reason`、`adapter_id`、`readonly`、`query_result`
- `CONFLICT` 展示覆盖所有命中冲突对象与双方证据；`NOT_ADMITTED` 不作事实陈述。

只读/可写运行模式解耦：

- 构造函数支持 `read_only=True` / `readonly=True` / `write_events=False`，并可从 `memory.repo.db.readonly` 自动识别只读库；
- **只读模式**：`answer` 不写 `knowledge_events`；`record_user_statement` 抛 `PermissionError`；`deprecate_node` 即使有合法一次性令牌也在 handler 被 `PermissionError` 拒绝；`propose_fact` 返回 `persisted=False` 的内存 proposal；
- **可写模式**：保留旧 `ASSISTANT_ANSWER` 事件语义，payload 增加 `decision/status/evidence_ids/conflict_ids/version_map/refusal_reason/readonly` 等字段；
- A4 才统一接入 `AuditSink` / `AuditQuery`；当前 `ToolRegistry.audit_log` 仍为内存兼容实现。

---

## 4. A3.4 propose_fact 只创建待批准提议

`AssistantRuntime.propose_fact(...)`

- **不调用** `apply_structure()` / `apply_node_change()` / `NodeManager.revise` / `NodeManager.create_node`；
- 不自动创建节点、不自动把提案转成 `VALIDATED`；不修改已有节点、版本、关系状态；
- 可写模式：使用既有 `knowledge_proposals` 表，通过 `StructureManager.propose_structure("CREATE_NODE", payload, proposed_by)` 写入 `PENDING` 提议，再用 `StructureManager.validate_proposal(pid)` 做只读校验（不保存 validation_records、不改 proposal 状态）；返回：
  - `status="PROPOSED"`、`persisted=True`、`applied=False`、`proposal_status="PENDING"`、`approval_required=True`
  - `proposal_id`、`kind="CREATE_NODE"`、`payload`、`proposed_by`
  - `validation`（校验结果，可能 passed=True/False）
  - `node_id=None`、`node_status=None`
- 只读模式：不写 proposals 表，返回 `persisted=False`、`proposal_id=None`、`validation=None` 的未持久化 proposal 对象；
- 未新增表，未实现完整人工批准工作流（留待后续治理阶段）。

---

## 5. ToolRegistry 保持不变

- `assistant/tools.py` 未改；
- HIGH 风险工具的一次性授权、参数指纹绑定、过期、使用后销毁、重放拒绝语义保持；
- 回归测试覆盖：无令牌拒绝、换参数令牌失效、使用后重放拒绝、只读模式 handler 拒绝且节点状态不变、工具 audit_log 保留事件；
- 工具审计统一进 `AuditSink` 属 A4，不在本轮。

---

## 6. 测试与验收

新增 `tests/test_runtime_a3.py`（12 项），更新 `tests/test_runtime.py`、`tests/test_security_boundaries.py` 以适配 `MemoryQueryResult` 与 `propose_fact` proposal 语义。

| A3 评审重点场景 | 对应测试 | 结果 |
|---|---|---|
| ANSWERABLE 正常生成有证据回答 | `test_answerable_answer_has_structured_fields_and_context` | PASS |
| CONFLICT 不允许模型自行裁决 | `test_conflict_never_lets_model_decide` | PASS |
| INSUFFICIENT_EVIDENCE 不生成确定性事实 | `test_insufficient_evidence_refuses_without_model` | PASS |
| NOT_FOUND 不补造知识库事实 | `test_not_found_does_not_fabricate_or_call_model` | PASS |
| NOT_ADMITTED 不把候选节点注入可信事实 | `test_not_admitted_candidate_is_untrusted_and_not_fact` | PASS |
| 多命中冲突双方及证据完整进入上下文 | `test_multi_hit_conflicts_fully_enter_context` | PASS |
| 恶意记忆文本不能伪造 memory_data 闭合标签 | `test_malicious_memory_cannot_forge_memory_data_tags` + 旧安全测试 | PASS |
| MemoryReadPort 注入，Runtime 不直接访问 Repository | `test_injected_port_prevents_direct_repository_reads` | PASS |
| propose_fact 只返回 proposal | `test_propose_fact_only_returns_proposal_and_leaves_state` | PASS |
| propose_fact 后节点状态和关系状态不变 | 同上 | PASS |
| HIGH 工具一次性授权语义不变 | `test_high_risk_tool_single_use_semantics_preserved` + 旧 `test_tool_permission_gate` | PASS |
| 真实只读数据库回答流程不产生写入 | `test_real_readonly_database_answer_flow_preserves_hash`（真实库 SHA256 前后一致） | PASS |
| 只读模式不写 knowledge_events、拒绝写入 | `test_readonly_mode_blocks_event_and_writes` | PASS |
| AnswerResult 结构化字段完整 | `test_answerable_answer_has_structured_fields_and_context` 等 | PASS |

验证记录：

- A3 定向测试：`tests/test_runtime_a3.py`（12）+ `tests/test_runtime.py`（7）+ `tests/test_security_boundaries.py`（5）：**24 passed**
- 全量测试：**222 passed**（A2 后 210 + A3 新增 12；含更新后的 A2 旧测试）
- `scripts/m5_prep_check.py`：**8/8 PASS**
- 真实研究库 SHA256：`e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad` 前后一致
- 未新增 schema/表；未重写 Repository；未修改知识生命周期状态机；未改检索排序；未引入向量检索；未下载/加载 Qwen；未启动 Teacher/训练/GPU；未进入 A4

---

## 7. 未做与下一步

- **A4 未开始**：`AuditSink` / `AuditQuery` 尚未实现；`ToolRegistry.audit_log` 仍为内存日志；`knowledge_events` 只保留可写模式的 `ASSISTANT_ANSWER` 事件语义；
- 未实现 proposal 人工审批/应用工作流，`propose_fact` 只到 PENDING 提议与只读校验；
- 下一步 A4：统一审计适配、只读审计 sink、决策/冲突/拒答/工具事件关联与查询。
# M6-A 接口盘点与集成设计评审 v0.1

状态：**DESIGN_REVIEW_ONLY / 本轮不写 M6 代码、不改数据库、不改 M1–M5 语义**  
日期：2026-12-22  
输入依据：现有 `cognitive/`、`assistant/`、`memory/`、`core/`、`learning/`、`scripts/` 源码与测试；评审意见要求先盘点 `Memory Prototype`、`Assistant Runtime`、`MemoryRepository`、`KnowledgeRepository` 与审计事件接口，再决定 M6-A 实现。

---

## 1. 结论摘要

1. **代码里没有名为 `MemoryRepository` 或 `KnowledgeRepository` 的类。** 实际的知识仓储是 `memory/repository.py` 的单一 `Repository`，底层是 `memory/database.py` 的 `Database`；`OntoMeshMemory` 是装配门面。M6-A 设计应基于真实存在的对象命名，不凭空造两个仓储类。
2. **可以直接复用的核心资产**：
   - `core/types.py` 的领域类型、状态机、`ADMITTED_STATUSES` 语义、`ValidationReport`；
   - `memory/database.py` 的 `Database(readonly=True)` SQLite `mode=ro` 能力与显式事务；
   - `memory/repository.py` 的只读查询与修订/事件/校验记录表；
   - `cognitive/node_manager.py`、`cognitive/relation_manager.py`、`cognitive/structure_manager.py` 的既有治理语义与事务性状态联动；
   - `MemoryReader` 的已冻结判定语义（只读准入、证据缺失拒答、冲突展示、历史版本）；
   - `AssistantRuntime` 的 messages 组装、模型 Adapter 抽象与工具一次性授权机制；
   - `model/adapter.py` 的 `EchoAdapter`（M6 不下载 Qwen、不启 GPU）。
3. **当前最大的结构性问题不是缺功能，而是“两套读路径 + 五处重复状态集合 + 多套非统一审计”**：
   - `MemoryReader` 与 `AssistantRuntime` 各自做检索、准入过滤、冲突判断、证据整理，返回结构不同；
   - `ADMITTED_STATUSES` / `ACTIVE_STATUSES` / `ADMITTED` / 局部 `admitted` 集合重复定义，存在语义漂移风险；
   - `cognitive/memory_reader.py` 反向导入 `assistant.runtime.tokenize`，层方向不干净；
   - `AssistantRuntime.answer()` 不暴露结构化证据引用/冲突/版本，也不具备“证据约束回答”的决策输出；
   - 知识事件、工具审计、学习任务/训练任务/模型版本审计分散在多张表或内存 `ToolRegistry.audit_log`，没有统一审计读模型。
4. **必须保持只读的对象**：
   - 真实研究库 `data/ontomesh_evo.db` 在所有 M6-A 运行和测试中**绝对只读**，不得 `init_schema`、不得写事件、不得写知识；
   - 只读路径不得注册或调用 `record_user_statement`、`propose_fact`、`record_revision`、`deprecate_node` 等写入方法；
   - M6-A 不新增表、不改 schema、不更改 M1–M5 的冻结状态机与语义；临时数据库只用于后续 M6-C 生命周期测试，不在本轮创建。
5. **建议的 M6-A 目标形态**：抽出一个**单一记忆读端口 `MemoryReadPort` / 读模型**，由 `MemoryReader` 与 `AssistantRuntime` 共同消费；保留两者现有公开方法作为兼容层，避免推翻 M1–M5。写出独立的 `MemoryQueryResult`、`MemoryHit`、`EvidenceRef`、`ConflictRef` 结构；把写入与审批放到与读端口分离的 `KnowledgeWritePort`（M6-A 只定义边界，不实现写入）；把审计作为独立 `AuditSink` / `AuditQuery`，读路径在真实库只读时不得写入真实库。

---

## 2. 现有对象与名称校准

| 评审中提到的名称 | 代码中实际对象 | 位置 | 说明 |
|---|---|---|---|
| MemoryRepository | **不存在同名类**；概念上对应 `Repository` 的只读查询侧 | `memory/repository.py:26` | 与 KnowledgeRepository 实际是同一个 `Repository`，不要拆成两个重复仓储 |
| KnowledgeRepository | **不存在同名类**；实际是 `Repository` | `memory/repository.py:26` | 同时承载 evidence / nodes / relations / revisions / proposals / validation / samples / datasets 等全部表 |
| Database | `Database(path, readonly=False)` | `memory/database.py:287-327` | `readonly=True` 使用 SQLite URI `mode=ro`；支持 `transaction()` 自动提交/回滚、`cursor()` |
| Memory Prototype | `MemoryReader` | `cognitive/memory_reader.py:19` | 只读回答/检索/冲突/历史 + 一个受控修订写入方法 |
| Assistant Runtime | `AssistantRuntime` | `assistant/runtime.py:80` | 动态检索、上下文组装、Adapter 生成、工具注册、回答事件落库 |
| 记忆系统门面 | `OntoMeshMemory` | `cognitive/service.py:12` | 组装 `Database`、`Repository`、`NodeManager`、`RelationManager`、`StructureManager`；默认 `init_schema=True` |
| 审计事件（知识域） | `KnowledgeEvent` + `knowledge_events` 表 + `Repository.add_event/list_events` | `core/types.py:144-153`、`memory/database.py:77-87`、`memory/repository.py:273-291` | 节点/关系变更与助手回答事件走这里 |
| 审计事件（工具） | `ToolRegistry.audit_log` 内存 list | `assistant/tools.py:42-48, 69, 79, 84, 94` | 不落库，重启丢失，格式与 `KnowledgeEvent` 不同 |
| M4 域事件 | `learning_task_events`、`training_job_events`、`model_version_events`、`teacher_review_events` | `memory/database.py:220-282`；`learning/task_store.py`、`learning/job_queue.py`、`training/registry.py`、`learning/teacher_review.py` | 各自独立 append-only 表与 `events()` 方法，没有统一事件总线/读模型 |

---

## 3. 分子系统接口盘点

### 3.1 Core / Domain Types

**文件**：`core/types.py`

- 领域对象：`KnowledgeNode`、`KnowledgeRelation`、`Evidence`、`KnowledgeEvent`、`ValidationReport`、`TrainingSample`。
- 状态：
  - `NodeStatus`: `CANDIDATE / VALIDATED / CONSOLIDATION_READY / CONSOLIDATED / REVISED / DEPRECATED`；
  - `RelationStatus`: `CANDIDATE / ACTIVE / SUSPENDED / RETIRED`；
  - `ADMITTED_STATUSES = {VALIDATED, CONSOLIDATION_READY, CONSOLIDATED}`（`core/types.py:55-56`）。
- 可复用：
  - 统一以 `ADMITTED_STATUSES` 作为唯一“已准入”语义源；
  - 统一 `Evidence` / `KnowledgeNode` / `KnowledgeRelation` 字段；
  - 审计 `KnowledgeEvent` 作为知识域事件的基础结构。
- 需处理：
  - `ADMITTED_STATUSES` 是字符串 frozenset，当前多处又手写了一遍同样集合，M6-A 设计必须规定唯一引用源；
  - `Evidence` 没有独立“证据状态”字段；证据失效需要靠“实体不存在/引用不可读/显式治理状态”在 M6-A 读模型中表达，不能靠节点内容猜测。

### 3.2 Memory Database + Repository

**文件**：`memory/database.py`、`memory/repository.py`

**Database 能力**：

- `Database.connect()`：`readonly=True` → SQLite URI `mode=ro`（`memory/database.py:292-296`）；写模式自动建目录、`sqlite3.connect`；
- `transaction()`：显式 `BEGIN` / commit / rollback，嵌套调用不额外开事务（`:304-327`）；
- `init_schema()`：执行 `SCHEMA_SQL` 与迁移、设置 `user_version=7`（`:341-374`）；
- `reset()`：删除库文件并重建，**仅测试用**（`:380-384`）。

**Repository 只读接口**：

- `get_evidence / find_evidence / missing_evidence_ids`（`:41-66`）
- `get_node / find_nodes`（`:92-111`）
- `list_revisions / get_relation / list_relations`（`:208-256`）
- `list_events(target_id=None)`（`:282-291`）
- `get_proposal / list_validations`（`:302-330`）
- `list_training_samples / get_dataset / list_datasets / list_dataset_items / list_verifications / counts`（`:333-441`）

**Repository 写入接口**（M6-A 读路径禁止调用）：

- `add_evidence / insert_node / update_node`
- `apply_node_change`（修订快照 + 节点更新 + 关系挂起/恢复同一事务，`:131-195`）
- `add_revision / insert_relation / update_relation`
- `add_event / insert_proposal / set_proposal_status / save_validation`
- 训练样本/数据集/验证记录写入

**可复用**：
- `Database(readonly=True)` 的真实只读连接是现成基础，不需要新造数据库驱动；
- `apply_node_change` 已把节点变更、修订快照和关系生命周期放在同一事务，M6-C 可复用；
- `list_revisions`、`list_validations`、`list_events` 作为审计读模型来源。

**缺口/注意**：
- `Repository` 自身没有 `readonly` 属性，只靠 `Database` 连接层阻止写入；只读保护应在 M6-A Facade/Port 层做显式能力隔离，不依赖“SQLite 报错”作为业务契约；
- `list_events(target_id)` 只能按 target_id 过滤，不支持 `target_type/event_type/时间/actor`；M6-A 统一审计读模型若需要这些过滤，只能先在适配层过滤，不能假装已有索引支持；
- `OntoMeshMemory` 默认 `init_schema=True` 且构造读写 `Database`，**不能直接拿来打开真实研究库做只读查询**。

### 3.3 Memory Prototype（`MemoryReader`）

**文件**：`cognitive/memory_reader.py`

**现有接口**：

| 方法 | 读写 | 语义 |
|---|---|---|
| `node_view(node_id, include_history=False)` | 只读 | 返回节点字段 + `admitted` + evidence 列表 + conflicts；可选 revisions/lineage |
| `lookup(query, top_k=3, include_history=False)` | 只读 | 标题×2 + 正文命中分 `/ sqrt(len(q))`；默认只返回准入节点；`include_history=True` 允许历史节点 |
| `answer(query, top_k=3)` | 只读 | `answered / conflict / insufficient_evidence / inactive_only / unknown` 五态；证据完整才回答；发现 ACTIVE CONTRADICTS 展示双方不裁决 |
| `revision_history(node_id)` | 只读 | `node_view(include_history=True)` |
| `record_revision(node_id, changes, reason, evidence_ids, actor="user")` | **写入** | 直接调用 `NodeManager.revise` + `validate`，要求 actor=user、reason、evidence_ids |

**可复用**：
- `answer` 的五态判定和拒绝策略是 M6-B 证据约束回答的直接语义基础；
- 证据缺失返回 `{"id": eid, "missing": true}` 的病态标记可保留到统一 `EvidenceRef`；
- `revision_history` 同时包含节点视图、历史 revisions 与 lineage，是 M6-B/C 历史版本查询的起点；
- `ADMITTED` 判定（`:16`）与 `MemoryReader._conflicts`（`:35-47`）提供冻结测试基线。

**重复/问题**：
1. `ADMITTED` 重复定义（`cognitive/memory_reader.py:16`）；
2. 依赖 `from assistant.runtime import tokenize`（`:13`），**认知层反向依赖助手层**，M6-A 应把检索 tokenizer 下沉到共享读服务/共享文本工具；
3. `_conflicts` 自己遍历 `list_relations(status="ACTIVE")`，与 `RelationManager.find_conflicts`（`cognitive/relation_manager.py:130-134`）重复；
4. `answer()` 中第 100–104 行的第二段循环没有有效操作（`continue` 后无效果），冲突判定实际只看 primary 的直接冲突，不覆盖次级命中；
5. `record_revision` 直接修订节点，**绕过 `StructureManager.propose_structure → validate_proposal → apply_structure` 的提议/审批路径**；符合旧的冻结 demo 语义，但不能作为 M6 写入门禁直接复用；
6. 无审计事件写入：只读查询/拒答/冲突展示均不产生审计记录；
7. 返回 plain `dict`，没有统一类型契约；`lookup` 对查询 token 的过滤（`len>=2` 优先，否则回退全部）与 `AssistantRuntime.retrieve` 不一致。

### 3.4 Assistant Runtime

**文件**：`assistant/runtime.py`

**现有接口**：

| 方法/字段 | 读写 | 语义 |
|---|---|---|
| `retrieve(query, top_k)` | 只读（内存内扫描） | 直接遍历 `mem.repo.find_nodes()`，过滤 `ACTIVE_STATUSES`，重新计算标题×2+正文分 |
| `build_messages(query, with_history, extra_instruction)` | 只读 | 构造 system + history + `<memory_data>` 数据块 + 用户问题；`_sanitize_memory_text` 防止标签逃逸 |
| `answer(query, max_new_tokens, temperature)` | **写 event** | 调 `build_messages` → `adapter.generate` → 把 user/assistant 写入内存 history → `_log("ASSISTANT_ANSWER", ...)` 写 `knowledge_events` |
| `propose_fact(...)` | **写入** | `StructureManager.propose_structure(CREATE_NODE)` → 立即 `apply_structure(pid)`；校验通过即 `VALIDATED`，没有独立人工批准步骤 |
| `record_user_statement(...)` | **写入** | 直接写入一条 USER_STATEMENT evidence |
| `_log(...)` | **写入** | 写 `KnowledgeEvent(target_type="conversation", target_id="cli-session")` |
| `tools`（`ToolRegistry`） | 混合 | `search_memory`/`list_nodes` 只读；`deprecate_node` HIGH 风险写知识并直接调 `NodeManager.deprecate` |

**可复用**：
- `build_messages` 的物理隔离（system 不含检索内容，记忆放 user 数据块）与防记忆逃逸转义；
- `AnswerResult` / `RetrievedNode` 的基本骨架；
- `ModelAdapter` / `EchoAdapter` 接口与“不换上层、只换 Adapter”的抽象；
- `ToolRisk` + 一次性参数绑定审批机制（`assistant/tools.py:60-95`）；
- `history` 截断与会话管理可保留为 Assistant 自身状态，不属于记忆库。

**重复/问题**：
1. `ACTIVE_STATUSES` 重复定义（`assistant/runtime.py:22-23`）；
2. `retrieve` 是第二套检索实现：不调用 `MemoryReader.lookup`，不返回证据/冲突/历史，且评分实现与 `MemoryReader` 是复制关系；
3. `AnswerResult` 只有 `text/model_id/used_nodes/latency_ms/messages`，**没有** `status`、`citations`、`conflicts`、`node version`、`decision`、`audit_id`；
4. `build_messages` 的 memory block 只有 `node.id/node_type/title/content`，不提供状态、版本、证据或冲突；生成模型可能把 `CANDIDATE`/历史信息误当已准入事实（虽然 retrieve 已过滤，但 downstream 没有结构化保证）；
5. `answer` 没有任何证据约束决策层：Adapter 输出直接成为 `AnswerResult.text`，且 `answer` 会写真实库 `knowledge_events`，在只读真实库场景会制造写入；`target_id="cli-session"` 还丢了具体会话标识；
6. `propose_fact` 立即 apply，没有独立“待批准”停留；`record_user_statement`、`deprecate_node` 也都是当前运行时可直接调用的写口；
7. `retrieve` 和 `MemoryReader.lookup` 对 `include_history` 的行为不同（Runtime 只查准入节点，MemoryReader 可查非准入历史视图），M6-A 要明确“事实回答读”与“历史/审计读”的区分。

### 3.5 关系与验证治理（可复用语义）

**文件**：`cognitive/node_manager.py`、`cognitive/relation_manager.py`、`cognitive/structure_manager.py`

- `NodeManager.validate`：校验通过时 `CANDIDATE/REVISED → VALIDATED`；失败时已准入节点降级回 `CANDIDATE`（`:74-89`）。
- `NodeManager.revise`：版本 +1，状态置 `REVISED`，保存旧快照并重新校验（`:114-149`）。
- `NodeManager.deprecate`：软删除，保留修订快照（`:151-159`）。
- `RelationManager.find_conflicts`：只返回 ACTIVE `CONTRADICTS`（`:130-134`）。
- `StructureManager.propose_structure / validate_proposal / apply_structure`：当前唯一“提议 → 校验 → 应用”入口；但 `apply_structure` 在 `CREATE_NODE` 通过校验后直接落成 `VALIDATED`，没有独立的“批准”状态/人审步骤。

**M6-A 复用策略**：
- 校验规则、关系挂起/恢复、修订快照属于已稳定 M1 语义，**不改**；
- `StructureManager` 作为未来写路径底层可以复用；
- M6-A 不为写路径接业务 UI；只定义 `KnowledgeWritePort` 边界，明确“验证通过 ≠ 人工批准”，把审批状态留给 M6-B/C 治理层设计。

### 3.6 模型 Adapter

**文件**：`model/adapter.py`

- `ModelAdapter` 抽象：`load/unload/generate/describe`；`EchoAdapter` 为无模型垫片；`HuggingFaceAdapter`/`LlamaCppAdapter` 仅接口存在，`OntoMeshAdapter` 明确 `NotImplementedError`（M5 GPU 阶段）。
- M6 规则：**只允许 `EchoAdapter` 或模拟适配器**；不下载/加载 Qwen，不要求 GPU，不启动 Teacher，不启动参数训练。

### 3.7 审计事件接口盘点

| 审计来源 | 存储 | 写入接口 | 读取接口 | 状态/问题 |
|---|---|---|---|---|
| 知识/节点/关系事件 | SQLite `knowledge_events` | `Repository.add_event(KnowledgeEvent)`；`NodeManager._event`、`RelationManager._event` | `Repository.list_events(target_id=None)` | 统一表存在，但无 `event_type/actor/time` 过滤；助手事件硬编码 `conversation/cli-session` |
| 修订快照 | `knowledge_node_revisions` | `Repository.apply_node_change` / `add_revision`；`NodeManager.revise` | `Repository.list_revisions(node_id)` | 不是通用事件表；对 M6-B/C 历史版本查询很重要 |
| 校验记录 | `validation_records` | `Repository.save_validation` | `Repository.list_validations(target_id)` | 记录的是一次校验报告，不是行为审计流 |
| 工具调用审计 | 内存 `ToolRegistry.audit_log` | `ToolRegistry.issue_approval/_consume_approval/invoke` | 直接读 `audit_log` | **不持久化**，重启丢失；与 KnowledgeEvent 无统一 ID/关联；M6-A 必须设计可注入持久 AuditSink，不能直接依赖它做审计闭环 |
| 助手回答事件 | `knowledge_events` | `AssistantRuntime._log` | `Repository.list_events` | `answer()` 才写；`MemoryReader.answer/lookup` 不写；只记 used_node_ids，不记证据/决策/冲突/拒答原因 |
| M4 学习任务事件 | `learning_task_events` | `TaskStore._event` | `TaskStore.events` / `AutonomyScheduler.events` | 独立表；M6-C 若接入缺口提议可复用，但不在 M6-A 强制统一表 |
| M4 训练任务事件 | `training_job_events` | `TrainingJobQueue._event` | `TrainingJobQueue.events` | 独立表 |
| 模型版本事件 | `model_version_events` | `ModelRegistry._event` | `ModelRegistry.events` | 独立表 |
| Teacher 审核事件 | `teacher_review_events` | `TeacherReviewStore._event` | `TeacherReviewStore.events` | 独立表；M6 不启动 Teacher |

**审计层结论**：
- 当前不存在统一 `AuditEvent` schema、统一查询接口或跨域 correlation id；
- `KnowledgeEvent` 是最接近 M6-B/C 所需的主事件载体，但不足以单独支撑工具调用与只读会话审计；
- M6-A 建议先定义**读模型 `AuditEventView` 与只读 `AuditQuery`**，通过适配器读取现有 `knowledge_events` / revisions / validation / 域事件表；**不急于新增数据库表**。写路径以后由 `AuditSink` 统一，`ToolRegistry.audit_log` 作为内存兼容实现保留，但真实研究库只读会话不得写库。

---

## 4. 重复与冲突点矩阵

| 重复/缺口 | 现状 | 风险 | M6-A 决策 |
|---|---|---|---|
| 已准入状态集合 | `core/types.py:55`、`assistant/runtime.py:22`、`cognitive/memory_reader.py:16`、`memory/repository.py:142`、`cognitive/relation_manager.py:49` | 改一处漏一处，CANDIDATE/REVISED 误入回答 | **唯一源**：`core.types.ADMITTED_STATUSES`（或统一 policy helper）；其余全部引用，不再复制局部集合 |
| 检索与分词 | `assistant/runtime.py:36-59,103-121`；`cognitive/memory_reader.py:67-86` | 两套评分/token 过滤/默认 top_k 漂移；认知层反向依赖 assistant | 抽出 `MemoryReadPort` / `MemoryQueryService` 单次实现；tokenizer 移到共享基础层（建议 `cognitive/retrieval.py` 或 `core/text.py`，本轮仅设计不创建） |
| 证据视图 | `MemoryReader._evidence`（`:24-33`）；Runtime 没有证据字段 | 回答无法强制引用完整证据 | 统一 `EvidenceRef` 结构，`MemoryHit.evidence` 必填（含 `missing` 标记）；Runtime/Reader 只读该结构 |
| 冲突检测 | `MemoryReader._conflicts`（`:35-47`）；`RelationManager.find_conflicts`（`:130-134`）；`MemoryReader.answer` 第 100–104 行无效循环 | 冲突展示漏检、两个答案路径行为不同 | 统一 `ConflictQuery`（以 ACTIVE CONTRADICTS 为唯一规则；文档注明 V0.1 不做语义裁决）；`MemoryQueryResult.conflicts` 输出结构化双方与关系证据 |
| 版本/状态表达 | Runtime `RetrievedNode.brief()` 只含 id/type/title/content；MemoryReader `node_view` 含 status/version/admitted/evidence/conflicts | 生成模型看不到版本/准入边界，旧版本可能覆盖当前 | 统一 `MemoryHit` 必含 `status/version/lineage_id/admitted/evidence/conflicts`；回答层只允许 `admitted=true` 且 `evidence` 完整的 hit 作为事实依据 |
| 写入口 | `MemoryReader.record_revision` 直接 `NodeManager.revise`；`AssistantRuntime.propose_fact` 校验后立即 apply；`ToolRegistry deprecate_node` 直接 `NodeManager.deprecate` | “提议→验证→人工批准”未统一，模型/助手可间接写入 | 与读端口分离的 `KnowledgeWritePort`；M6-A 只定义协议与门禁，不实现；读模式 Runtime 不注册写工具 |
| 只读保护 | `scripts/memory_reader_cli.py:27-33` 临时 `_ReadOnlyMem` shim；`OntoMeshMemory` 默认 `init_schema=True`、读写连接；Runtime 默认写 `knowledge_events` | 误用真实库会写事件或建表；只靠约定容易失守 | 统一 `open_memory_readonly(db_path)` 工厂（设计）；`Config`/Runtime 显式 `readonly`；只读上下文禁用写方法、`init_schema=False`、`reset` 不可见；测试先验/后验 SHA256 |
| 审计 | `ToolRegistry.audit_log` 内存；`KnowledgeEvent` / 各域事件表分散；MemoryReader 查询无审计 | 无法还原“检索→证据→决策→回答/拒答”闭环 | M6-A 定义 `AuditEventView` / `AuditQuery` 与 `AuditSink` 边界；M6-B 决策层记录 `decision/status/citations/conflicts/gap`；只读会话可使用内存/临时审计 sink，绝不写真实库 |
| 缺口提议 | `AssistantRuntime.propose_fact` 可手动调用；`learning/autonomy.py:23` `GapDetector` 独立 | 回答层发现知识缺失时没有标准化 candidate 输出 | M6-A 结果契约预留 `missing_knowledge` / `proposed_candidate` 字段，只返回“候选提议建议”，不自动落库；M6-C 再接提议生命周期 |

---

## 5. 必须保持的工程边界（M6-A 设计约束）

| 对象 | 规则 | 设计落点 |
|---|---|---|
| 真实研究库 `data/ontomesh_evo.db` | 只读，运行前后核对 SHA256；不得 `init_schema`、不得写事件、不得写知识 | `MemoryReadPort` 用 `Database(readonly=True)` 打开；禁止暴露 `Database.reset/init_schema`；测试强制 hash |
| 测试数据库 | 独立临时库（M6-A 不建，M6-C 使用） | 不拿真实库做生命周期测试；不把演示写入混入真实库 |
| 模型 | 继续用 `EchoAdapter` 或模拟适配器 | 不加载 Qwen / 不启动 GPU / 不启动 Teacher / 不启动参数训练 |
| 知识写入 | 必须经过提议 → 验证 → 人工批准；M6-A 不实现写路径 | `KnowledgeWritePort` 与 `MemoryReadPort` 物理分离；`AssistantRuntime` 读模式不注册写工具 |
| 模型生成内容 | 不能自动成为可信知识 | `MemoryQueryResult` 与 `AnswerResult` 中把 `model_text` 和 `memory_facts` 分开；M6-B 决策层未授权前不把模型文本写回知识库 |
| 版本管理 | 保留历史版本，不覆盖基础记录；旧版本不覆盖当前有效版本 | `MemoryHit.version/lineage_id` 必须进入统一结果；`revision_history` 独立查询 |
| M1–M5 冻结语义 | 不改状态机、准入阈值、修订快照、关系挂起/恢复、验证规则 | 新端口只做适配/编排；`MemoryReader`/`AssistantRuntime` 旧公开方法保留兼容壳 |
| 本轮范围 | 不写 M6 代码、不新增表、不修改测试、不改 schema | 仅有设计评审文档 |

---

## 6. M6-A 目标接口设计（仅契约，不落地代码）

### 6.1 依赖方向

建议未来代码依赖方向（本轮不创建）：

```
api/cli.py
  └─ assistant/runtime.py (Assistant Runtime)
        ├─ cognitive/memory_port.py (MemoryReadPort / 统一读模型)
        │      └─ memory/database.py + memory/repository.py (readonly)
        ├─ model/adapter.py (EchoAdapter)
        └─ audit/audit_port.py (AuditSink / AuditQuery；只读会话不写真实库)

cognitive/memory_reader.py (兼容层)
  └─ cognitive/memory_port.py

cognitive/node_manager.py / relation_manager.py / structure_manager.py (未来写路径复用)
  └─ KnowledgeWritePort（仅边界，不与读端口混用）
```

核心原则：**读端口只有读方法**；`MemoryReader` 和 `AssistantRuntime` 不再各自检索/过滤/拼 evidence/拼 conflicts。

### 6.2 统一数据契约

#### `MemoryQueryRequest`

| 字段 | 类型 | 约束 |
|---|---|---|
| `query` | `str` | 必填；为空返回 `unknown`/无命中，不进入模型 |
| `top_k` | `int` | 默认统一值（建议 3；Runtime 可显式传 5）；`>=1` |
| `include_history` | `bool` | 默认 `False`；`True` 仅用于历史/审计查询，不用于当前事实回答 |
| `include_inactive` | `bool` | 默认 `False`；与 `include_history` 分离，避免把“查历史”等同于“把旧版本当当前事实” |

#### `EvidenceRef`

| 字段 | 说明 |
|---|---|
| `evidence_id` | 对应 `evidence.id` |
| `source_type` / `source_ref` / `excerpt` / `license` / `content_hash` | 来自 `Evidence` 记录 |
| `missing` | 证据 id 被节点引用但 evidence 表中不存在时为 `True` |
| `status` | `AVAILABLE` / `MISSING`（M6-A 不编造“证据已失效”的语义，失效由 `missing` 或后续证据治理状态表达） |

#### `ConflictRef`

| 字段 | 说明 |
|---|---|
| `relation_id` | ACTIVE `CONTRADICTS` 关系 id |
| `other_node_id` / `other_title` / `other_status` / `other_version` | 对端节点摘要 |
| `relation_evidence` | 关系 `evidence_ids` 解析出的 `EvidenceRef[]` |
| `other_evidence` | 可选：对端节点证据引用，用于冲突解释 |
| `active` | 固定为 `True`（只输出 ACTIVE CONTRADICTS；SUSPENDED/CANDIDATE/RETIRED 不进入当前冲突） |

#### `MemoryHit`

| 字段 | 说明 |
|---|---|
| `node_id` / `node_type` / `title` / `content` | 节点核心字段 |
| `status` / `version` / `lineage_id` | 准入状态、版本、修订链根 |
| `admitted` | `status in ADMITTED_STATUSES`（唯一源） |
| `score` | 统一检索分数 |
| `evidence` | `EvidenceRef[]`（含缺失标记） |
| `conflicts` | `ConflictRef[]` |
| `updated_at` | 可选：时间排序/解释用 |

#### `MemoryQueryResult`

| 字段 | 说明 |
|---|---|
| `query` | 原始查询 |
| `hits` | `MemoryHit[]`，按统一分数 `(-score, node_id)` 排序 |
| `status` | `answered / conflict / insufficient_evidence / inactive_only / unknown`（沿用 `MemoryReader` 五态，不另造一套） |
| `decision_reason` | 机器可读原因（如 `no_admitted_hit`、`active_conflict`、`missing_evidence`、`history_only`） |
| `evidence_complete` | 当前候选是否具备完整证据 |
| `conflicts` | 与主命中相关的结构化冲突列表 |
| `snapshot_id` / `as_of` | 可选：查询时数据库/事务快照标识，M6-C 审计关联用 |

**约定**：
- `MemoryQueryResult` 只返回“检索+事实状态判断”，不返回模型生成文本；
- `hits` 中非准入历史节点只在 `include_history=True` 的查询出现，并带 `admitted=False`，不得进入 `answered` 事实断言；
- `status=answered` 的必要条件：至少一条 `admitted=True` 的命中、证据列表非空且无 `missing`、无当前冲突；其他情况按五态之一返回；
- 缺口提示：`MemoryQueryResult` 预留 `gap_candidate`（或 `missing_knowledge`）字段，只描述“检索无命中/证据不足/待提议”，**不自动调用写入**。

### 6.3 `MemoryReadPort` 协议（建议名称，未实现）

| 方法 | 返回 | 说明 |
|---|---|---|
| `lookup(request: MemoryQueryRequest) -> MemoryQueryResult` | 统一读模型 | 单一检索实现；双调用方共用 |
| `get_node(node_id, include_history=False) -> MemoryHit` | 单节点统一视图 | 替换 `MemoryReader.node_view` 的重复拼装 |
| `revision_history(node_id) -> RevisionHistory` | 节点视图 + revisions + lineage | 保留旧版本可追溯 |
| `find_conflicts(node_id) -> list[ConflictRef]` | 结构化冲突 | 复用 `RelationManager.find_conflicts` 规则 |
| `get_evidence(evidence_ids) -> list[EvidenceRef]` | 证据解析 | 统一 `missing` 表达 |
| `snapshot_fingerprint() -> str` | 可选只读校验 | 只用于审计/测试核对，不写库 |

### 6.4 `AssistantRuntime` 目标接口调整（设计）

**保留**：
- `build_messages` 的隔离策略与转义策略；
- `ModelAdapter` / `EchoAdapter` 调用协议；
- `history` 会话状态、`ToolRegistry` 授权模型。

**调整（未来实现时）**：
- `AssistantRuntime.__init__(memory_read: MemoryReadPort, adapter, ...)`，不再直接依赖 `OntoMeshMemory` 的具体 `.repo`；
- `answer` 拆成两段（M6-B 实现决策层，M6-A 先定接口）：
  1. `query_result = memory_read.lookup(...)`；
  2. `decision = AnswerDecisionLayer.decide(query_result)`（M6-B 落地；M6-A 先冻结结果字段）；
  3. 仅 `status=answered` 才允许调用 Adapter 生成；`conflict` 必须返回显式冲突结果且不调用模型自行裁决；`unknown/inactive_only/insufficient_evidence` 返回确定性拒答模板；
- `AnswerResult` 建议字段：
  - `status`（五态）、`answer_text`、`decision_reason`
  - `used_hits: MemoryHit[]`（含版本/证据/冲突）
  - `citations: EvidenceRef[]`
  - `conflicts: ConflictRef[]`
  - `model_id` / `adapter_id`
  - `messages`（发送给 Adapter 的最终 messages）
  - `audit_id`（本次检索/决策/回答在审计 sink 中的关联 id）
  - `readonly: bool`
- 读模式 Runtime **不注册** `deprecate_node`、`remember`、`evidence`、`ingest` 等写工具；`search_memory`/`list_nodes` 等只读工具保留；写模式工具留给独立的写运行时/审批入口。

### 6.5 `AuditPort` 设计

**M6-A 只定接口，不改表**：

- `AuditSink.record(event: AuditEventView) -> str`：写入统一审计视图；实现可以是：
  - 写运行时：包装 `Repository.add_event(KnowledgeEvent(...))`，保持现有表；
  - 只读真实库会话：内存 list 或临时审计库；**绝不能**打开真实库写连接；
- `AuditQuery.list_events(filter: AuditFilter) -> list[AuditEventView]`：从现有 `knowledge_events`、revisions、validation_records 适配读取；对不同域事件表可通过 adapter 扩展，不强行合并物理表；
- 统一 `AuditEventView` 建议字段：
  - `event_id`、`event_type`、`actor`、`target_type`、`target_id`
  - `created_at`
  - `correlation_id`（一次 assistant turn/request 的关联 id）
  - `payload`（包含 `query`、`decision_status`、`used_node_ids`、`evidence_ids`、`conflict_ids`、`model_id`、`readonly`）
- M6-B 需要审计的最小行为：`MEMORY_QUERY`、`ANSWER_DECISION`、`ASSISTANT_ANSWER`、`ANSWER_REFUSED`、`CONFLICT_SHOWN`、`INSUFFICIENT_EVIDENCE`、`TOOL_APPROVAL_REQUESTED`、`TOOL_INVOKED`、`TOOL_REJECTED`、`KNOWLEDGE_PROPOSED`。
- 现有 `ToolRegistry.audit_log` 保留兼容，但 M6-A 实现阶段应通过可选注入的 `AuditSink` 把工具审计同步到统一审计（未来工作，不在本轮）。

### 6.6 `KnowledgeWritePort` 边界（M6-A 只定义，不实现）

- 读端口不暴露任何写方法；
- 写端口协议边界：
  - `propose(kind, payload, proposed_by, evidence_ids) -> proposal_id`
  - `validate(proposal_id) -> ValidationReport`
  - `approve(proposal_id, actor, note) -> approval_id`（必须独立人工批准步骤）
  - `apply(proposal_id, approval_id) -> ApplyResult`
- 与现有 `StructureManager` 的关系：`propose/validate/apply` 可复用，但必须补上独立批准状态；`StructureManager.apply_structure` 的“验证通过即应用”在 M6 写路径中不得直接暴露给模型/助手自动调用；
- `MemoryReader.record_revision` 可保留为 M1 冻结演示兼容方法，但 M6 读模式 Runtime 不暴露它；后续若迁移，应经由写端口重新校验、重新准入、保留修订快照与证据。

---

## 7. 兼容与迁移策略（不推翻 M1–M5）

1. **先读后写**：M6-A 只统一读端口、结果结构和只读边界；不接写端口实现、不改 schema、不改 `NodeManager` 状态机。
2. **保留旧公开 API**：
   - `MemoryReader.answer/lookup/node_view/revision_history` 保留旧返回字段，内部委托 `MemoryReadPort`；新增字段只附加不删除；
   - `AssistantRuntime.build_messages/retrieve/answer` 保留签名和消息格式；内部改为消费 `MemoryQueryResult`，UI/测试不破裂；
   - `scripts/memory_reader_cli.py` 与 `api/cli.py` 继续可用，但后者只读模式需显式 `--readonly`/只读工厂（未来实现）。
3. **单一事实标准**：
   - `ADMITTED_STATUSES` 只从 `core.types` 引用；
   - `tokenize` 与评分公式迁到共享读服务；旧 `assistant.runtime.tokenize` 可保留 re-export 兼容测试；
   - 冲突检测唯一入口是 `MemoryReadPort.find_conflicts`（底层委托 `RelationManager.find_conflicts` 或同一实现）。
4. **现有测试兼容**：M1–M5 的 193 项测试全部保持通过；新增 M6-A 测试只针对读端口契约、只读保护和兼容层，不修改历史实验测试。
5. **真实库只读先验收**：M6-A 一落地就必须先通过真实库只读查询与 SHA256 不变检查，再谈 M6-B 决策层。

---

## 8. M6-A 验收检查点（设计目标，尚未执行）

这些是后续实现阶段的验收条目；本轮不写代码、不声称已通过：

| 检查点 | 验收条件 |
|---|---|
| 单一准入状态源 | 仓库中只有一处 `ADMITTED_STATUSES` 定义；`MemoryReader`、`AssistantRuntime`、`MemoryReadPort` 均引用同一源 |
| 单一读路径 | `MemoryReader.lookup` 与 `AssistantRuntime.retrieve` 最终调用同一 `MemoryReadPort`；不存在两套独立检索/冲突/证据拼装逻辑 |
| 结果结构统一 | 两模块均返回 `MemoryQueryResult`/`MemoryHit`/`EvidenceRef`/`ConflictRef`；`AssistantRuntime` 不再直接返回裸 `RetrievedNode.brief` 作为唯一记忆视图 |
| 证据完整率 | `status=answered` 的结果 `evidence_complete=true`、`citations` 非空、无 `missing=true`；`insufficient_evidence` 不调用生成模型 |
| 冲突不裁决 | 存在 ACTIVE CONTRADICTS 时返回 `conflict`，双方节点/版本/状态/关系证据完整，不生成单一裁决答案 |
| 非准入隔离 | `CANDIDATE/REVISED/DEPRECATED` 不出现在 `answered` 的 `used_hits`；历史查询只返回 `admitted=false` 明确标记 |
| 真实库只读 | 真实库只读打开；查询前后 SHA256 不变；不执行 `init_schema`；只读 Runtime 不注册写工具；只读回答审计不写真实库 |
| 工具权限 | 读模式仅 LOW 只读工具；HIGH 写工具需独立授权且不在读运行时注册；一次性令牌参数绑定规则保持 |
| 版本追溯 | 修订后旧版本仍通过 `revision_history` 可查；当前回答只引用当前准入版本，旧版本不覆盖当前有效版本 |
| 兼容性 | 旧 `MemoryReader` / `AssistantRuntime` 调用与 193 项测试全部保持通过；新增测试通过 |

---

## 9. 本轮未做与下一步等待点

- 本轮**没有写任何 M6-A 代码、没有新增 schema、没有创建临时数据库、没有修改测试**。
- 下一步等待确认后再进入 M6-A 实现：先落地 `MemoryReadPort`/统一结果结构与 `MemoryReader`/`AssistantRuntime` 适配，再验证只读真实库；M6-B 证据约束回答、M6-C 生命周期端到端、M6-D 助手能力基线均尚未启动。
- 待确认的设计决策：
  1. 统一审计的物理落点：M6-A 先做读模型适配、不新增表（本设计推荐），还是后续新增统一 `audit_events` 表；
  2. `MemoryReader.record_revision` 的兼容保留方式：保留为旧 demo 入口还是完全降级到 `KnowledgeWritePort`；
  3. `AssistantRuntime.propose_fact` 是否立即禁止自动 apply，改为只产生待人工批准的 proposal（涉及现有测试与兼容）。
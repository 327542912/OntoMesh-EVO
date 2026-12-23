# D3_BATCH2_DESIGN_v0.2

## M6-D3 第二批（B 会话持久化 / C 个人任务）设计修订 v0.2

日期：2026-12-23  
状态：**设计修订稿，等待设计终审；未批准 B/C 实现，未批准 schema v10/v11 迁移；未改代码/测试/schema/真实库**。  
依据：用户评审结论 —— D3 第二批设计 v0.1 有条件通过，批准进入 v0.2 设计修订；暂不批准实现与 schema 迁移；建议先 B 后 C；B/C 分拆迁移；真实研究库保持只读。

> 保留历史：`M6-D3_第二批_会话持久化与个人任务设计_v0.1.md` 保留为 v0.1 评审稿；本文件为唯一后续设计修订依据，文件名为用户指定的 `D3_BATCH2_DESIGN_v0.2.md`。  
> 当前基线：D3 第一批 A1/A2/E1/E2/F1/F2 已冻结；F2 专项 16 passed in 1.32s、全量 422 passed in 80.95s；真实研究库 SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`、`schema_version=7`、events=84、proposals=0、nodes=42；未迁移、未写入。  
> 本轮只修订设计，不创建 `cognitive/`/`tests/` 文件、不修改 `memory/database.py`、不执行任何迁移。

---

## 1. 范围、拆分与实施门禁

### 1.1 两个独立子模块

| 子模块 | 设计与后续实现范围 | 独立验收 |
|---|---|---|
| **B：会话持久化** | schema v10：`assistant_sessions`/`assistant_turns`；`SessionStore`；`AssistantRuntime` 可选持久化接入；历史恢复投影、标签隔离、损坏降级；B1–B12 | B 设计冻结、B1–B12 契约审查、B 临时库迁移、B 实现验收 |
| **C：个人任务** | schema v11：`personal_tasks`/`personal_task_events`；`PersonalTaskStore`；四态状态机、owner 隔离、乐观版本、幂等；独立只读 `PersonalTaskEventQuery`；C1–C12 | C 设计冻结、C1–C12 契约审查、C 临时库迁移、C 实现验收 |

### 1.2 分拆迁移定稿（采纳用户建议）

- **schema v10：仅 B**，仅创建 `assistant_sessions`、`assistant_turns` 及其索引、部分唯一索引、不可变/禁删触发器；不得创建 C 的表。
- **schema v11：仅 C**，仅创建 `personal_tasks`、`personal_task_events` 及其索引、部分唯一/唯一约束、不可变/禁删触发器；不得修改 B 的表结构或历史 B 数据。
- B、C 没有必须同时建表的业务依赖；B 的迁移/验收失败不得阻塞 C 的独立设计，C 的迁移/验收失败也不得反向修改 B。
- 每个迁移必须先在**临时库**验证：
  - v9→v10：只新增 B 表/约束，既有 knowledge/learning/A4 等全部数据行与既有表定义不变；失败时事务回滚，`user_version` 保持 9 且不留下半套 B 表；
  - v10→v11：只新增 C 表/约束，B 表/既有数据不变；失败回滚，`user_version` 保持 10 且不留下半套 C 表；
  - 不允许借迁移修改历史业务数据、重写事件、补造行或修改旧表列语义。
- **真实研究库继续只读**：当前 `schema_version=7` 不迁移；任何实现/测试不得把 v10/v11 迁移应用到 `data/ontomesh_evo.db`；真实库只做 `mode=ro` 核验。
- 迁移实现（待后续批准）：`SCHEMA_VERSION` 按阶段分别升为 10（仅 B 实现阶段）与 11（仅 C 实现阶段），不提前一次性创建四张表；`Database.init_schema`/迁移逻辑需保证部分迁移失败不留半套 schema。

### 1.3 实施顺序与独立变更范围（定稿）

按用户要求严格顺序推进，不合并为一个大实现任务：

1. **B 设计修订与冻结**（基于本 v0.2 的 B 部分做 B 设计终审/冻结）；
2. **B1–B12 契约测试审查**；
3. **B 实现**（仅 schema v10、仅 B 代码/测试、临时库迁移）；
4. **B 独立验收与冻结**；
5. **C 设计修订与冻结**（基于本 v0.2 的 C 部分做 C 设计终审/冻结）；
6. **C1–C12 契约测试审查**；
7. **C 实现**（仅 schema v11、仅 C 代码/测试、临时库迁移）；
8. **C 独立验收与冻结**。

每阶段提交独立变更范围、测试报告与验收结论；B 冻结前不写 C 业务代码，C 实现不得修改 B 冻结实现。当前 v0.2 仅做设计终审，不启动上述实现步骤。

### 1.4 通用设计原则

1. 写操作使用 D3 第一批已冻结的 `WriteUnit`/单连接 `BEGIN IMMEDIATE` 事务；不新增嵌套事务或自行开连接写路径；失败整体回滚。
2. 时间统一 UTC ISO-8601，禁止 naive 时间；规范 JSON 使用 UTF-8、键排序、无多余空白、显式 null、拒绝 `NaN/Infinity`；哈希只用于内容一致性/幂等指纹，不冒充来源认证。
3. 不修改 D3 第一批/F1/F2 已冻结文件、A4 v1 契约、M4 学习任务表/Store/调度器。
4. B 会话历史不是证据；C 个人任务不是知识节点/证据；C 与 `learning_tasks`/`learning_task_events`/`autonomy_cli` 完全隔离。
5. 不自动生成摘要、不自动修复/重建损坏历史或事件、不自动执行任务/工具/恢复操作。
6. 不使用真实研究库做迁移或写入测试；所有新表测试使用独立临时库。

---

## 2. D3-B：会话持久化设计修订

### 2.1 B 数据模型（schema v10 仅 B）

#### `assistant_sessions`

| 字段 | 约束/说明 |
|---|---|
| `id` | TEXT PRIMARY KEY，`sess_<opaque>`；不使用可猜测用户信息；legacy `cli-session` 仅用于旧 Runtime 兼容 |
| `owner_id` | TEXT NOT NULL，非空；所有读取/写入必须匹配 owner |
| `title` | TEXT NOT NULL DEFAULT ''，去首尾后长度上限 200 |
| `status` | TEXT NOT NULL CHECK `ACTIVE`/`ARCHIVED`，默认 `ACTIVE` |
| `created_at` | TEXT NOT NULL，UTC ISO-8601 |
| `updated_at` | TEXT NOT NULL，UTC ISO-8601；仅成功提交 turn 时更新 |
| `last_turn_index` | INTEGER NOT NULL DEFAULT 0，CHECK >= 0；仅在追加 turn 的同一写事务内递增 |

约束：禁止 DELETE；`id`/`owner_id`/`created_at` 不可变；只允许合法写事务更新 `last_turn_index`、`updated_at`、`title`、`status`；`ACTIVE→ARCHIVED` 后不删除 turn，v0.1/v0.2 不提供硬删除/隐私删除；不提供自动重开归档。

#### `assistant_turns`

| 字段 | 约束/说明 |
|---|---|
| `id`（turn_id） | TEXT PRIMARY KEY，`turn_<opaque>`；对外字段名 `turn_id`，数据库主键列 `id`；每次 turn 唯一 |
| `session_id` | TEXT NOT NULL REFERENCES `assistant_sessions(id)` |
| `turn_index` | INTEGER NOT NULL CHECK >= 1；`UNIQUE(session_id, turn_index)` |
| `request_key` | TEXT NOT NULL；客户端请求幂等键（**必填**，持久化调用缺失或非法格式拒绝） |
| `request_hash` | TEXT NOT NULL；请求输入/配置规范指纹（不含模型生成回答） |
| `user_text` | TEXT NOT NULL；原始用户问题（不含当前记忆块） |
| `assistant_text` | TEXT NOT NULL；最终回答原文（展示原样；历史投影时转义标签） |
| `decision` | TEXT NOT NULL；`AnswerDecision` 五态之一 |
| `refusal_reason` | TEXT NOT NULL DEFAULT '' |
| `model_id` | TEXT NOT NULL DEFAULT '' |
| `adapter_id` | TEXT NOT NULL DEFAULT '' |
| `readonly` | INTEGER NOT NULL DEFAULT 0 CHECK 0/1 |
| `used_node_ids` / `evidence_ids` / `conflict_ids` | TEXT NOT NULL DEFAULT '[]'，JSON 数组；仅作追溯/展示快照 |
| `version_map` | TEXT NOT NULL DEFAULT '{}'，JSON 对象；当次版本映射 |
| `content_hash` | TEXT NOT NULL；turn 不可变字段规范哈希（见 B.4） |
| `created_at` | TEXT NOT NULL；UTC ISO-8601 |

约束/索引：
- `UNIQUE(session_id, turn_index)`；部分唯一 `(session_id, request_key) WHERE request_key <> ''`（因 `request_key` 必填非空，实际等价于必填唯一）；
- 索引 `(session_id, turn_index)`；
- `assistant_turns` 禁止 UPDATE/DELETE（触发器拒绝）；已提交 turn 不可改写；成功 turn 与 session 更新/`ASSISTANT_ANSWER` 同事务提交；
- **排序只依赖整数 `turn_index`**，不依赖时间戳或 `created_at` 字符串排序；历史加载和唯一约束都以 `turn_index` 为准。

### 2.2 B 请求幂等字段与作用域（定稿）

- 持久化入口 `append_turn(..., request_key)` **要求** `request_key` 为非空合法字符串：
  - 格式：8–128 个 ASCII 字符，首字符字母/数字，其余允许 `[A-Za-z0-9._:-]`；
  - 缺失、空串、纯空白、格式非法 → `TURN_VALIDATION_ERROR`，零写入；**禁止静默生成内部 key**（否则调用方无法可靠重试）；
  - 不持久化调用方无法复用的隐式随机键。
- 幂等作用域：`(session_id, request_key)` 唯一：
  - 同 session + 同 request_key + 同 `request_hash`：返回原有已提交轮次（`replayed=True`），不新增 turn、不更新 session、不写事件、不重复生成新的回答；
  - 同 session + 同 request_key + 不同 `request_hash`：拒绝，错误码 **`IDEMPOTENCY_KEY_CONFLICT`**（设计统一错误码；旧稿 `TURN_IDEMPOTENCY_CONFLICT` 以本码为准），零写入；
  - 不同 session 使用相同 request_key：允许，彼此隔离；不得跨 session 查重或返回其他 session 的 turn。
- `request_hash` 覆盖会影响回答请求语义的输入和必要配置版本：
  - 包含：`session_id`、`owner_id`、`query`/`user_text`、`readonly`、`history_turns`、`runtime_contract_version`、`decision_policy_version`（以及显式冻结的其他请求选项版本，若有）；
  - **不包含**：模型生成的 `assistant_text`、模型输出/证据检索结果/动态 memory 块/时间戳/turn_index；
  - 规范 JSON 后 SHA-256 十六进制，前缀/编码规则在实现时固定并纳入 B 契约测试。
- **模型调用恰好一次边界**：数据库幂等只保证已提交的 turn、session 更新和 `ASSISTANT_ANSWER` 事件不会重复；**不等于模型推理恰好执行一次**。若模型生成后、数据库事务提交前进程崩溃，重试可能再次调用模型；实现/文档不得承诺模型只调用一次。Runtime 可在模型调用前按 `(session_id, owner_id, request_key)` 预查已有同 hash turn，命中则直接返回既有轮次且不调用模型；并发竞争时由数据库唯一约束兜底，仅一个 turn/事件提交，失败方返回既有结果或冲突，不产生重复持久化。

### 2.3 B 会话归属与访问边界

- 所有 SessionStore 读取/写入的 SQL 查询条件必须同时带 `session_id + owner_id`（读取用 `WHERE id=? AND owner_id=?`；更新/归档同样带 owner 条件）；
- 业务校验在事务内再次核对 session 的 `owner_id` 与请求 owner 一致；不得仅凭 `session_id` 读取或写入；
- 跨 owner 的 `get_session`/`load_turns` 返回不可见（`None`/`SESSION_NOT_FOUND` 结果），不泄露 session 是否存在；跨 owner 的追加/归档/更新抛 `SESSION_NOT_FOUND`，零写入；
- turn 查询通过 session owner 校验后再读取 `assistant_turns`；禁止把跨 owner turn 混入历史或统计；
- 只读数据库连接（`Database(readonly=True)`）上禁止 create/append/archive，抛 `SESSION_READONLY`，不隐式建表、不自动降级为内存写。

### 2.4 B API 与结果模型

拟新增 `cognitive/session_store.py`（本阶段不创建）：

- `SessionStore(db: Database)`；
- `create_session(owner_id, title="") -> Session`；
- `get_session(session_id, owner_id) -> Session | None`；
- `list_sessions(owner_id, status=None) -> list[Session]`（稳定排序：`updated_at DESC, id ASC`）；
- `archive_session(session_id, owner_id, actor) -> Session`（`ACTIVE→ARCHIVED`；重复归档幂等、不产生额外副作用；不删除 turn）；
- `append_turn(session_id, owner_id, query, answer_result, *, expected_last_turn_index=None, request_key) -> TurnAppendResult`；
- `load_turns(session_id, owner_id, *, limit=None, before_turn_index=None) -> HistoryLoadResult`（只读语义；写连接上也不写库）。

结果/错误模型：
- `TurnAppendResult`：`turn: Turn`、`replayed: bool`、`turn_persisted: bool`、`persistence_error: str|None`、`request_key`、`request_hash`；
- `HistoryLoadResult`：`turns: tuple[Turn,...]`（仅完整已提交 turn，按 `turn_index` 升序）、`degraded: bool`、`degradation_reason: str`、`last_valid_turn_index: int|None`、`observed_max_turn_index: int|None`、`scanned_turn_count: int`、`invalid_turn_count: int`、`readonly: true`；
- 错误码：`SESSION_NOT_FOUND`、`SESSION_READONLY`、`SESSION_VALIDATION_ERROR`、`TURN_VALIDATION_ERROR`、`TURN_SEQUENCE_CONFLICT`、`IDEMPOTENCY_KEY_CONFLICT`、`TURN_PERSIST_FAILED`；
- 所有错误对象只含稳定错误码与必要摘要，不泄露其他 owner 的存在性。

### 2.5 B Turn 原子性、顺序与重放（B.3 定稿）

`append_turn` 在单个 `WriteUnit`（同库同 `conn`、`BEGIN IMMEDIATE`）执行：

1. 事务内按 `session_id + owner_id` 读取并锁定校验 session；不存在/owner 不匹配 → `SESSION_NOT_FOUND`，零写入；
2. 校验 `request_key` 格式；计算 `request_hash`；
3. 按 `(session_id, request_key)` 查既有 turn：
   - 存在且 `request_hash` 相同：返回既有 turn（`replayed=True`），不新增 turn、不更新 session、不写 `ASSISTANT_ANSWER`；不重复生成新回答（Runtime 优先在模型调用前预查）；
   - 存在且 `request_hash` 不同：抛 `IDEMPOTENCY_KEY_CONFLICT`，零写入；
4. 校验 `expected_last_turn_index`（若提供）必须等于当前 session `last_turn_index`；否则 `TURN_SEQUENCE_CONFLICT`，零写入；
5. 计算 `next_index = last_turn_index + 1`、稳定 `turn_id`、`content_hash`、UTC `created_at`；
6. 同一事务同一 `conn`：
   - `INSERT assistant_turns`；
   - `UPDATE assistant_sessions SET last_turn_index=?, updated_at=? WHERE id=? AND owner_id=?`，校验影响行数；
   - `INSERT knowledge_events`：`event_type='ASSISTANT_ANSWER'`，沿用既有列与 A4 可查询语义，`target_id=session_id`，payload 追加 `session_id`、`turn_index`、`turn_id`、`persisted=true`；不得改 A4 schema/DTO；
7. 校验所有写入生效、`conn.in_transaction` 为真后提交；任一步失败完整回滚：turn、session 更新、事件均无变化；
8. 返回 `turn_persisted=True`；若提交成功但响应丢失，调用方带同 request_key 重试命中既有 turn（不重复写入），或通过 `load_turns` 看到该完整 turn；
9. 不提供自行开连接写事件、跳过 session 更新、或部分写入的快捷路径。

### 2.6 B 历史恢复、完整轮次、角色边界与损坏降级（定稿）

- **存储顺序与投影顺序**：严格按整数 `turn_index` 排序；不得依赖时间戳排序（即使 `created_at` 异常或相同也保持 turn_index 顺序）。
- **仅完整已提交 turn 可进入历史投影**：只有 turn + session 更新 + `ASSISTANT_ANSWER` 在同一事务成功提交的 turn 才算完整；历史加载只返回完整字段可验证的已提交 turn；若发现缺行/孤立/半轮痕迹，不进入正常投影并标记 degraded，不推测缺失回答。
- **窗口**：固定 `system prompt` → 最近 `history_turns` 个完整历史对（`user_text`, `assistant_text`）→ 当前 user 消息（含本轮真实 memory_data 块）；只按完整 turn 从旧到新丢弃；`history_turns=6` 为最多 6 个完整 turn 对；若未来启用字符/Token 预算，按完整 turn 递减，预算 0 只保留当前问题；窗口截断只影响投影，不回写/不删除存储行。
- **角色边界**：
  - 历史消息只能以 `user` / `assistant` 角色注入；不得进入 `system`；
  - 当前用户消息与历史 user 文本、历史 assistant 文本、当前 memory_data 注入块保持明确角色边界；历史 user/assistant 文本不得伪装成 memory_data 或 system 指令；
  - 历史 `user_text`/`assistant_text` 进入模型前必须进行大小写不敏感的标签转义，至少覆盖 `<memory_data>`、`</memory_data>`（含大小写变体及带属性等价标签）以及伪造 system 标签；只有当前轮由检索器生成的真实 memory_data 块保持未转义；
  - system 消息不包含历史或记忆内容；不同 session 历史严格隔离，禁止注入其他 session。
- **无模型摘要、不擅自改写**：v0.2/v0.1 不生成、不存储模型摘要，不把历史回答改写为“事实摘要”；历史文本只读投影、标签转义，不修改数据库原文；不重建缺失回答、不补造 turn、不调用模型修复历史。
- **历史不是证据**：历史回答、引用、版本、旧值只作对话上下文，不写入/更新知识节点/证据，不替代当前 `MemoryQueryResult`，不绕过当前 `MemoryReadPort` 准入；当前回答引用/版本只来自当前检索结果。
- **损坏降级唯一策略（有效后缀）**：`load_turns` 从最新 turn 向前读取，按 `turn_index` 检查连续性、`content_hash`、JSON 字段合法性、必填字段、session/owner 一致性、decision 枚举等；遇到首个异常即停止向前扩展，只返回最近的连续有效后缀：
  - `degraded=true` 必须始终可观测，不能静默丢弃；同时给出 `degradation_reason`（`TURN_GAP` / `HASH_MISMATCH` / `INVALID_JSON` / `INVALID_FIELD` / `SESSION_MISSING` / `SESSION_OWNER_MISMATCH` / `TURN_INDEX_INCONSISTENT`）；
  - 返回 `last_valid_turn_index`、`observed_max_turn_index`、`scanned_turn_count`、`invalid_turn_count`；不伪造缺失轮次、不压缩成假对话、不修补原始行、不调用模型生成摘要；
  - 若最新 turn 即损坏，可返回空有效后缀但仍报告 degraded/原因与扫描诊断，不能冒充“无历史”或 CLEAN；
  - 降级只读计算，不写数据库、不自动修复；查询连接使用只读连接或只读语义，写连接上也不得因读取而写。

### 2.7 B `AssistantRuntime` 接入契约

- 旧构造 `AssistantRuntime(mem, adapter, ...)` 不强制 session store，继续保留进程内 `history` 与既有基线行为；旧字段/默认 `target_id="cli-session"` 兼容。
- 新增可选注入 `session_id`、`session_store`（`SessionPort`）；启用持久化时：
  - `build_messages()` 从 `session_store.load_turns()` 读取完整 turn 并按 B.6 投影，不再依赖内存 `history`；`HistoryLoadResult.degraded` 可观测地透出到结果/状态；
  - `answer()` 将检索/决策/模型生成放在事务之外；生成成功后调用 `append_turn` 单事务提交 turn + session 更新 + `ASSISTANT_ANSWER`；
  - 提交成功后才更新内存缓存；提交失败返回 `turn_persisted=False`、`persistence_error`（按现有结果结构返回生成结果），历史/事件/缓存均不新增，不自动重新调用模型；
  - `read_only=True` 时不创建/追加 session 或事件，只读加载已有 session（若不存在明确“只读无持久会话”，不隐式创建）；
  - `request_key` 由调用方提供；启用了 session store 的持久化路径缺少/非法 key 时按 B.2 拒绝（不是自动生成）。Runtime 可在模型调用前预查同 key/同 hash 的已提交 turn，命中返回既有结果（`replayed=True`、不再调用模型、不写事件）；未命中才调用模型，之后由 `append_turn` 原子提交。
- 新增字段只追加，不改变旧调用的返回值字段语义；模型调用次数不由数据库幂等保证（见 B.2）。

### 2.8 B 测试契约（B1–B12，完整定稿）

| ID | 场景 | 必须断言 |
|---|---|---|
| B1 | 会话创建/关闭重开与归属 | 新 Runtime 用同 `session_id+owner` 读取最近完整轮次；消息顺序 system→历史完整对→当前带记忆块 user；不同 session 互不串话；`session_id` 相同但不同 owner 不可见/不可读写 |
| B2 | Turn 顺序、唯一性与非法 key | 连续回答 `turn_index=1,2,...`；唯一约束生效；故意让 `created_at` 非单调仍按 `turn_index` 排序；模拟冲突/失败无重复 turn、无跳号遗留；缺失/空/格式非法 `request_key` 拒绝且零写入，不静默生成 key |
| B3 | 回答、session 与审计原子性 | 成功回答后同一事务新增 1 条 turn + 更新 session 行 + 1 条 `ASSISTANT_ANSWER`，`last_turn_index/updated_at` 同步；故障注入 turn INSERT/session UPDATE/event INSERT 任一步，三者全部回滚，无半轮进入历史 |
| B4 | 生成后持久化失败 | 返回 `turn_persisted=false` + 错误码；历史/事件/缓存无新增；不自动再次调用模型；后续轮次不包含该轮；不将失败伪装成已持久化 |
| B5 | 窗口截断与完整轮次 | `history_turns=1/2/6` 只注入最近完整轮次；旧 turn 留存数据库但不在请求消息中；不切半对；窗口截断不回写数据库、不删除行 |
| B6 | 角色边界与历史标签边界 | 上一轮 assistant/user 文本含 `<memory_data>`/大小写变体/伪造 system 指令；下一轮历史标签已转义，历史仅 user/assistant 角色，system 无记忆内容，只有当前轮真实 memory_data 块未转义 |
| B7 | 历史不构成证据 | 旧回答提到 v1/旧值、当前知识为 v2/拒答时，新回答只按当前 `MemoryQueryResult` 决策，不把历史当引用/证据；历史不写入知识/证据表 |
| B8 | 损坏与缺行降级（有效后缀） | 删除中间 turn、篡改 `content_hash`、非法 JSON、字段非法、session/owner 不一致时只返回最近连续有效后缀，`degraded=true` + 原因 + 诊断计数；不伪造/不修补缺失轮次，不抛未解释异常；读取零写入 |
| B9 | 只读与 owner 隔离 | 只读不创建/追加/归档 session 或事件；owner 不匹配读取不可见、写入零变化；所有 SQL 查询同时带 session_id+owner；真实库哈希不变 |
| B10 | 无摘要/不擅自改写边界 | v0.2 无自动摘要字段/调用；窗口截断/降级不生成“事实摘要”、不重建缺失回答、不修改原始历史文本行 |
| B11 | 会话并发、幂等与冲突 | 两连接同时向同 session 追加不同 request_key：仅一个成功、另一个冲突/重试错误，不重复 `turn_index`/事件；同 session+同 key+同 hash 重放返回原 turn、零新增事件/零新回答；同 session+同 key+不同 hash 返回 `IDEMPOTENCY_KEY_CONFLICT`；不同 session 同 key 允许且互不串 |
| B12 | 会话崩溃矩阵与模型边界 | 在 turn INSERT 后、session UPDATE 后、event INSERT 后、COMMIT 前后故障/模拟崩溃：提交前全回滚无半轮，提交后三者齐全；重试同 key 不重复持久化（模型可能再次生成，但不得产生第二 turn/事件）；恢复只读检查不补写 |

---

## 3. D3-C：个人任务设计修订

### 3.1 C 独立领域边界

- `personal_tasks` / `personal_task_events` 与 M4 `learning_tasks` / `learning_task_events` 完全分离：不共享表、ID、Store、状态机、事件流；不复用 `gap_type/task_type/fingerprint`；不让 `autonomy_cli.py` 调度个人任务。
- 个人任务不是知识节点/证据：任务标题/描述/截止时间/状态不得自动写入 `knowledge_nodes`/`evidence`；普通记忆检索不得返回任务；状态查询只经个人任务 API/独立事件查询。
- 与学习任务可显式以 ID 互相引用，但不共享存储/状态机/事件；C 实现不得修改 M4 表/Store/历史数据。
- A4 v1 不变：`AuditSource` 不新增 `personal_task`，`AuditQuery v1` 不返回任务事件，不修改 `AuditQueryAdapter`/`AuditSink`/DTO；任务事件只走独立 `PersonalTaskEventQuery`。未来统一查询需单独版本化评审。

### 3.2 C 数据模型（schema v11 仅 C）

#### `personal_tasks`

| 字段 | 约束/说明 |
|---|---|
| `id` | TEXT PRIMARY KEY，`pt_<opaque>` |
| `owner_id` | TEXT NOT NULL，非空；owner 隔离（DB 条件 + 业务校验） |
| `title` | TEXT NOT NULL，去首尾后 1–200 字符 |
| `description` | TEXT NOT NULL DEFAULT ''，长度上限 4000 |
| `status` | TEXT NOT NULL CHECK `OPEN`/`IN_PROGRESS`/`DONE`/`CANCELLED`，默认 `OPEN` |
| `priority` | INTEGER NOT NULL DEFAULT 50，CHECK 0–100；仅排序/展示，不代表执行授权 |
| `due_at` | TEXT NOT NULL DEFAULT ''；空串或带时区 UTC ISO-8601；禁止 naive 时间 |
| `created_at` / `updated_at` | TEXT NOT NULL，UTC ISO-8601 |
| `completed_at` / `cancelled_at` | TEXT NOT NULL DEFAULT ''；终态对应时间写入，未到终态为空串 |
| `version` | INTEGER NOT NULL DEFAULT 1，CHECK >=1；成功变更 +1，乐观并发 |
| `created_by` / `updated_by` | TEXT NOT NULL，非空 actor |
| `create_request_key` | TEXT NOT NULL DEFAULT ''；创建幂等键（可选但提供时必须合法） |
| `create_request_hash` | TEXT NOT NULL DEFAULT ''；创建输入规范哈希，用于同 key 不同输入冲突 |

约束/索引：
- 部分唯一 `(owner_id, create_request_key) WHERE create_request_key <> ''`（创建幂等范围）；
- 索引 `(owner_id, status, created_at, id)`、`(owner_id, created_at, id)`；
- 终态一致性：`DONE` 时 `completed_at` 非空且 `cancelled_at=''`；`CANCELLED` 时 `cancelled_at` 非空且 `completed_at=''`；非终态两者为空（应用约束+/或数据库约束）；
- 不提供硬删除（API 不暴露、DELETE 触发器拒绝或表保护）；终态不重开。

#### `personal_task_events`

| 字段 | 约束/说明 |
|---|---|
| `id` | INTEGER PRIMARY KEY AUTOINCREMENT；稳定排序 key |
| `owner_id` | TEXT NOT NULL；与任务 owner 一致，参与查询和唯一作用域（新增冗余用于 DB owner 隔离与唯一约束，写入时业务校验一致） |
| `task_id` | TEXT NOT NULL REFERENCES `personal_tasks(id)` |
| `event_type` | TEXT NOT NULL CHECK `TASK_CREATED`/`TASK_UPDATED`/`TASK_STATUS_CHANGED` |
| `actor` | TEXT NOT NULL，非空 |
| `from_status` | TEXT NOT NULL；`TASK_CREATED` 使用 `''`（规范占位） |
| `to_status` | TEXT NOT NULL |
| `changes` | TEXT NOT NULL；JSON：仅变更字段的规范 diff（旧/新值）；创建可为空 diff；不可解析视为损坏 |
| `reason` | TEXT NOT NULL DEFAULT '' |
| `task_version` | INTEGER NOT NULL；提交后任务 version |
| `request_key` | TEXT NOT NULL DEFAULT ''；写操作幂等键（可空，提供则唯一） |
| `request_hash` | TEXT NOT NULL DEFAULT ''；写请求规范指纹（无 key 时可为空） |
| `occurred_at` | TEXT NOT NULL，UTC ISO-8601 |
| `task_snapshot_hash` | TEXT NOT NULL；变更后任务关键字段规范哈希 |
| `event_hash` | TEXT NOT NULL；事件关键字段规范哈希（排除 event_hash） |

约束/索引：
- 部分唯一 `(owner_id, task_id, request_key) WHERE request_key <> ''`（更新/状态幂等范围，等价数据库层强制）；
- `UNIQUE(owner_id, task_id, task_version)` 保证每个任务版本至多一条事件；
- 索引 `(owner_id, task_id, id)` 支持 owner 隔离查询与顺序分页；
- 触发器禁止 UPDATE/DELETE 已追加事件；无硬删除任务；
- 事件 `owner_id` 必须等于关联任务 `owner_id`；不一致视为损坏/不一致，不修复。

### 3.3 C owner 隔离（数据库条件 + 业务校验）

必须同时满足两层：

1. **SQL 数据库条件**：
   - `personal_tasks` 的 `get`/`list`/`UPDATE` 均带 `owner_id = ?` 条件；`UPDATE` 同时带 `id + owner_id + version`；
   - `personal_task_events` 读写查询同时带 `owner_id = ? AND task_id = ?`；事件插入使用从已校验任务取得的 owner_id；
   - `PersonalTaskEventQuery` 先以 `owner_id + task_id` 校验任务归属；事件查询 SQL 必须带 `owner_id` 与 `task_id` 条件；
   - 所有唯一/查询索引以 `owner_id` 为前缀或与 owner 条件配合。
2. **业务校验**：
   - 写事务内读取任务核对 `owner_id` 与请求 owner 一致；不存在或跨 owner 统一按 `TASK_NOT_FOUND`/不可见处理，不泄露存在性；
   - 任务的事件 `owner_id` 与任务 `owner_id` 不一致、跨 owner 关联、查询参数 owner 为空/非法均显式拒绝或判损坏；
   - `personal_task_events` 不允许通过任何写 API 写入与任务 owner 不一致的 owner_id；测试用触发器/直接篡改验证查询能发现不一致而非返回正常事件。

### 3.4 C 状态转换矩阵（逐条明确）

状态：`OPEN`、`IN_PROGRESS`、`DONE`、`CANCELLED`。  
`change_task_status(...)` 只允许下列边；其余全部禁止（`TASK_INVALID_TRANSITION`，零写入、零事件）：

| from \ to | OPEN | IN_PROGRESS | DONE | CANCELLED |
|---|---|---|---|---|
| **OPEN** | 禁止 | 允许 | 允许 | 允许 |
| **IN_PROGRESS** | 禁止 | 禁止 | 允许 | 允许 |
| **DONE** | 禁止 | 禁止 | 禁止 | 禁止 |
| **CANCELLED** | 禁止 | 禁止 | 禁止 | 禁止 |

补充规则：
- `DONE`/`CANCELLED` 为终态，任何离开终态或终态间转换均拒绝；v0.1/v0.2 不支持自动重开（未来重开需单独设计，不得通过 CANCELLED→OPEN 等隐式放开）。
- 同状态转换（如 `OPEN→OPEN`）按禁止处理；未知状态/空状态按 `TASK_VALIDATION_ERROR` 处理。
- 合法转换成功时：`version+1`、`updated_at` 更新；进入 `DONE` 写 `completed_at` 清空 `cancelled_at`；进入 `CANCELLED` 写 `cancelled_at` 清空 `completed_at`；`OPEN/IN_PROGRESS` 两终态时间空；同一 WriteUnit 写 1 条 `TASK_STATUS_CHANGED` 事件（actor/from/to/reason/changes/task_version/occurred_at/hash 一致）。
- 非法转换前不修改任务行、不写事件；失败回滚后 version、时间、事件数完全不变。

### 3.5 C API、幂等与乐观版本（定稿）

拟新增 `cognitive/personal_task_store.py`（本阶段不创建）：

- `PersonalTaskStore(db: Database)`：
  - `create_task(*, owner_id, title, description="", priority=50, due_at=None, actor, request_key=None) -> TaskWriteResult`
  - `get_task(task_id, owner_id) -> PersonalTask | None`
  - `list_tasks(*, owner_id, status=None, due_before=None, limit=None) -> list[PersonalTask]`（稳定排序 `created_at, id`；`due_before` 必须 UTC 合法）
  - `update_task(*, task_id, owner_id, actor, expected_version, changes, request_key=None) -> TaskWriteResult`
  - `change_task_status(*, task_id, owner_id, actor, expected_version, to_status, reason="", request_key=None) -> TaskWriteResult`
- `TaskWriteResult`：`task`、`replayed: bool`、`event_id: int | None`、`automatic_action: bool = False`（恒 false，不触发自动执行/外部副作用）。
- 错误码：`TASK_NOT_FOUND`、`TASK_VALIDATION_ERROR`、`TASK_INVALID_TRANSITION`、`TASK_VERSION_CONFLICT`、`TASK_IDEMPOTENCY_CONFLICT`、`TASK_READONLY`、`TASK_QUERY_VALIDATION_ERROR`。
- 写入字段校验：
  - `owner_id`/`actor` 非空；`title` 去首尾 1–200；`description` <=4000；`priority` 整数 0–100（拒绝 bool）；`due_at` 空串或带时区 UTC ISO；`update_task.changes` 只允许 `title/description/priority/due_at`，空 changes 或未知键拒绝；`change_task_status` 只改状态/终态时间/版本/updated_by/updated_at，不修改内容字段；`expected_version` 正整数。
- **写幂等范围（仅写操作用 request_hash）**：
  - 创建：`(owner_id, create_request_key)`；提供 key 时必须是合法格式（与 B 相同建议 8–128 字符），缺失/空/非法则按接口约定拒绝（不自动生成 key）；若接口允许 `request_key=None` 表示无创建幂等，则必须显式文档化且不得把空串伪装为幂等键。推荐：提供 key 时必填合法；无 key 时不启用幂等并记录 `create_request_key=''`。
  - 更新/状态：`(owner_id, task_id, request_key)`（事件表 `owner_id + task_id + request_key` 部分唯一）；`request_key=None` 表示不启用该次幂等，提供时必须合法。
  - 创建请求 hash 覆盖 `owner_id, title, description, priority, due_at, actor`（规范化）；
  - 更新/状态请求 hash 覆盖 `owner_id, task_id, actor, expected_version, operation(update|status), changes/to_status, reason`；不包含任务生成时间/事件 id。
  - 同范围同指纹：允许重放；创建返回既有任务 `replayed=True` 零新事件；更新/状态返回既有结果且不得绕过乐观版本（见下）。
  - 同范围不同指纹：`TASK_IDEMPOTENCY_CONFLICT`，零写入。
- **乐观版本与幂等重放顺序**：
  1. 事务内按 `task_id+owner_id` 读取当前任务；不可见 → `TASK_NOT_FOUND`。
  2. 若提供 `request_key`：按 `(owner_id, task_id, request_key)` 查既有事件：
     - `request_hash` 不同 → `TASK_IDEMPOTENCY_CONFLICT`，零写入；
     - `request_hash` 相同：**仍必须验证乐观版本一致性**——要求 `expected_version == current.version - 1 == event.task_version - 1`（即当前版本仍正好是该事件提交后的版本，没有后续成功变更）。满足才返回既有任务 `replayed=True`、原 event_id，零写入；若当前版本已推进/不一致则返回 `TASK_VERSION_CONFLICT`，零写入，**不得用幂等重放绕过版本冲突或覆盖较新数据**。
  3. 无既有同 key 事件：要求 `expected_version == current.version`，否则 `TASK_VERSION_CONFLICT` 零写入；再校验状态机/字段/终态/timeout 等。
  4. 通过后单事务执行任务 `UPDATE ... WHERE id=? AND owner_id=? AND version=?`（影响行数必须 1）→ 插入 1 条事件（同 `conn`）→ 提交；任一步失败整体回滚，不写半条事件。
  5. 并发两连接同任务同版本：SQLite 单写者下仅一个成功；另一个事务重读/条件更新失败返回 `TASK_VERSION_CONFLICT`，零写入；同 key 并发失败方在提交后重新读取时按上述重放/冲突规则处理，不产生第二条事件。
- 事件生成规则：每次成功 create/update/status 恰 1 条事件；`changes` 只记录变化字段旧/新值；`from_status`/`to_status` 正确；`task_version` 与更新后任务一致；`task_snapshot_hash` 覆盖任务关键字段（含 owner/status/title/description/priority/due_at/version/终态时间/updated_by/updated_at 等规范字段）；`event_hash` 覆盖事件关键字段并排除自身；事件只追加，不修复旧事件。

### 3.6 C 独立只读事件查询与游标规范（定稿）

拟新增 `cognitive/personal_task_event_query.py`（本阶段不创建），**不接入 A4 `AuditQuery v1`**：

- `PersonalTaskEventQuery(db_or_path)` 固定内部 `Database(path, readonly=True)`；使用独立 `mode=ro` 连接，单次只读事务 `BEGIN → SELECT/只读 PRAGMA → ROLLBACK` 快照；不初始化 schema、不建表、不写事件、不调用 `PersonalTaskStore` 写接口、不修复任务/事件/哈希。
- 方法：
  - `list_events(*, owner_id, task_id, since=None, until=None, event_types=None, actor=None, limit=20, cursor=None) -> PersonalTaskEventPage`
  - `get_event(*, owner_id, task_id, event_id) -> PersonalTaskEventLookup`

#### 3.6.1 三类结果严格区分

1. **`TASK_NOT_FOUND`**：任务不存在，或存在但不属于 `owner_id`（统一不可见，不泄露存在性）。`list_events` 返回 `outcome=TASK_NOT_FOUND`、`task_exists=False`、空 `events`/`corrupt`、`next_cursor=None`、计数为 0；`get_event` 返回 `TASK_NOT_FOUND`、`event=None`。
2. **`EVENT_NOT_FOUND`**：任务存在且属于 owner，但指定 `event_id` 不存在；`get_event` 返回 `EVENT_NOT_FOUND`；`list_events` 任务存在但无匹配事件时返回 `outcome=EVENT_NOT_FOUND`、`task_exists=True`、空 `events`、`corrupt=()`、`next_cursor=None`（有后续扫描需求时按分页规则处理）。
3. **`EVENT_CORRUPT`**：事件行存在但不可解析/违约（`changes` JSON 非法、必填字段缺失、`event_hash`/`task_snapshot_hash` 校验失败、时间非法、状态/版本映射非法、事件 `owner_id` 与任务 owner 不一致、任务/事件不一致等）。`get_event` 返回 `outcome=EVENT_CORRUPT` + 非空中性 `reason` + 仅标识字段，不返回猜测事件、不修复；`list_events` 将损坏行放入 `corrupt: tuple[CorruptEventRef,...]`（含 event_id/owner/task/原因等中性诊断，不伪装正常事件），正常事件继续返回，不因单条坏行吞掉整页。

#### 3.6.2 快照、排序和 keyset 游标（定稿）

- 排序：按 `personal_task_events.id ASC` 稳定排序；不以时间字符串排序。
- 查询快照高水位：首次查询（`cursor=None`）在同一只读事务快照中确定 `snapshot_high_water_id`（对当前 owner+task 的事件 `MAX(id)`，无事件为 0）；后续页使用同一游标内绑定的高水位，仅查询 `id <= snapshot_high_water_id`，首屏之后新增的事件不会插入当前分页序列。
- 游标是 opaque 编码（base64url 规范 JSON），至少绑定：
  - `cursor_version`；
  - `owner_id`；
  - `task_id`；
  - 规范化查询过滤条件（`since`、`until`、`event_types`、`actor`、`limit` 的 canonical 形式）；
  - `snapshot_high_water_id`；
  - `last_scanned_id`（**最后一条已扫描的原始事件 id**，不是最后一条正常返回事件 id）。
- 游标校验：不可解析、字段缺失、`cursor_version` 不支持、owner/task/过滤条件不匹配、`last_scanned_id > snapshot_high_water_id`、limit 越界等 → `TASK_QUERY_VALIDATION_ERROR`，不静默忽略/重置。
- **损坏行分页连续性规则（核心）**：
  - 每页按 `id > last_scanned_id AND id <= snapshot_high_water_id` 升序扫描；正常事件加入 `events`，损坏行加入 `corrupt`；达到正常事件 `limit` 或到达高水位后停止扫描；
  - 游标推进到最后一条**已扫描**记录 id（包括损坏行），不是最后正常返回 id；例如扫描到 id 20（18、19 损坏、20 正常），下一页从 `id > 20` 继续，不会因 18/19 未正常返回而重复读取或卡住；
  - 页尾之后若只有损坏行，也扫描并在本页/下一页以 `corrupt` 返回并推进游标，最终 `next_cursor=None`；不会无限重读；
  - 每页返回 `scanned_count`（本页原始扫描数）、`valid_count`（events 数）、`corrupt_count`（corrupt 数）、`next_cursor`；`next_cursor=None` 当且仅当已扫描到 `snapshot_high_water_id` 或序列末尾；
  - 损坏行不得变成正常事件、不得被静默丢弃、不得触发修复/补写；正常事件与损坏诊断在页内按扫描顺序可追溯。
- 结果模型：
  - `PersonalTaskEventPage`：`outcome: FOUND|TASK_NOT_FOUND|EVENT_NOT_FOUND`、`task_exists: bool`、`events: tuple[PersonalTaskEvent,...]`、`corrupt: tuple[CorruptEventRef,...]`、`next_cursor: str|None`、`scanned_count: int`、`valid_count: int`、`corrupt_count: int`、`readonly: true`；
  - `PersonalTaskEventLookup`：`outcome: FOUND|TASK_NOT_FOUND|EVENT_NOT_FOUND|EVENT_CORRUPT`、`event: PersonalTaskEvent|None`、`reason: str`、`readonly: true`；
  - 查询参数校验：非法/naive `since`/`until`、未知 `event_types`、非法 actor、limit 非 1–200、非法 cursor 均抛 `TASK_QUERY_VALIDATION_ERROR`，不静默过滤。
- **事件查询与写幂等分离**：`request_hash` 只用于 C 写操作幂等（创建/更新/状态）；事件查询不使用 `request_hash` 做写幂等、不把写幂等键/作用域当查询游标；查询只读，不调用 `PersonalTaskStore` 任何方法，不修复损坏事件或任务。

### 3.7 C 测试契约（C1–C12，完整定稿）

| ID | 场景 | 必须断言 |
|---|---|---|
| C1 | 创建并重启查询 | 新建任务可在新 Store/重开数据库后按 ID/owner/status 查询；字段/UTC 时间/version/终态时间正确；创建事件与任务同事务存在 |
| C2 | 状态机全矩阵 | 逐条验证 4×4 转换矩阵：所有合法边成功并各记录 1 条状态事件；所有禁止边（含终态、同状态、CANCELLED→OPEN 等）抛 `TASK_INVALID_TRANSITION` 且任务/事件/版本零变化；未知状态校验失败 |
| C3 | 乐观并发与幂等作用域 | 旧 `expected_version` 变更/状态转换冲突零写入；创建同 `(owner_id, create_request_key)` 同指纹重放返回原任务零新事件，不同指纹 `TASK_IDEMPOTENCY_CONFLICT`；更新/状态同 `(owner_id, task_id, request_key)` 同指纹仅在版本一致时重放，版本已推进则返回 `TASK_VERSION_CONFLICT`，不得绕过版本冲突；不同指纹拒绝；非法/空 request_key 按接口拒绝且不静默生成 |
| C4 | 任务写入原子性 | 在任务 INSERT/UPDATE 与事件 INSERT 之间故障注入：两表全部回滚；无“任务已变事件缺失”或“事件存在任务未变”；提交失败不更新 version/终态时间 |
| C5 | 领域隔离 | `personal_tasks`/事件与 `learning_tasks`/`learning_task_events` 分别查询互不串；`learning_tasks` 行/结构零修改；普通知识检索不返回任务；任务创建不新增 knowledge_nodes/evidence；M4 学习任务 Store/调度不受影响 |
| C6 | 只读与 owner 隔离（DB+业务） | 只读连接拒绝创建/更新/取消；不同 owner 读取/更新/状态/事件统一不可见/零变化；SQL 同时带 owner 条件；事件 owner 与任务 owner 不一致被判损坏/不一致而非正常返回；真实库哈希不变 |
| C7 | 事件完整性 | 每个成功变更恰 1 条事件；actor/owner/from/to/changes（仅变化字段旧新值）/reason/occurred_at/task_version/task_snapshot_hash/event_hash 与任务一致；失败不留伪事件；终态时间与状态事件一致；事件不可 update/delete |
| C8 | 审计边界 | 任务事件通过独立 `PersonalTaskEventQuery` 可查；A4 `AuditQuery v1` 不返回/不误标 personal_task，既有 A4 基线与行为完全不变；`AuditSource` 枚举不扩展；不实现 `AuditQuery v2` |
| C9 | 独立查询三类差异 | 不存在任务/跨 owner → `TASK_NOT_FOUND`（不泄露存在性）；任务存在但无此 event_id → `EVENT_NOT_FOUND`；事件 JSON/hash/字段/owner/版本损坏 → `EVENT_CORRUPT`/corrupt 列表；三类互不混用，get/list 结果字段分别断言 |
| C10 | 查询分页与损坏行连续性 | keyset cursor 绑定 owner/task/过滤条件/快照高水位/last_scanned_id；`limit`/cursor 分页无重复无遗漏；构造 id 18、19 损坏、20 正常，验证正常事件返回、18/19 进 corrupt、next_cursor 从 20 后继续；连续多页无重复/漏读/卡住；首屏后新事件不插入快照分页；计数 scanned/valid/corrupt 准确；非法时间/过滤参数/cursor/跨 owner cursor 显式报错；查询不写库/不修复 |
| C11 | 任务并发与重复请求 | 两连接竞争同任务同版本：仅一个成功、另一个 `TASK_VERSION_CONFLICT` 零写入；并发创建同 owner+key 仅一个任务/事件；并发更新同 `(owner_id,task_id,request_key)` 不产生第二条事件；重复请求重放零新事件；更新重放不能绕过版本冲突或覆盖较新数据 |
| C12 | 任务崩溃矩阵与只读恢复 | 在任务行 INSERT/UPDATE 后、事件 INSERT 后、COMMIT 前后分别故障/模拟崩溃：提交前全回滚；提交后任务与事件同在且哈希一致；重试幂等不重复事件；恢复只读检查不补事件、不修复任务、不写真实库 |

---

## 4. 跨模块边界、验收与权限

### 4.1 不修改范围

- 不修改 D3 第一批冻结代码/测试/schema（应用代码 `SCHEMA_VERSION=9` 仅在后续 B 实现获批后升 v10，C 实现获批后再升 v11；本轮均不执行）。
- 不修改 A4 v1（`AuditSource`、`AuditQueryAdapter`、`AuditSink`、DTO、排序/游标）；不实现 A4 扩展。
- 不修改 M4 `learning_tasks`/`learning_task_events`/`learning/task_store.py`/`learning/autonomy.py`/`autonomy_cli.py`。
- 不修改 F1/F2 `RecoveryInspector`/`RecoveryWorkflow`；F1/F2 `scope=all` 对 session/task/preference 继续报告 `DOMAIN_NOT_IMPLEMENTED`；不实现 RecoveryInspector 的会话/任务域扩展。
- 不实现个人偏好、工具 MEDIUM/HIGH_EXTERNAL、D3 第三批、自动摘要、硬删除/隐私删除、模型/训练/GPU。

### 4.2 验证要求（后续实现阶段，非本轮）

- B 实现：B1–B12、schema v9→v10 临时库迁移/失败回滚/旧行保留、只读 trace/只读保护、真实库只读核验（SHA256 不变、schema 7、未迁移/无新表）；独立报告/验收。
- C 实现：C1–C12、schema v10→v11 临时库迁移/失败回滚/B 表旧行保留、独立只读查询 trace/不调写接口、A4 既有回归不变、真实库只读核验；独立报告/验收。
- 所有阶段保留 D3 第一批基线：F2 专项 16 passed in 1.32s、全量 422 passed in 80.95s（实现新增测试后全量数值可在各自阶段报告更新，但旧测试不得回归）；真实研究库 SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`、schema_version=7、events=84/proposals=0/nodes=42 不变。
- 测试必须使用独立临时库，不得迁移或写入 `data/ontomesh_evo.db`。

### 4.3 当前权限边界（本轮）

| 事项 | 状态 |
|---|---|
| D3 第二批设计 v0.2（本文件） | 提交设计终审 |
| B 会话持久化设计修订 | 允许（本文件） |
| C 个人任务设计修订 | 允许（本文件） |
| B/C 业务代码实现 | 尚未批准 |
| schema v10 / v11 迁移 | 尚未批准 |
| 真实研究库写入/迁移 | 禁止，保持只读 |
| M4 learning_tasks 改造 | 不在范围内 |
| A4 v1 修改 | 不在范围内 |
| D3 第三批及其他扩展 | 未授权 |

> 收到 v0.2 设计终审通过意见前，不创建 B/C 业务模块、不写测试实现、不修改 `memory/database.py`、不执行任何 schema 迁移。下一步按用户要求先完成 B 设计冻结与实现验收，再进入 C。
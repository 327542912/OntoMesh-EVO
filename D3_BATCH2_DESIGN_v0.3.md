# D3_BATCH2_DESIGN_v0.3

## M6-D3 第二批（B 会话持久化 / C 个人任务）设计定点修订 v0.3

日期：2026-12-23  
状态：**B 设计修订稿（待冻结审查）；C 设计修订稿（暂缓冻结）；未批准 B/C 实现，未批准 schema v10/v11 迁移；未改代码/测试/schema/真实库**。  
依据：用户对 `D3_BATCH2_DESIGN_v0.2.md` 完整正文终审意见 —— B 设计有条件通过，完成 B-01–B-04 及 B 补充后可提交 B 设计冻结审查；C 暂缓冻结，完成 C-01–C-04 及 C 补充后待 B 完成实现与验收再单独冻结；B/C 实现与 schema 迁移均未批准；真实研究库保持只读。

> **修订方式**：本文件不重写完整设计，只对 `D3_BATCH2_DESIGN_v0.2.md` 作定点替换/补充。**v0.2 中未被本文件明确替换的内容继续有效**（包括 B/C 领域原则、B 单 WriteUnit 事务、模型调用在事务外、B/C 分拆 v10/v11、真实库只读、B/C owner 隔离总体要求、C 四态状态机合法边集合、独立只读查询隔离 A4 v1、事件追加不可变等）。  
> 当前基线：D3 第一批 A1/A2/E1/E2/F1/F2 冻结；F2 16 passed in 1.32s、全量 422 passed in 80.95s；真实研究库 SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`、`schema_version=7`、events=84、proposals=0、nodes=42；未迁移、未写入。  
> 本文件不改 `memory/database.py`、不创建 B/C 代码/测试、不执行任何迁移。

---

## 1. B 会话持久化：终审修订（替换/补充 v0.2 对应条款）

### 1.1 B-01：`expected_last_turn_index` 模式与并发语义（替换 v0.2 §2.5 第 4 步及 B11 并发断言）

`append_turn` 签名保留两种明确模式：

```python
append_turn(
    session_id,
    owner_id,
    query,
    answer_result,
    *,
    request_key: str,                         # 必填、合法格式
    expected_last_turn_index: int | None = None,
) -> TurnAppendResult
```

| 模式 | 事务内行为 | 并发结果 |
|---|---|---|
| `expected_last_turn_index=None` | 在 `BEGIN IMMEDIATE` 写事务内重新读取当前 session 的 `last_turn_index`，并追加 `last_turn_index + 1`；不把旧读取快照当作预期值 | SQLite 单写者串行化：两个不同请求可依次成功，得到不同且连续的 `turn_index`（如 1、2）；不存在重复序号/覆盖 session |
| `expected_last_turn_index=<int >=0>` | 在写事务内比较 `expected_last_turn_index` 与当前 `session.last_turn_index`；不等立即 `TURN_SEQUENCE_CONFLICT` 并零写入 | 两个并发请求携带相同 expected：仅第一个提交成功；第二个在事务内看到已更新 index，返回 `TURN_SEQUENCE_CONFLICT`，无重复 turn/事件、无顺序错乱 |
| 非法类型（bool、非 int、负数） | 写事务前/内校验失败 `TURN_VALIDATION_ERROR` | 零写入 |

补充约束：
- 无论哪种模式，`UNIQUE(session_id, turn_index)` 与 `INSERT ...` 唯一约束仍是最终数据库兜底；如遇非预期的唯一索引冲突（例如外部异常数据），整个事务回滚并报告 `TURN_SEQUENCE_CONFLICT`，不得吞掉或改写既有数据。
- session 的 `last_turn_index` 只在 turn、session 更新、`ASSISTANT_ANSWER` 同事务提交成功时推进；失败/回滚绝不推进。
- 不提供“覆盖写入既有 turn_index”或跳过 session 更新路径；turn 插入后不可 update/delete。
- **B11 拆分为两个独立并发测试**：
  - `B11-A`：两个连接均不提供 `expected_last_turn_index`，不同 `request_key` 并发追加 → 串行成功，两个 turn_index 连续且不同（无重复、无覆盖），session 与事件各 2 条；历史按 turn_index 正确排序。
  - `B11-B`：两个连接提供相同 `expected_last_turn_index`（或同一 request_key 并发）→ 仅一个成功；不同 key 时另一个 `TURN_SEQUENCE_CONFLICT` 零写入；同 key 同 hash 时只产生一个 turn/事件，失败方按重放/冲突处理；不重复序号、事件或覆盖 session。

### 1.2 B-02：模型调用前的独立幂等预查询接口（补充 v0.2 §2.4/§2.7）

新增 `SessionStore` 只读接口：

```python
find_turn_by_request(
    session_id: str,
    owner_id: str,
    request_key: str,
    request_hash: str,
) -> Turn | None
```

精确行为：
1. 先校验 `request_key` 合法格式（非法抛 `TURN_VALIDATION_ERROR`）；校验 session 存在且 `owner_id` 匹配；session 不存在/跨 owner 抛 `SESSION_NOT_FOUND`（统一不可见，不泄露存在性）；
2. 按 `(session_id, request_key)` 查既有 turn：
   - 不存在：返回 `None`；
   - 存在且 `request_hash` 相同：返回该 turn（只读）；
   - 存在且 `request_hash` 不同：抛 **`IDEMPOTENCY_KEY_CONFLICT`**；
3. 不写审计事件、不更新 session、不写 turn、不调用模型/检索；可在只读连接/只读语义下执行；不因查询自动创建 session；
4. 预查询与最终 `append_turn` 之间允许并发竞争：`find_turn_by_request` 返回不存在后，最终写入仍由 `append_turn` 的事务内唯一约束与幂等逻辑兜底；不得把预查询结果当作最终提交保证；
5. Runtime 在调用模型**之前**使用同 session_id+owner_id+request_key+request_hash 预查询：命中同 hash 直接返回既有 turn 结果（`replayed=True`、不调用模型、不写事件/session）；命中不同 hash 直接报冲突；未命中才进入检索/生成，之后 `append_turn` 再原子提交。若模型已生成后发生并发竞争，`append_turn` 只能返回既有 turn/冲突，不产生第二个持久化 turn；数据库幂等仍不等价于模型推理恰好一次（见 v0.2 B.2 边界，继续有效）。

**统一请求身份函数（避免 Runtime 与 Store 算法漂移）**：
- 新增统一模块/API（后续实现命名可定为 `cognitive/session_request.py`）：`validate_turn_request_key(request_key) -> str`、`build_turn_request_identity(...) -> dict`、`compute_turn_request_hash(...) -> str`；
- Runtime、`find_turn_by_request`、`append_turn` 必须共用同一函数；禁止各自拼接字段或复制哈希算法；请求身份 schema 固定 `turn-request/1`。

### 1.3 B-03：`request_hash` 的模型与请求配置身份（替换 v0.2 §2.2 的字段清单）

`TurnRequestIdentity`（schema `turn-request/1`）必须包含以下全部字段，缺失字段/类型错误视为请求配置错误（`TURN_VALIDATION_ERROR`），不得用隐式默认值改变身份：

| 字段 | 类型/约束 | 说明 |
|---|---|---|
| `hash_version` | 固定 `"turn-request/1"` | 请求哈希契约版本 |
| `session_id` | 非空字符串 | 会话标识 |
| `owner_id` | 非空字符串 | 所有者标识；与 session 绑定 |
| `query` | 非空字符串 | 用户原始请求文本（不含当前动态 memory 块） |
| `readonly` | bool | 是否只读请求 |
| `history_turns` | int，>=0 | 历史投影窗口配置 |
| `runtime_contract_version` | 非空字符串 | Runtime 契约版本 |
| `decision_policy_version` | 非空字符串 | 回答决策策略版本 |
| `model_id` | 字符串 | 模型/策略标识；确定性拒答可用 `runtime-policy` |
| `model_revision` | 字符串 | 模型 revision/checkpoint 标识；无模型时用明确空串，不得省略字段 |
| `adapter_id` | 字符串 | 适配器标识；无适配器用明确空串 |
| `generation_config_version` | 非空字符串 | 生成参数配置版本（含 max_tokens/temperature 等配置的版本标识） |
| `system_prompt_version` | 非空字符串 | system prompt 版本 |
| `retrieval_policy_version` | 非空字符串 | 检索策略版本 |

计算规则：
- `request_hash = "sha256:" + sha256(UTF-8(canonical_json(identity))).hexdigest()`（规范 JSON：UTF-8、键排序、无多余空白、显式 null、拒绝 NaN/Infinity；字符串原样、布尔为 JSON bool、整数非 bool）；
- **不包含**：模型生成结果 `assistant_text`、检索到的节点/证据/冲突集合、动态 memory_data 块、当前知识库状态、`turn_index`/`turn_id`/`created_at`/随机数；
- 语义明确：这是**请求身份幂等**；同一 request_key 的重试返回首次已提交结果，不因知识库后来变化而重新计算/解释当前答案；不同模型/适配器/revision/generation/system prompt/检索策略配置会产生不同 request_hash（同 key 时拒绝 `IDEMPOTENCY_KEY_CONFLICT`），不得误判为同一请求。

### 1.4 B-04：`content_hash` 与完整 turn/审计事件验证（替换 v0.2 §2.4/§2.6 中哈希与完整性条款）

#### 1.4.1 `content_hash` 规范冻结

- 算法：`content_hash = "sha256:" + sha256(UTF-8(canonical_json(payload))).hexdigest()`；哈希编码统一为小写 `sha256:<64hex>`；规范 JSON 规则同上（UTF-8 无 BOM、键排序、无多余空白、显式 null、拒绝 NaN/Infinity）。
- `payload`（schema `turn-content/1`）必须包含且仅包含以下不可变字段：
  - `hash_version`: `"turn-content/1"`
  - `session_id`（非空字符串）
  - `owner_id`（非空字符串）
  - `turn_id`（即数据库 `id`，非空 `turn_...`）
  - `turn_index`（int >=1）
  - `request_key`（合法非空字符串）
  - `request_hash`（合法 `sha256:<64hex>`）
  - `user_text`、`assistant_text`（字符串）
  - `decision`（`AnswerDecision` 五态之一）
  - `refusal_reason`、`model_id`、`adapter_id`（字符串）
  - `readonly`（JSON bool）
  - `used_node_ids`、`evidence_ids`、`conflict_ids`（字符串数组；保留存储顺序，类型错误/非字符串元素 invalid）
  - `version_map`（JSON 对象；键为字符串）
  - `created_at`（合法 UTC ISO-8601 字符串，带时区且规范化为 UTC）
- **排除**：`content_hash` 自身；不得把未知额外字段加入 payload 或忽略未知字段后继续验真——turn 行未知/缺失必填字段、类型不符、JSON 子字段非法均判为无效（`INVALID_FIELD`/`INVALID_JSON`）。
- JSON 子字段（`used_node_ids`、`evidence_ids`、`conflict_ids`、`version_map`）写入时使用规范 JSON 文本；验证时解析后按规范 JSON 重新序列化参与哈希；非法 JSON、错误类型、`null`/缺失必填项均不能进入正常历史。

#### 1.4.2 完整 turn 与 `ASSISTANT_ANSWER` 事件严格关联

- 事件主键确定性绑定 turn，**不得只按 `event_type + target_id` 猜测对应关系**：
  - 定义 `assistant_answer_event_id(turn_id) = "evt_ans_" + turn_id`；
  - 写入 turn 的同一事务、同一 `conn` 写入 `knowledge_events` 一行：
    - `id = assistant_answer_event_id(turn_id)`；
    - `event_type = "ASSISTANT_ANSWER"`；
    - `actor = "assistant"`；
    - `target_type = "conversation"`；
    - `target_id = session_id`；
    - `created_at = turn.created_at`（同一 UTC 规范化串）；
    - `payload` 为 JSON 对象，至少包含：`session_id`、`turn_id`、`turn_index`、`turn_content_hash`（等于 turn.content_hash）、`persisted: true`，并保留既有 `ASSISTANT_ANSWER` 兼容字段（`query`、`decision`、`status`、`used_node_ids`、`evidence_ids`、`conflict_ids`、`version_map`、`refusal_reason`、`model_id`、`adapter`、`readonly`）；payload 中 `session_id/turn_id/turn_index/turn_content_hash/persisted` 必须与 turn 完全一致，否则 turn 不完整。
- **完整性验证（恢复时）**：`load_turns`/完整 turn 校验必须同时满足：
  1. turn 行存在且字段类型/枚举/必填项/JSON 子字段/UTC 时间合法；
  2. 按 §1.4.1 重算 `content_hash` 完全匹配；
  3. `session_id` 与目标 session 一致，且 session 的 `owner_id` 校验通过；
  4. `turn_index` 与期望序列连续（从 `session.last_turn_index` 向下核对）；
  5. 以 `assistant_answer_event_id(turn_id)` **精确主键**查询唯一对应事件：事件必须存在、`event_type='ASSISTANT_ANSWER'`、`actor='assistant'`、`target_type='conversation'`、`target_id=session_id`、`created_at=turn.created_at`，payload 为合法 JSON 对象且上述绑定字段完全匹配；
  6. `session.last_turn_index` 与实际持久化 turn 的最大序号及序列一致（无缺失、无额外越界序号）。
- 任一条不满足：该 turn 不得进入正常历史投影，必须 `degraded=true`，并报告原因：`EVENT_MISSING`、`EVENT_MISMATCH`、`EVENT_PAYLOAD_INVALID`、`HASH_MISMATCH`、`INVALID_JSON`、`INVALID_FIELD`、`TURN_GAP`、`TURN_INDEX_INCONSISTENT`、`SESSION_TURN_INDEX_MISMATCH`、`SESSION_MISSING`、`SESSION_OWNER_MISMATCH` 等之一。
- **有效后缀算法**：以 `session.last_turn_index` 为期望最高序号，从高到低验证；遇到首个失败立即停止，只返回已验证的最近连续有效后缀（升序）；若期望最高 turn 缺失/损坏，有效后缀为空并仍报告 degraded，不猜测、不补造、不跳过缺失 turn、不修补原始行、不调用模型摘要；校验全程只读，不写数据库。
- `HistoryLoadResult` 增加可观测字段：`first_invalid_turn_index: int|None`、`validated_suffix_start: int|None`、`validated_suffix_end: int|None`（并保留 v0.2 的 `last_valid_turn_index`、`observed_max_turn_index`、`scanned_turn_count`、`invalid_turn_count`、`degraded`、`degradation_reason`）。`before_turn_index`/`limit` 只在完成完整性验证后应用于有效后缀投影，不改变存储行。

### 1.5 B 补充：归档后写入、归档幂等与 `title` 规则（替换 v0.2 §2.1/§2.4 对应描述）

- `assistant_sessions` 的 `title` 在创建后**不可变**：v0.3 不提供 title 更新 API；数据库约束/触发器保护 `title` 不可被 UPDATE；消除未定义写入路径。`create_session` 仅接受合法 title（长度上限 200）。
- 会话状态仅 `ACTIVE`/`ARCHIVED`：
  - `ACTIVE` 可追加 turn；`ARCHIVED` 追加必须返回 **`SESSION_ARCHIVED`**，零写入（不写 turn/session/event），且不自动重新打开为 ACTIVE；
  - `archive_session` 仅 `ACTIVE→ARCHIVED`；重复归档为幂等返回当前 archived session，不产生重复状态变化/事件（会话状态非审计源，不写 `knowledge_events`）；
  - 归档不删除任何历史 turn，不修改 turn；`load_turns`/读取允许读取 ARCHIVED 会话历史（只读），但不得追加；
  - `get_session/list_sessions/archive/append` 全部带 `owner_id` 校验；owner 不匹配统一不可见/`SESSION_NOT_FOUND`；
  - 不提供硬删除/隐私删除；`title` 不可变，除 `status/last_turn_index/updated_at` 外无其他 UPDATE 路径。

### 1.6 B 测试契约更新（替换 v0.2 §2.8 对应条目；其余 B 条目继续有效）

| ID | 场景（v0.3 修订） | 必须断言 |
|---|---|---|
| B1 | 会话创建/重开/归属/归档 | 新 Runtime 用同 `session_id+owner` 读取最近完整轮次；顺序 system→历史完整对→当前带记忆块 user；不同 session 互不串；跨 owner 不可见；ARCHIVED 可读不可追加（`SESSION_ARCHIVED`）；重复归档幂等；title 创建后不可改（无接口/更新拒绝） |
| B2 | Turn 顺序、唯一性与请求 key/预查询 | 连续 `turn_index=1,2,...`；唯一约束生效；`created_at` 非单调仍按 `turn_index` 排序；缺失/空/格式非法 `request_key` 拒绝且零写入；`find_turn_by_request` 同 key 同 hash 返回原 turn，同 key 不同 hash 抛 `IDEMPOTENCY_KEY_CONFLICT`，不存在返回 None，不写事件/session/不调模型；预查询跨 owner/不存在 session 统一 `SESSION_NOT_FOUND` |
| B3 | 回答、session、审计原子性 | 成功回答后同一事务新增 1 条 turn（含完整 `content_hash`）+ 更新 session + 1 条 `ASSISTANT_ANSWER`（确定性事件 id `evt_ans_<turn_id>`，payload 绑定 session/turn/index/content_hash）；故障注入任一步全部回滚；无半轮进入历史 |
| B4 | 模型失败/持久化失败/幂等边界 | 模型失败或数据库提交失败返回明确错误/`turn_persisted=false`；无 turn/事件/缓存新增；不自动重调模型；同 request_key 重试命中既有提交不重复写入（若提交前崩溃允许重新调用模型，但不得产生第二持久化 turn/事件）；同 key 不同 `request_hash` 返回 `IDEMPOTENCY_KEY_CONFLICT` |
| B5 | 窗口截断与完整轮次 | `history_turns=1/2/6` 只注入最近完整有效轮次；旧 turn 留存数据库但不在请求消息中；不切半对；窗口截断不回写数据库 |
| B6 | 角色边界与历史标签边界 | 历史 user/assistant 文本含 `<memory_data>`/大小写变体/伪造 system 指令时均转义；历史仅 user/assistant 角色，system 无记忆内容；仅当前轮真实 memory_data 块未转义；历史文本不冒充证据 |
| B7 | 历史不构成证据/请求幂等语义 | 旧回答 v1/旧值、当前 v2/拒答时新回答只按当前 `MemoryQueryResult`；历史不写知识/证据；`request_hash` 变化（模型/适配器/revision/generation/prompt/检索策略）使同 key 冲突，动态知识变化不改变已提交同 key 重放结果 |
| B8 | 完整 turn 校验与损坏有效后缀 | 覆盖字段/JSON 非法、`content_hash` 错误、事件缺失、事件 payload 的 session/turn_id/index/content_hash 错配、事件 actor/target/time 错配、turn_index 缺失/不连续、`session.last_turn_index` 不一致；只返回最近连续有效后缀，`degraded=true` + 原因 + 诊断字段（含 first_invalid/validated suffix 范围）；不读同类型其他事件猜测、不补造/不修补/不重写、不抛未解释异常；读取零写入 |
| B9 | 只读、owner 与归档隔离 | 只读不创建/追加/归档/写事件；owner 不匹配读取不可见、写入零变化；ARCHIVED 不追加；SQL 均带 session_id+owner；真实库哈希不变 |
| B10 | 无摘要/不擅自改写 | 无自动摘要字段/调用/存储；截断/降级不生成事实摘要、不重建缺失回答、不修改原始历史文本行 |
| B11-A | 并发串行追加（不提供 expected） | 两连接同 session、不同 request_key、均 `expected_last_turn_index=None`：两请求均成功，`turn_index` 为不同连续值（如 1、2），无重复/无覆盖；session 与事件各对应 2 条；历史按 turn_index 正确 |
| B11-B | 乐观并发/同 key 竞争（提供 expected 或同 request_key） | 两连接同 session、相同 expected：仅一个成功、另一个 `TURN_SEQUENCE_CONFLICT` 零写入；同 request_key 并发同 hash：只产生一个 turn/事件，另一方重放或冲突；同 key 不同 hash：`IDEMPOTENCY_KEY_CONFLICT`；无重复 turn_index/事件/session 覆盖 |
| B12 | 会话崩溃矩阵与模型边界 | turn INSERT 后、session UPDATE 后、event INSERT 后、COMMIT 前/后故障/模拟崩溃：提交前全回滚无半轮，提交后三者齐全且事件与 turn 绑定一致；重试同 key 不重复持久化（模型可能再次生成，但不得第二 turn/事件）；恢复只读不补写/不修复 |

---

## 2. C 个人任务：终审修订（C 暂缓冻结，作为后续 C 设计冻结输入）

> 按用户顺序，B 先冻结/实现/验收；C 继续设计阶段，不提前创建表或代码。以下修订替换/补充 v0.2 C 部分。

### 2.1 C-01：事件保存完整 `task_snapshot`，历史版本可独立验证（替换 v0.2 §3.2 事件字段/哈希部分）

在 `personal_task_events` 增加字段：

| 字段 | 约束/说明 |
|---|---|
| `task_snapshot` | TEXT NOT NULL；变更后完整任务快照的规范 JSON（schema `task-snapshot/1`），用于历史版本独立验证 |

快照规范：
- 字段集合固定（不得缺失/未知）：`snapshot_version: "task-snapshot/1"`、`id`、`owner_id`、`title`、`description`、`status`、`priority`、`due_at`、`created_at`、`updated_at`、`completed_at`、`cancelled_at`、`version`、`created_by`、`updated_by`；
- 不包含写幂等元数据 `create_request_key`、`create_request_hash`（属于写请求控制，不是任务领域状态快照）；不包含事件 id/task_snapshot_hash/event_hash；
- 字段类型/UTC 时间/状态终态时间一致性按任务领域规则校验；空 `due_at/completed_at/cancelled_at` 用明确空字符串表示，不省略键；
- `task_snapshot` 以规范 JSON 存储（UTF-8、键排序、无多余空白、显式 null、拒绝 NaN/Infinity）；`task_snapshot_hash = "sha256:" + sha256(UTF-8(task_snapshot)).hexdigest()`；
- 事件哈希：`event_hash = "sha256:" + sha256(UTF-8(canonical_json(event_payload))).hexdigest()`；`event_payload` 固定包含 `event_hash_version: "task-event/1"`、`owner_id`、`task_id`、`event_type`、`actor`、`from_status`、`to_status`、`changes`（解析后的规范 JSON 值）、`reason`、`task_version`、`request_key`、`request_hash`、`occurred_at`、`task_snapshot_hash`；**排除** `event_hash` 自身及自增 `id`；缺失/未知/错误类型字段按损坏处理；
- 写入：每次成功 create/update/status，在任务状态更新后、同一事务内生成完整任务快照及 `task_snapshot_hash`、`event_hash`，与任务行一起提交；事件表只追加；
- 查询/校验：每条事件独立解析 `task_snapshot`，校验 schema/字段/时间/状态一致性，重算 `task_snapshot_hash` 与 `event_hash`，并验证 `snapshot.id == task_id`、`snapshot.owner_id == owner_id`、`snapshot.version == task_version`、`snapshot.status == to_status`；不一致/JSON 非法/哈希错误 → `EVENT_CORRUPT`/corrupt，不猜测、不修补。历史版本不再依赖当前 `personal_tasks` 行即可验证；当前任务行仅作为最新当前投影，不用于覆盖历史快照。
- `PersonalTaskEvent` 可包含解析后的 `task_snapshot`（或 snapshot 对象）供只读查询展示；`CorruptEventRef` 说明损坏原因（JSON/snapshot/hash/字段/owner/version 等）。

### 2.2 C-02：查询游标 HMAC 完整性保护（替换 v0.2 §3.6.2 游标格式）

- 游标不得使用未签名 `base64url(canonical_json)`；统一格式：
  ```text
  v1.<base64url(canonical_payload)>.<base64url(hmac_sha256(key, "task-event-cursor-v1." + canonical_payload))>
  ```
- `canonical_payload` 至少绑定：`cursor_version="v1"`、`owner_id`、`task_id`、规范化过滤条件（`since`/`until`/`event_types`/`actor`/`limit`）、`snapshot_high_water_id`、`last_scanned_id`；规范 JSON 规则同上。
- **密钥配置**：`PersonalTaskEventQuery` 必须接收显式 `cursor_hmac_key`（字节串/密钥提供器，至少 32 字节）；禁止硬编码默认密钥、禁止从真实数据库读取/写入密钥。密钥轮换会使旧游标校验失败并返回明确 `TASK_QUERY_VALIDATION_ERROR`（可带原因 `CURSOR_SIGNATURE_INVALID`），不静默接受/重置分页；不引入数据库表存密钥。
- 校验：解析格式、base64url、规范 JSON、HMAC（常量时间比较）全部通过后才使用游标；签名失败、格式错误、字段缺失、owner/task/过滤条件/高水位/`last_scanned_id` 不一致/越界、`limit` 非法均拒绝 `TASK_QUERY_VALIDATION_ERROR`，不执行查询、不泄露其他 owner 数据。
- 签名只保护游标完整性，不代替 owner 权限检查；每次查询仍必须用 SQL + 业务校验 `owner_id` 与 `task_id` 归属。

### 2.3 C-03：损坏事件与过滤/分页/outcome 规则统一（替换 v0.2 §3.6.1/§3.6.2 中过滤与 result 语义）

**扫描与过滤顺序（必须）**：
1. 先按 `owner_id + task_id` 校验任务归属；不存在/跨 owner → `TASK_NOT_FOUND`。
2. 在 `id > last_scanned_id AND id <= snapshot_high_water_id` 的原始事件序列上按 `id ASC` 扫描；**先校验每条原始事件的字段、JSON、快照/哈希、owner/task 关联、时间等完整性**。
3. 合法事件再应用业务过滤条件（`since`、`until`、`event_types`、`actor`）；满足条件进入 `events`，不满足的合法事件只计为过滤跳过（不进入 `events`、不算损坏）。
4. 损坏事件无论其损坏字段是否会导致过滤条件无法判断，都进入 `corrupt`；不得因先按 `event_type`/`actor`/`occurred_at` SQL 过滤而让损坏行静默消失；“无法判断是否匹配过滤”本身即报告损坏。
5. `last_scanned_id` 始终推进到最后一条**已扫描的原始事件 id**（包括损坏行、过滤跳过行），不是最后一条正常返回事件 id；损坏行不导致重复读取或游标卡死。
6. `limit` 限制返回的正常事件数量（1–200）；达到 `limit` 个正常事件或到达高水位/末尾后停止扫描；下一游标编码最后扫描 id，未扫描的后续行（含损坏行）在下一页处理；不会重复或遗漏。

**结果与计数**：
- `PersonalTaskEventPage` 字段更新为：`outcome`（`FOUND|TASK_NOT_FOUND|EVENT_NOT_FOUND`）、`task_exists: bool`、`events`、`corrupt`、`next_cursor`、`scanned_count`（原始扫描行数）、`valid_count`（返回的正常事件数）、`corrupt_count`（损坏行数）、`filtered_out_count`（合法但被过滤跳过数；`scanned_count = valid_count + corrupt_count + filtered_out_count`）、`readonly: true`。
- `outcome` 定义：
  - `task_exists=false` → `TASK_NOT_FOUND`；
  - 任务存在且 `valid_count > 0` → `FOUND`；
  - 任务存在、`valid_count == 0`、`corrupt_count > 0` → **仍返回 `FOUND`**（用非空 `corrupt` 明确表达异常，禁止把损坏数据伪装成“不存在”或空正常页）；
  - 任务存在、`valid_count == 0`、`corrupt_count == 0` → `EVENT_NOT_FOUND`（包括无事件或所有合法事件均被过滤跳过；`task_exists=true`，`events/corrupt` 空，`next_cursor` 按扫描结果）。
- `get_event` 延续四结果 `FOUND|TASK_NOT_FOUND|EVENT_NOT_FOUND|EVENT_CORRUPT`；单条事件损坏必须返回 `EVENT_CORRUPT` + 中性原因 + 仅标识信息；查询绝不调用写接口、绝不修复事件/快照/任务。
- 分页计数、快照高水位、损坏扫描连续性（如 18、19 损坏、20 正常）纳入 C10 必测；游标签名纳入 C10 必测。

### 2.4 C-04：创建幂等重放返回语义与 `request_key` 空值区分（替换 v0.2 §3.5 对应条款）

- **创建幂等重放**：同 `(owner_id, create_request_key)` 且 `create_request_hash` 相同（之后任务可能已被后续更新为其他状态）：
  - 返回**当前任务状态**（`TaskWriteResult.task` 为最新当前投影，不是原始创建时状态）；
  - `replayed=True`，`event_id` 为原始创建事件 id（可用于追溯 `TASK_CREATED` 的 `task_snapshot`）；
  - 不新增任务、不新增事件、不更新任务；零写入；
  - 若调用方需要原始创建时结果，应读取 `TASK_CREATED` 事件的 `task_snapshot`，不得把当前任务误称为原始创建快照。
- 同 key 不同 `create_request_hash`：`TASK_IDEMPOTENCY_CONFLICT`，零写入。
- `request_key` 空值区分：
  - `request_key=None`：明确表示**不启用本次写幂等**（不自动生成 key、不写幂等作用域；无 key 的重复请求可能产生新事件，由调用方承担）；
  - `request_key=""`、纯空白或格式非法：**拒绝** `TASK_VALIDATION_ERROR`，不得当作 `None` 或静默生成 key；
  - 合法 key 格式与 B 一致（8–128 ASCII 字符，首字符字母/数字，后续允许 `[A-Za-z0-9._:-]`）；创建/更新/状态均遵守；`create_request_key` 字段只在合法非空 key 时写入。
- 更新/状态幂等继续按 v0.2 及以下修订：作用域 `(owner_id, task_id, request_key)`；同 key 同 hash 的重放必须满足当前 `version == event.task_version == expected_version + 1`，否则 `TASK_VERSION_CONFLICT`（不允许用幂等重放绕过版本冲突/覆盖较新数据）；同 key 不同 hash 为 `TASK_IDEMPOTENCY_CONFLICT`。

### 2.5 C 补充：`update_task` 无实际变化处理

- `update_task` 接收非空 `changes`（空对象/未知键/校验失败按 `TASK_VALIDATION_ERROR` 拒绝）；
- 在通过 owner/task 校验、幂等检查与正常乐观版本检查（无既有同 key 事件时 `expected_version == current.version`）后，将请求 changes 规范化并与当前任务字段比较：
  - **没有任何实际字段变化**（规范化后新旧值完全相同）：返回明确结果 `outcome="NO_CHANGES"`、`code="TASK_NO_CHANGES"`（`TaskWriteResult`），`task` 为当前任务投影，`replayed=False`、`event_id=None`；零写入、零事件、不增加 version/不更新 updated_at；不得把它记为成功更新事件；
  - 有实际变化：正常单事务更新任务、version+1、写 1 条 `TASK_UPDATED` 事件；
- 若存在同 key 既有事件，先按幂等/版本规则处理（重放或冲突），不落入无变化分支；
- `change_task_status` 同状态仍属于 `TASK_INVALID_TRANSITION`（不是 no-op 更新）；无变化规则只适用于 `update_task`。

### 2.6 C 测试契约更新（替换 v0.2 §3.7 对应条目；其余 C 条目继续有效）

| ID | 场景（v0.3 修订） | 必须断言 |
|---|---|---|
| C1 | 创建并重启查询 + 历史快照 | 新建任务可在新 Store/重开数据库按 ID/owner/status 查询；字段/UTC 时间/version/终态时间正确；创建事件与任务同事务存在；事件含完整 `task_snapshot`，可独立重算 `task_snapshot_hash`/`event_hash` 并匹配任务快照 |
| C2 | 状态机全矩阵 + 无变化更新 | 4×4 矩阵所有合法边成功各写 1 事件；所有禁止边（含终态、同状态、CANCELLED→OPEN）抛 `TASK_INVALID_TRANSITION` 零变化；未知状态校验失败；`update_task` 新旧值完全相同返回 `outcome=NO_CHANGES`/`TASK_NO_CHANGES`、零版本/零事件/零写入；有变化才 version+1 并写事件 |
| C3 | 乐观并发与幂等作用域/重放语义 | 旧 `expected_version` 冲突零写入；创建同 `(owner_id, create_request_key)` 同 hash 重放返回**当前任务投影**、`replayed=True`、原创建 `event_id`、零新事件/零更新；不同 hash 冲突；任务后续修改后创建重放仍返回当前状态，不冒充原始快照（原始快照查 TASK_CREATED.task_snapshot）；更新/状态同 `(owner_id,task_id,request_key)` 同 hash 仅在 `current.version == event.task_version == expected_version+1` 时重放，否则 `TASK_VERSION_CONFLICT`；不同 hash 冲突；`request_key=None` 不启用幂等，`""`/空白/非法 key 拒绝，二者不混用 |
| C4 | 任务写入原子性 | 任务 INSERT/UPDATE 与事件 INSERT（含 `task_snapshot`）之间故障注入：两表全部回滚；无任务已变事件缺失/事件存在任务未变；提交失败不更新 version/终态时间 |
| C5 | 领域隔离 | personal_tasks/events 与 learning_tasks/learning_task_events 互不串；learning_tasks 结构与行零修改；普通知识检索不返回任务；创建任务不写 knowledge_nodes/evidence；M4 调度不受影响 |
| C6 | 只读与 owner 隔离（DB+业务） | 只读拒绝创建/更新/状态；不同 owner 读写/事件均不可见或零变化；SQL 同时带 owner 条件；事件 owner 与任务 owner 不一致判 corrupt/不一致而非正常返回；真实库哈希不变 |
| C7 | 事件完整性、快照与哈希 | 每个成功变更恰 1 条事件；actor/owner/from/to/changes（仅变化字段）/reason/occurred_at/task_version/task_snapshot/task_snapshot_hash/event_hash 与任务历史快照一致；每版快照可独立解析重算；失败无伪事件；事件不可 update/delete |
| C8 | 审计边界 | 独立 `PersonalTaskEventQuery` 可查事件；A4 `AuditQuery v1` 不返回/不误标 personal_task，既有 A4 基线行为不变；`AuditSource` 不扩展；不实现 AuditQuery v2 |
| C9 | 独立查询三类差异/损坏快照 | 不存在/跨 owner → `TASK_NOT_FOUND`；任务存在但无 event → `EVENT_NOT_FOUND`；事件 JSON/字段/snapshot/snapshot_hash/event_hash/owner/version 损坏 → `EVENT_CORRUPT`/corrupt，不混用、不泄露跨 owner；损坏事件仍可被扫描并报告 |
| C10 | 过滤、损坏行与分页连续性、游标完整性 | 先扫描原始事件校验再应用过滤器；构造损坏 event_type/actor/time/changes/snapshot/hash 行，任何过滤条件下损坏行都进入 `corrupt` 不消失；正常事件按过滤返回；无正常事件但 corrupt 非空时 outcome=FOUND；无正常无损坏为 EVENT_NOT_FOUND；keyset 游标绑定 owner/task/过滤/快照高水位/last_scanned_id 且 HMAC 签名验证；篡改任意字段/签名/跨 owner/task/过滤不匹配均 `TASK_QUERY_VALIDATION_ERROR`；损坏行推进到最后扫描 id（18、19 损坏、20 正常后下一页从 20 后继续），多页无重复/漏读/卡死；首屏后新增事件不进入快照分页；scanned=valid+corrupt+filtered_out 计数正确；查询不写/不修复 |
| C11 | 任务并发与重复请求 | 两连接竞争同任务同版本仅一个成功、另一个 `TASK_VERSION_CONFLICT` 零写入；并发创建同 owner+key 仅一个任务/事件；并发更新同 `(owner_id,task_id,request_key)` 不产生第二条事件；重复请求重放零新事件；更新重放不能绕过版本冲突/覆盖较新数据；无变化 update 不产生事件/版本 |
| C12 | 任务崩溃矩阵与只读恢复 | 任务行 INSERT/UPDATE 后、事件 INSERT（含快照）后、COMMIT 前后故障/崩溃：提交前全回滚；提交后任务与事件/快照同在且哈希一致；重试幂等不重复事件；恢复只读检查不补事件/不修复任务/不写真实库 |

---

## 3. 权限边界、基线保持与下一步

### 3.1 当前权限边界

| 事项 | 状态 |
|---|---|
| D3 第二批设计 v0.3（本文件） | 提交 B 设计冻结审查（C 暂缓冻结，待 B 完成实现与验收） |
| B 实现与 schema v10 迁移 | 尚未批准 |
| C 实现与 schema v11 迁移 | 尚未批准；C 继续设计阶段，不提前建表/写代码 |
| 真实研究库写入/迁移 | 禁止；继续只读 |
| M4 learning_tasks 改造 | 不在范围内 |
| A4 v1 修改 | 不在范围内 |
| D3 第三批及其他扩展 | 未授权 |

### 3.2 必须保持的基线

- 真实研究库：SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`、`schema_version=7`、`knowledge_events=84`、`knowledge_proposals=0`、`knowledge_nodes=42`；不迁移、不写入、不新增表。
- D3 第一批/F1/F2 冻结文件与测试基线不变（F2 16 passed in 1.32s、全量 422 passed in 80.95s 为冻结记录基线；后续实现阶段测试必须使用独立临时库并重新提供真实库只读核验）。
- 本轮仅修订设计：未创建 B/C 业务模块、未修改 `memory/database.py`、未创建/迁移 schema v10/v11、未修改既有测试/真实库。

### 3.3 下一步门禁

1. 等待用户对 `D3_BATCH2_DESIGN_v0.3.md` 做 B 设计冻结审查；通过前不写 B 业务代码、不执行 schema v10 迁移。
2. B 设计冻结后独立审查 B1–B12（含 B11-A/B11-B）契约测试实现方案；通过后再批准 B 代码实现与临时库 schema v10 迁移。
3. B 实现、临时库迁移、独立验收通过并冻结后，再进入 C 设计冻结审查与 C1–C12 契约审查；C 实现与 schema v11 仍未授权。
4. 任何阶段不得提前创建 C 表/代码，不得迁移或写入真实研究库。
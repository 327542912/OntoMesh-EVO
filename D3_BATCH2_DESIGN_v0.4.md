# D3_BATCH2_DESIGN_v0.4

## M6-D3 第二批 B 会话持久化设计定点修订 v0.4

日期：2026-12-23  
状态：**B 设计修订稿（待冻结审查）；C 设计继续暂缓冻结；未批准 B/C 实现、B1–B12 测试实现、schema v10/v11 迁移；真实研究库只读、未写入**。  
依据：用户对 `D3_BATCH2_DESIGN_v0.3.md` 的 B 设计审查意见（B 有条件通过，暂不冻结）：保留 v0.3 架构与事务设计，仅定点修订 B-R1、B-R2、B-R3 及两项补充；不重写 v0.3，不进入 C 实现。

> **修订基线**：`D3_BATCH2_DESIGN_v0.2.md` + `D3_BATCH2_DESIGN_v0.3.md`。本文件仅替换/补充下列 B 条款；三者中未被 v0.4 明确替换的条款继续有效。C 部分仍以 v0.2 + v0.3 为暂缓设计基线，本文件不改 C 结构。  
> 本轮仅设计修订：未改业务代码/测试/`memory/database.py`/schema，未迁移或写入真实研究库。真实库基线：SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`，schema_version=7，events=84，proposals=0，nodes=42。

---

## 1. B-R1：`request_hash` 纳入实际历史投影身份（替换 v0.3 §1.2/§1.3 对应条款）

### 1.1 `TurnRequestIdentity` 增补字段

`TurnRequestIdentity`（schema 升级为 **`turn-request/2`**；v0.3 所列字段全部保留）新增必填字段：

| 字段 | 类型/约束 | 含义 |
|---|---|---|
| `history_projection_hash` | 合法 `sha256:<64hex>` | 本次**实际注入模型上下文**的历史轮次投影的规范 SHA-256；无历史时为固定空投影哈希 |

`history_projection_hash` 计算契约：

- 投影对象 schema 固定为 `history-projection/1`：
  ```json
  {
    "projection_version": "history-projection/1",
    "turns": [
      {"turn_id": "turn_...", "turn_index": 1, "content_hash": "sha256:..."},
      {"turn_id": "turn_...", "turn_index": 2, "content_hash": "sha256:..."}
    ]
  }
  ```
- `turns` 恰好是本次真正注入模型消息的历史轮次，按 `turn_index` 升序；仅包含 `turn_id`、`turn_index`、`content_hash` 三个字段；不包含 user/assistant 文本副本、动态 memory_data 块、system prompt、当前 query、被窗口截断未注入的旧 turn；
- 无历史时 `turns=[]`，仍计算该空投影的 `sha256:<64hex>`；
- 哈希：`history_projection_hash = "sha256:" + sha256(canonical_json_v1(projection)).hexdigest()`（序列化契约见 §3）；
- `request_hash = "sha256:" + sha256(canonical_json_v1(identity)).hexdigest()`；`identity` 必须包含 `hash_version="turn-request/2"`、v0.3 的全部字段及本节 `history_projection_hash`；**继续不包含**模型生成结果、检索结果集合、动态 memory 块、当前知识库状态、`turn_index`/`turn_id`/`created_at`（历史投影的标识已由 `turns` 经 `history_projection_hash` 纳入）。

### 1.2 同一只读快照取得 session 序号与历史投影

新增/冻结 `SessionStore.load_history_snapshot` 只读入口（后续实现名称可同名），在**同一个 SQLite 只读事务/一致性快照**内完成 session 读取、完整 turn 验证、有效后缀与窗口截取、投影哈希计算，返回：

```python
HistorySnapshot(
    session_id,
    owner_id,
    session_status,                 # ACTIVE / ARCHIVED
    session_last_turn_index,        # 与本次历史读取同一快照的 session.last_turn_index
    turns,                          # 实际注入模型的历史完整轮次（升序）
    history_projection_hash,        # 上述 turns 的规范投影哈希
    degraded,
    degradation_reason,
    first_invalid_turn_index,       # 继承 v0.3 诊断字段
    validated_suffix_start,
    validated_suffix_end,
    observed_max_turn_index,
)
```

- Runtime **不得**先调用 `get_session` 再单独调用 `load_turns` 拼接上下文；必须从同一个 `HistorySnapshot` 取得 `turns`、`history_projection_hash` 和 `session_last_turn_index`；
- `expected_last_turn_index` 的正常对话取值必须来自该快照的 `session_last_turn_index`（见 §2.5）；投影哈希只覆盖实际注入的 `turns`（窗口截断发生于计算之前）；
- 读取不写库、不修复、不补造；session owner 校验在快照事务内完成。

### 1.3 幂等重试使用原请求身份，不按新历史重算

- `TurnRequestIdentity` 在请求开始时由 `HistorySnapshot` 和请求配置通过共享函数生成，得到不可变 `request_hash`；Runtime 在等待模型/提交阶段保存该次请求的 `(request_key, request_identity, request_hash, expected_last_turn_index)`；
- 网络超时、提交结果不明确的**同一请求重试**必须复用原请求身份/`request_hash`（不按当前 session 新历史重新计算），否则无法区分“原请求重试”和“新请求误复用 key”；
- 新的请求即使复用相同 `request_key` 和相同 query，也必须基于当前最新 `HistorySnapshot` 重新计算 `TurnRequestIdentity`；若 session 已新增 turn 导致实际历史投影不同，则 `history_projection_hash` 不同 → `request_hash` 不同 → 同 key 命中时返回 `IDEMPOTENCY_KEY_CONFLICT`，不得重放旧 turn；
- 动态 memory 内容继续不进入 `request_hash`；只有实际注入的历史上下文身份进入 `history_projection_hash`。

---

## 2. B-R2 与补充 2：幂等优先顺序、并发唯一冲突与 Runtime expected index

### 2.1 `append_turn` 签名（替换 v0.3 §1.1 签名）

```python
append_turn(
    session_id,
    owner_id,
    query,
    answer_result,
    *,
    request_key: str,
    request_identity: TurnRequestIdentity,       # turn-request/2，含 history_projection_hash
    expected_last_turn_index: int | None = None,
) -> TurnAppendResult
```

`request_hash` 由共享函数从 `request_identity` 计算并在 Store 内校验一致性；禁止 Store 使用当前 session 历史重算 `request_hash`。

### 2.2 冻结事务内步骤顺序（替换 v0.3 §1.1 并发表下的事务步骤）

在 `BEGIN IMMEDIATE` 写事务内严格按以下顺序执行：

1. 校验 `request_key` 格式、`request_identity` 字段/类型/schema 版本（含 `history_projection_hash` 格式）、`request_hash` 与 identity 一致性、`expected_last_turn_index` 类型；
2. 查询 session 并校验存在性与 `owner_id`（失败统一 `SESSION_NOT_FOUND`）；
3. 查询同 `(session_id, request_key)` 既有 turn：
   - 存在：先按 §2.4 验证该 turn 持久化完整性（字段、`content_hash`、确定性 `ASSISTANT_ANSWER` 事件、session/owner 关联）；验证失败 → **`TURN_INTEGRITY_ERROR`**（带中性原因，不写库）；
   - 验证通过后比较 `stored.request_hash` 与本次 `request_hash`：
     - 相同 → 返回既有 turn，`replayed=True`，事务不做任何写入（此分支**优先于** ARCHIVED 检查和 expected index 检查）；
     - 不同 → `IDEMPOTENCY_KEY_CONFLICT`，零写入；
   - 不存在：继续；
4. 检查 session 状态：`ARCHIVED` → `SESSION_ARCHIVED`，零写入；
5. 仅对真正的新请求（无同 key turn）检查 `expected_last_turn_index`（若提供）：与当前 `session.last_turn_index` 不等 → `TURN_SEQUENCE_CONFLICT`，零写入；
6. 计算下一个 `turn_index`：`expected=None` 时用事务内当前 `last_turn_index + 1`；`expected` 提供时用 `expected + 1`（已保证等于当前 +1）；
7. INSERT turn（含按 §1.4 规范计算的 `content_hash` 等完整字段）；
8. UPDATE session 的 `last_turn_index`、`updated_at`（title 不变）；
9. INSERT 确定性主键 `evt_ans_<turn_id>` 的 `ASSISTANT_ANSWER` 事件（字段/绑定按 v0.3 §1.4.2）；
10. COMMIT；任一步失败/回滚则零持久变化。

明确优先级：**同 key 同 hash 重放 > 同 key 不同 hash 冲突 > ARCHIVED 检查 > expected index 检查**。因此请求 A 已提交 `turn_index=5` 后，携带原 `request_key`、原 `request_hash`、旧 `expected_last_turn_index=4` 的重试走第 3 步直接重放原 turn，不得误报 `TURN_SEQUENCE_CONFLICT`。

### 2.3 唯一约束/并发冲突的确定性恢复（替换 v0.3 §1.1 唯一索引兜底描述）

若 INSERT（turn 唯一约束、事件主键约束或其他唯一约束）冲突：
1. 回滚整个失败事务（不留下部分 turn/session/event）；
2. 重新开启只读/新事务，按 §2.2 第 3 步重新查询同 `(session_id, request_key)` 既有记录：
   - 存在且完整性校验失败 → `TURN_INTEGRITY_ERROR`；
   - 存在且 `stored.request_hash == request_hash` → 返回既有完整 turn，**`replayed=True`**；
   - 存在且 hash 不同 → `IDEMPOTENCY_KEY_CONFLICT`；
   - 不存在 → 属于真正的序号竞争，返回 `TURN_SEQUENCE_CONFLICT`（零写入）；
3. **不得把所有唯一约束冲突简单转换为 `TURN_SEQUENCE_CONFLICT`**；同 key 同 hash 的竞争失败方必须按重放返回，而非冲突或错误。

### 2.4 补充 1：幂等命中和重放必须验证持久化完整性

- `find_turn_by_request(session_id, owner_id, request_key, request_hash)` 与 `append_turn` 的既有 key 分支共用 **同一个 `verify_turn_complete(conn, session, turn)` 校验函数**（与 `load_history_snapshot` 使用的单 turn 完整性检查同源）：
  - turn 字段类型/枚举/必填项/JSON 子字段/UTC 时间合法；
  - 按 §1.4 重算 `content_hash` 匹配；
  - `turn.session_id == session.id`、owner 匹配；
  - 以 `assistant_answer_event_id(turn.id)` 精确主键查询唯一事件且事件字段/actor/target/created_at/payload 绑定字段（`session_id/turn_id/turn_index/turn_content_hash/persisted`）完全一致；
- 完整性失败必须返回明确 **`TURN_INTEGRITY_ERROR`**（包含中性原因如 `EVENT_MISSING`/`EVENT_MISMATCH`/`HASH_MISMATCH`/`INVALID_FIELD`，不泄露其他 owner 内容）；
- 不得把损坏记录当作 `None`（否则 Runtime 会错误重新生成并尝试写入），不得重放损坏 turn，不得覆盖/修补损坏行；`find_turn_by_request` 仍保持只读、不写事件、不改 session、不调用模型；
- 仅当记录存在且完整才比较 hash 并返回重放/`IDEMPOTENCY_KEY_CONFLICT`。

### 2.5 补充 2：Runtime 正常对话必须携带历史快照的 expected index

- Store 层保留 `expected_last_turn_index=None` 的串行追加模式（用于明确不需要乐观并发控制的内部写入/测试）；
- **Runtime 正常会话对话**凡是依赖已持久化会话历史生成回答，必须在调用模型之前使用 `load_history_snapshot` 取得的 `session_last_turn_index` 作为 `expected_last_turn_index` 传入 `append_turn`；不得省略为 `None`，不得从另一个较早/较晚的连接读取该值；
- 若模型生成期间其他请求已提交，新请求的 `append_turn` 返回 `TURN_SEQUENCE_CONFLICT` 零写入；Runtime **不得自动重新调用模型**，由调用方决定是否重新读取上下文并以新请求重新发起（推荐新 `request_key`；同一旧 key 用新历史重算会触发 `IDEMPOTENCY_KEY_CONFLICT`）；
- 原请求超时重试仍按 §1.3/§2.2 使用原请求身份与原 expected index，优先重放已提交 turn，不触发模型重调。

### 2.6 B11-B 并发断言收紧（替换 v0.3 B11-B）

`B11-B` 必须分别断言：
1. 两连接同 session、**不同 request_key**、相同 expected index：仅一个成功；另一个 `TURN_SEQUENCE_CONFLICT` 零写入；
2. 两连接同 session、**同 request_key、同 request_hash（同 identity）**并发（无论是否携带相同旧 expected index）：数据库只产生 1 条 turn、1 条事件、session 仅推进一次；**失败方最终必须得到 `replayed=True` 且返回同一 turn**（不得接受“或冲突”的宽松允许）；
3. 同 request_key、不同 request_hash：返回 `IDEMPOTENCY_KEY_CONFLICT`，零额外写入；
4. 若同 key 命中损坏 turn（事件缺失/哈希错）：返回 `TURN_INTEGRITY_ERROR`，不得重放、不得当作不存在重新创建。

---

## 3. B-R3：`canonical_json_v1` 跨实现确定性序列化契约（替换 v0.2/v0.3 所有“规范 JSON”引用）

所有 B 哈希（`request_hash`、`history_projection_hash`、`content_hash`）与 B 的 DB JSON 验真统一使用同一实现，建议模块 `cognitive/canonical.py`；后续阶段如需规范序列化也应复用该实现：

```python
canonical_json_v1(value) -> bytes
parse_json_strict_v1(text: str | bytes) -> value
```

冻结规则：

1. **JSON 值域**：仅允许 `null`、`bool`、整数（Python `int`，排除 `bool`）、字符串、数组（list/tuple 按序）、对象（字符串键 dict）。**禁止 float（包括整数值的 `1.0`、`-0.0`、指数形式）**；禁止 `NaN`/`Infinity`/`-Infinity`；禁止 bytes、日期对象、自定义对象、非字符串键。遇到即 `CANONICAL_UNSUPPORTED_TYPE`，不做隐式转换。
2. **对象**：键按 Unicode 码点升序排序（与 UTF-8 字节序一致，不做 locale 或 UNC 排序）；键必须互异；重复 JSON 键由 `parse_json_strict_v1` 拒绝（`INVALID_JSON`/`DUPLICATE_KEY`），不得“后者覆盖前者”；空对象输出 `{}`；不排序数组、不排序对象值。
3. **字符串**：必须是合法 Unicode 标量序列；拒绝未配对代理项（U+D800–U+DFFF）与非法 UTF-8；**不做 NFC/NFD 或其他 Unicode 规范化**；不转义非 ASCII 字符，直接输出 UTF-8 字节（不使用 `\uXXXX` 表示中文/emoji 等）；必需转义仅：`"`→`\"`、`\`→`\\`、U+0008→`\b`、U+0009→`\t`、U+000A→`\n`、U+000C→`\f`、U+000D→`\r`，其余 U+0000–U+001F 使用小写十六进制 `\u00xx`；`/` 不转义；U+2028/U+2029 不转义。
4. **数字**：仅整数，输出最短十进制表示，无 `+`、无前导零、负数为 `-` 加绝对值，零固定为 `0`（不存在整数负零）；布尔严格输出 `true`/`false`，不与 0/1 混用。由于 float 全部拒绝，不存在整数/浮点或负零歧义。
5. **空白与分隔符**：无任何非必要空白；数组 `[...]` 元素用 `,`；对象 `{...}` 键值用 `:`、成员用 `,`；UTF-8 编码、无 BOM；输出字节末尾无换行。
6. **缺失与 null**：所有哈希 payload 先做 schema 必填字段/类型校验；缺失字段一律 `INVALID_FIELD`，不得补 null 或空值后继续序列化；schema 明确允许 null 的字段保留显式 `null`。未知字段按各 schema 的“必须且仅必须”规则拒绝，不忽略。
7. **严格解析**：`parse_json_strict_v1` 拒绝重复键、尾随内容、非标准数字、float、NaN/Infinity、非法 UTF-8/代理项；DB 中 JSON 列验证必须使用此解析器而非宽松 `json.loads`。
8. **时间**：所有参与哈希/比较/存储的 UTC 时间统一规范化为 `YYYY-MM-DDTHH:MM:SS.ffffffZ`（固定 6 位小数秒，UTC，末尾大写 `Z`；如 `.000000Z`）；输入须为带时区（`Z` 或合法偏移）的 RFC3339，转换为 UTC 后再固定精度，拒绝无时区、非法日期、闰秒（秒=60）、越界年份/时区；`created_at` 在 turn 与 `ASSISTANT_ANSWER` 事件中使用同一规范化字符串。
9. **哈希**：`"sha256:" + sha256(UTF-8 canonical bytes).hexdigest()`，小写 64 位十六进制；失败不返回可替代哈希。
10. **测试契约**：必须包含固定测试向量覆盖：键排序与嵌套、中文/emoji 直出 UTF-8、控制字符转义、空历史投影哈希、重复键拒绝、float/NaN/Infinity/非字符串键拒绝、孤立代理项拒绝、无 Unicode 自动归一化、UTC 时间固定 6 位小数秒；Runtime、Store、`find_turn_by_request`、`content_hash` 必须调用同一 serializer，禁止第二套实现。

`content_hash` 的 payload 字段集合/排除项仍按 v0.3 §1.4.1，不因本文件增删字段；其中 `content_hash` 自身不参与，JSON 子字段（数组/version_map）在严格解析后按本契约重算，`version_map` 只允许本契约支持的值域且不得含 float。

---

## 4. B 测试契约增量（不新增 B1–B12 编号，并入对应条目）

| 对应条目 | 新增/收紧断言 |
|---|---|
| B2 | `find_turn_by_request` 命中但事件缺失/哈希错误 → `TURN_INTEGRITY_ERROR`（不是 None）；同 key 同 hash 且完整才返回 turn；不写库/不调模型；原请求成功提交后，携带原 `request_key`/原 `request_hash`/旧 `expected_last_turn_index` 重试 → 幂等重放优先，返回原 turn 且 `replayed=True`，不误报 `TURN_SEQUENCE_CONFLICT`；新请求复用同 key 但由最新历史投影重算 hash → `history_projection_hash` 变化 → `IDEMPOTENCY_KEY_CONFLICT`；核对 `history_projection_hash` 覆盖实际注入 turn 的 `turn_id/turn_index/content_hash` 且不含动态 memory |
| B8 | 事件结构、`content_hash`、session/turn_index 校验使用 `verify_turn_complete` 同源；非法 JSON（重复键、float、非法代理项、非法时间）均判无效并 degraded，不补值、不忽略 |
| B11-B | 同 key 同 hash 并发（无论是否携带相同旧 expected index）：仅产生 1 turn/1 事件/1 次 session 推进；**失败方最终必须得到 `replayed=True` 且返回同一 turn**，不得仅写“重放或冲突”；不同 key 同 expected 仅一个成功，另一个 `TURN_SEQUENCE_CONFLICT` 零写入；同 key 不同 hash → `IDEMPOTENCY_KEY_CONFLICT`；同 key 命中损坏 turn → `TURN_INTEGRITY_ERROR`，不得重放或重新创建 |
| B12 | Runtime 正常对话必须从 `HistorySnapshot` 传 `expected_last_turn_index`；并发下其他请求先提交时，本请求 `TURN_SEQUENCE_CONFLICT` 零写入且**不自动重调模型**；重新读取新快照后新请求可提交；原请求超时重试使用原身份优先重放。另测试 `canonical_json_v1` 固定向量（键排序、中文/emoji 直出、控制字符转义、空投影哈希、重复键拒绝、float/NaN/非法代理项拒绝、无 Unicode 归一化、UTC 固定 6 位小数秒）及 `request_hash`/`history_projection_hash`/`content_hash` 共用同一实现、重算一致 |

> 说明：以上断言为 v0.4 必测增量，纳入现有 B1–B12 契约；不改变既有 B11-A/B11-B 拆分，也不以减少断言的方式维持编号表面完整。

---

## 5. 权限边界与下一步

| 事项 | 状态 |
|---|---|
| D3_BATCH2_DESIGN_v0.4.md | 提交 B 设计冻结审查（仅设计修订） |
| B 业务代码 / B1–B12（含新增断言）测试实现 | 未批准 |
| schema v10 迁移 | 未批准；设计方向保留，不得执行 |
| schema v11 / C 实现 | 未批准；C 暂缓冻结 |
| 真实研究库 | 只读，不迁移、不写入；基线保持 v7、events=84、proposals=0、nodes=42、SHA256 `e4a1759b…b2bad` |
| D3 第三批及其他扩展 | 未授权 |

下一步：等待用户对 `D3_BATCH2_DESIGN_v0.4.md` 做 B 设计冻结审查；冻结通过后才进入 B1–B12 契约测试实现方案独立审查；测试方案通过前不写业务代码、不执行 schema v10 迁移。
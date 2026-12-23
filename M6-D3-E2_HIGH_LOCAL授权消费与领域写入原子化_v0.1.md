# M6-D3-E2：HIGH_LOCAL 授权消费与领域写入原子化 v0.1

日期：2026-12-22
范围：D3-E2（仅 HIGH_LOCAL / INTERNAL_DB 本地工具的执行事务、授权消费、领域写入/持久事件原子提交、精确重放与故障恢复）
状态：**E2 实现完成，待评审**；D3-F1/F2、D3 第二/三批、会话持久化、个人任务、个人偏好均未实现。

## 1. 范围与边界

本轮严格按 E1 评审批准的范围执行：

- 仅实现 HIGH_LOCAL / INTERNAL_DB 本地工具的执行入口与领域写入原子化；
- 授权读取、绑定校验、执行者/scope 校验、消费授权、领域状态写入、持久领域事件写入必须处于**同一个 WriteUnit / 同一个连接**；
- 支持同一执行请求的精确重放、重复执行拒绝、并发同 token、提交前故障回滚、提交成功后响应丢失恢复；
- 只读数据库在执行入口最早阶段拒绝，不打开写事务、不消费/撤销凭证、不调用 handler；
- 在临时库完成故障注入、真实子进程崩溃、真实 SQLite 双线程并发与全量回归测试；
- 不修改真实研究库。

本轮明确**未做**：

- 未修改 `memory/database.py` 与 `cognitive/tool_authorization.py`（E1 已冻结，schema 仍为 v9）；
- 未实现 HIGH_EXTERNAL、MEDIUM preview/confirm 或 LOW 工具执行；只批准 HIGH_LOCAL，拒绝邮件、外部 API、远程设备等不可由本地 SQLite 回滚的副作用；
- 未修改旧 `assistant/tools.py` 的内存审批路径，未把旧 `ToolRegistry` 接入持久授权执行器；
- 未新增通用审计表或 `AuditSource`，未改变 M6-A/A4 与 M6-B 已冻结契约；
- 未实现 RecoveryInspector（F1）、会话持久化、个人任务、个人偏好，未启动 D3-F1/F2、M6-B4、Qwen、Teacher、GPU 或参数训练。

**核心边界声明：`tool_authorizations.status='CONSUMED'` 只表示授权凭证被消费，不等于执行成功。** E2 的成功结果必须同时有本事务提交的领域结果和持久领域事件证明（见第 3.3 节）。

## 2. 新增/修改文件

| 文件 | 本轮改动 |
|---|---|
| `cognitive/tool_execution.py`（新建，555 行） | `LocalToolDescriptor`、`AuthorizedToolExecutor`、HIGH_LOCAL 异常、内置 `deprecate_node` 工具描述/事务 handler/重放 lookup |
| `cognitive/node_manager.py` | 新增 `deprecate_for_execution_in_tx(conn, node_id, reason, *, actor, execution_id, approved_by)`；旧 `deprecate`/`_deprecate_in_tx` 未改 |
| `cognitive/service.py` | `OntoMeshMemory.__init__` 挂载 `self.tool_execution = AuthorizedToolExecutor(self)` |
| `tests/test_d3_e2_high_local_execution.py`（新建，963 行） | 17 个测试函数，参数化后 19 项 E2 专项测试 |

未修改 `memory/database.py`、`cognitive/tool_authorization.py`、`assistant/tools.py`、`audit/` 与任何旧冻结报告/测试。

## 3. 执行契约实现

### 3.1 `LocalToolDescriptor` 与注册边界

- frozen dataclass 字段：`name`、`description`、`risk`、`side_effect_scope`、`allowed_executors`、`args_contract`、`arg_validator`、`handler_in_tx`、`lookup_execution`、`version`。
- 构造时强制：`risk == "HIGH_LOCAL"`、`side_effect_scope == "INTERNAL_DB"`（HIGH_EXTERNAL 或其他风险抛出 `ToolRiskNotSupported`）；名称/描述非空；version 正整数；`allowed_executors` 非空、仅允许末尾单个 `*` 通配；`args_contract` 非空且不重复；三个可调用对象必须存在。
- `handler_in_tx` 与 `lookup_execution` 必须可检查签名且包含 `conn, execution_id, args, executor, approved_by`，否则 `ToolDescriptorInvalid`，防止注册非事务绑定或签名不明确的 handler。
- `descriptor_hash` = canonical descriptor 字段（`name/description/risk/side_effect_scope/allowed_executors/args_contract/version`）的 SHA-256；不含 handler 对象。注册/替换 description 或 version 会改变 hash，使旧凭证绑定失败。
- 内置 `deprecate_node`：描述“废弃一个知识节点（不可逆）”，HIGH_LOCAL / INTERNAL_DB，`allowed_executors=("assistant", "user:*")`，参数契约为 `("node_id", "reason")`，版本 1，descriptor_hash 为 `ced8835475cd59dde1bea6f45a676f90373b1e9e62bdc17ceafe89c7bfd040c3`。
- 未注册任何 MEDIUM / HIGH_EXTERNAL / 外部副作用工具。

### 3.2 单一 WriteUnit 与事务顺序

`AuthorizedToolExecutor.execute_authorized(nonce, *, tool_name, args, execution_id, executor="assistant", now=None)`：

1. 入口首先检查 `self.db.readonly`，只读直接抛 `AuthorizationReadOnlyError`，**不会打开任何连接或写事务**；
2. 使用唯一 `with self.db.write_unit() as unit:`（`BEGIN IMMEDIATE`），全部逻辑通过同一个 `unit.conn` 执行；
3. 注册表/参数校验（`ToolNotRegistered` / `ToolArgsInvalid`）；
4. executor 规范化：仅允许 `assistant`、`user`、`user:<非空 id>`，拒绝 `model:*`/`system`/含空白/空值等，按 descriptor 的 `allowed_executors` 校验范围（`ToolExecutorNotAllowed`）；
5. `execution_id` 必须非空字符串并 strip；`now` 按 UTC 校验；
6. 在事务内重新 `SELECT * FROM tool_authorizations WHERE nonce=?`；
7. 状态与绑定检查顺序：
   - `CANCELLED` → `AuthorizationCancelled`；
   - 其他非 `ISSUED/CONSUMED` 状态 → `AuthorizationStateConflict`；
   - `CONSUMED` 与 `ISSUED` 均先计算绑定不匹配字段（`tool_name/risk/side_effect_scope/args_hash/draft_hash/descriptor_hash`），有任一不匹配即 `AuthorizationBindingMismatch(mismatches)`（MEDIUM 凭证带 `risk` 与 `draft_hash` 不匹配，归为绑定错误而不是状态错误）；
   - HIGH_LOCAL 凭证的 `issued_by` 必须是人类 `user[:id]`，否则 `ToolExecutionStateMismatch(AUTHORIZATION_STATE_MISMATCH)`；
8. `ISSUED` 分支：解析 `expires_at`，`now >= expires_at` 抛 `AuthorizationExpired`；随后在同一 conn 内调用 E1 冻结的 `consume_authorization_in_tx(...)`，其条件更新仍为 `WHERE nonce=? AND status='ISSUED'`，并再次校验绑定/状态/过期；确认返回 `status == "CONSUMED"`；
9. 在同一 conn 内调用 descriptor 的 `handler_in_tx(conn, execution_id, args_copy, executor, issued_by)`；handler 不得自行开事务/提交/回滚；
10. handler 返回后验证：`conn.in_transaction` 仍为真（否则 `ToolHandlerTransactionViolation`）；返回 dict 必须显式包含 `domain_result` dict、布尔且互斥的 `domain_changed`/`already_applied`；`domain_changed=True` 时必须返回非空 `event_id`，且该 `event_id` 必须已在本事务的 `knowledge_events` 可查到；
11. 退出 `with` 执行 COMMIT；**只有 COMMIT 成功返回后**才将响应 `committed` 置为 `True` 并返回调用方。任何一步抛异常都会由 WriteUnit 统一 ROLLBACK，授权保持 `ISSUED`、节点/修订/事件均无变化。

内置 `deprecate_node` 的领域实现：

- 节点未废弃：通过 `apply_node_change` 原子更新节点 `DEPRECATED`、写入修订快照（actor=executor、relation_reason=`node_status=DEPRECATED`）并挂起关系，然后写入 `NODE_DEPRECATED` 事件；payload 包含 `reason`、`execution_id`、`tool="deprecate_node"`、`risk="HIGH_LOCAL"`、`side_effect_scope="INTERNAL_DB"`、`executor`、`approved_by`、`domain_result`；
- 节点已 `DEPRECATED`（幂等 no-op）：不改节点、不增加修订、不再写第二条 `NODE_DEPRECATED`；但在同一事务写入一条 `TOOL_EXECUTION_NOOP` 持久执行证据，同样绑定 `execution_id`、`executor`、`approved_by` 与 `domain_result`，用于证明本次执行已提交并供精确重放校验；返回 `domain_changed=False, already_applied=True`；
- 节点不存在：`_require` 抛 `KeyError`，整条事务回滚，授权不消费。

### 3.3 消费 ≠ 执行成功：响应与判定

成功响应字段固定为：`outcome`（`EXECUTED` / `NOOP` / `REPLAYED`）、`committed`、`replayed`、`domain_changed`、`already_applied`、`execution_id`、`tool_name`、`risk`、`side_effect_scope`、`executor`、`approved_by`、`authorization_status="CONSUMED"`、`authorization_consumed_at`、`event_id`、`domain_result`（含 `event_id/event_type`）。不返回 nonce、原始 args 或 reason。

- `outcome="EXECUTED"`：本次事务写入了领域变更和对应持久事件，`domain_changed=True`、`already_applied=False`、`replayed=False`；
- `outcome="NOOP"`：领域状态早已满足操作，本次未改领域状态但写入了 `TOOL_EXECUTION_NOOP` 执行证据，`domain_changed=False`、`already_applied=True`、`replayed=False`；
- `outcome="REPLAYED"`：同一已提交执行请求的重放，`replayed=True`、`committed=True`、`domain_changed=False`、`already_applied=True`；返回原先已提交的 `event_id` 与 `domain_result`，不调用 handler、不写任何表、不重新消费凭证；
- 凭证 `CONSUMED` 但：无匹配 `consumed_at`、缺少对应持久领域证据、证据中 `tool/executor/approved_by` 与当前请求不一致 → `ToolExecutionStateMismatch(AUTHORIZATION_STATE_MISMATCH)`，不重新执行、不返回成功；`CONSUMED` 且 `consumed_execution_id` 与当前 `execution_id` 不同 → `AuthorizationAlreadyConsumed(code="APPROVAL_REUSED")`；
- 响应中的 `authorization_status/authorization_consumed_at` 取自同事务消费结果，`domain_result/event_id` 取自同事务 handler 结果，`committed=True` 仅在 COMMIT 之后设置。

### 3.4 重放、过期、撤销与只读语义

- **精确重放条件**：同一 nonce + 同一 `execution_id` + 绑定字段全部匹配（tool/risk/scope/args/draft/descriptor）+ 相同 executor + 相同 approved_by；匹配后返回 `REPLAYED` 已提交成功。
- **TTL 边界**：TTL 只阻止未消费的 `ISSUED` 凭证首次执行（`now >= expires_at` 抛 `AuthorizationExpired`）。已经 `CONSUMED` 的精确重放不再检查 TTL，因为第一次提交时已处于有效期内；这样“提交成功但调用方未收到响应、稍后重试”不会被错误报告成失败，也不会重复执行领域操作。
- 同一 nonce 改 `execution_id` → `APPROVAL_REUSED`；同一 `execution_id` 改参数/工具/descriptor → `AuthorizationBindingMismatch`；改 executor（即使仍在 `allowed_executors` 范围内）→ `AUTHORIZATION_STATE_MISMATCH`（`EXECUTED` 与 `NOOP` 均校验）；fresh token 已撤销 → `AuthorizationCancelled`；fresh token 已过期 → `AuthorizationExpired`；未知/空 nonce → `AuthorizationNotFound`。
- 只读数据库：`AuthorizationReadOnlyError`，无 BEGIN/UPDATE/INSERT/COMMIT/ROLLBACK trace，文件哈希与全表快照不变，原 `ISSUED` 凭证保留，之后在可写上下文仍可正常执行。
- E1 生命周期语义保持：逻辑过期但 stored=ISSUED 允许显式撤销为 CANCELLED；`AuthorizationQuery` 区分 `status=ISSUED/effective_status=EXPIRED/expired=True` 与 `status=CANCELLED/effective_status=CANCELLED/expired=False`；两类均不可消费。

## 4. 测试与结果

新增 `tests/test_d3_e2_high_local_execution.py`：**17 个测试函数，参数化后 19 项，19 passed in 1.73s**。覆盖：

1. **单一 WriteUnit / 原子提交**
   - trace 验证一次执行只有一个 `BEGIN IMMEDIATE`、一个 `COMMIT`、无 DDL/`PRAGMA`；同一事务内包含 `UPDATE tool_authorizations`、`UPDATE knowledge_nodes`、`INSERT knowledge_events`；
   - 首次执行返回 `EXECUTED/committed=True/authorization_status=CONSUMED`；节点状态、修订快照、关系挂起、`NODE_DEPRECATED` 事件在同一提交可见；事件 payload 绑定 `execution_id/executor/approved_by/domain_result`。
2. **重启后持久证据**
   - 重新打开数据库，`AuthorizationQuery` 可查 CONSUMED 凭证；`AuditQueryAdapter(Database(path, readonly=True))` 可按 `knowledge:<event_id>` 查回该持久领域事件，审计与领域状态一致。
3. **绑定/参数/descriptor/凭证校验零写入**
   - 参数被修改、换工具名、descriptor 描述/版本改变（descriptor_hash 不匹配）均 `AuthorizationBindingMismatch`，零写入、凭证仍 ISSUED；
   - MEDIUM 凭证（带 draft_hash、confirmation issuer）不能走 E2 HIGH_LOCAL 入口，报 `AuthorizationBindingMismatch` 含 `risk` 与 `draft_hash`，零写入；
   - 非法 args、非法 execution_id、未知 nonce 全部零写入；executor 非法值被拒；自定义 `user:alice` 限定工具拒绝 assistant、允许 user:alice 并验证事件 actor/approved_by。
4. **过期/撤销/只读**
   - 过期凭证执行拒绝，查询仍 `status=ISSUED/effective_status=EXPIRED/expired=True`；过期后主动撤销持久化为 CANCELLED 且查询可区分；有效期内撤销也立即拒绝；执行均零写入；
   - 只读 `AuthorizedToolExecutor` 在执行入口抛 `AuthorizationReadOnlyError`，无任何数据库 trace、文件哈希不变、原 token 保留且可写环境可执行。
5. **重放与已消费异常**
   - 同 token 同 execution_id 在 TTL 过期后精确重放返回 `REPLAYED/committed=True`，`event_id/domain_result/consumed_at` 与第一次一致，handler 调用次数仍为 1，全表快照不变；
   - 不同 execution_id → `APPROVAL_REUSED`；改参数 → `AuthorizationBindingMismatch`；改 executor → `AUTHORIZATION_STATE_MISMATCH`；
   - 人工构造 `CONSUMED` 但无对应领域事件/节点仍 VALIDATED → `AUTHORIZATION_STATE_MISMATCH`，不冒充成功、不重新执行；
   - 节点已 DEPRECATED 时执行返回 `NOOP/committed=True`，节点与修订不变，仅新增一条 `TOOL_EXECUTION_NOOP` 执行证据；重放返回同一事件 ID，改 executor 被拒且零写入。
6. **故障注入与真实回滚**
   - 参数化 `BEFORE UPDATE tool_authorizations(status=CONSUMED)` / `BEFORE UPDATE knowledge_nodes(status=DEPRECATED)` / `BEFORE INSERT knowledge_events(NODE_DEPRECATED)` 三处触发器中止：全表快照完全回滚、授权仍 ISSUED、节点仍 VALIDATED、无修订/事件；移除触发器后同 token 重试成功且只产生一次领域事件；
   - 目标节点不存在（合法授权指向不存在 node_id）导致 `KeyError`，授权消费与领域写入整体回滚；
   - 子进程提交前真实崩溃：handler 在同一 WriteUnit 内已执行节点 `UPDATE` 与 `CRASH_PARTIAL` 事件 `INSERT`，随后 `os._exit(17)`；重开库验证授权仍 ISSUED、节点/事件/修订完全回滚，同 token 重试成功；证明不是仅“函数抛异常”层面的回滚。
7. **并发与提交成功后响应丢失**
   - 真实 SQLite 双线程同 token、不同 execution_id：仅一个 `EXECUTED`，另一个 `APPROVAL_REUSED`，handler 只执行一次、领域事件只写一条、两个写连接；
   - 实时双线程完全相同的执行请求：一个 `EXECUTED`、一个 `REPLAYED` 成功，handler 只执行一次；
   - 子进程执行并在 COMMIT 后 `os._exit(0)` 模拟“提交成功但响应丢失”：重开库后同 token 同 execution_id 在 TTL 过期后重放返回 `REPLAYED` 成功且不重复执行，不同 execution_id 抛 `APPROVAL_REUSED`。
8. **注册契约**
   - 非 HIGH_LOCAL 风险、非 INTERNAL_DB scope、handler 缺少事务绑定参数、未注册工具名、descriptor_hash 随描述/版本变化等注册边界测试。

回归与全量结果（均为本轮实测，不冒充历史阶段结果）：

- E2 专项：**19 passed in 1.73s**；
- D3 已授权阶段 A1 + A2 + E1 + E2：**87 passed in 6.39s**（23 A1 + 26 A2 + 19 E1 + 19 E2）；
- 全量 pytest：**391 passed in 79.95s**（304 M6-B3 冻结基线 + 23 D3-A1 + 26 D3-A2 + 19 D3-E1 + 19 D3-E2）；
- E1 历史 **372 passed in 79.13s** 与 A2 历史 **353 passed in 75.62s** 仅代表其各自阶段结果，不作为 E2 新结果。

## 5. 真实研究库只读核对

未对真实库调用 `init_schema`/迁移/写入；仅用 `sha256sum` 与 SQLite URI `mode=ro` 只读核对：

| 项目 | E2 完成后 | 与 E1 核对对比 |
|---|---|---|
| SHA256 | `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad` | 不变 |
| schema_version | 7 | 不变 |
| `knowledge_events` | 84 | 不变 |
| `knowledge_proposals` | 0 | 不变 |
| `knowledge_nodes` | 42 | 不变 |
| `tool_authorizations` 表存在 | False | 未迁移真实库 |

真实库仍为 v7，不包含 E1/E2 新表；E2 未对真实库执行任何写入。

## 6. 审计边界与诚实限制

1. **持久证据边界**：E2 未新增审计表/`AuditSource`，未改 A4 契约；执行证据写入既有 `knowledge_events`：真实领域变更写 `NODE_DEPRECATED`，幂等 no-op 写 `TOOL_EXECUTION_NOOP`（不改节点/修订/旧事件）。两者 payload 都绑定 `execution_id/tool/risk/side_effect_scope/executor/approved_by/domain_result`，可经 `AuditQueryAdapter` 按 `knowledge:<event_id>` 查询。`TOOL_EXECUTION_NOOP` 是本轮为解决“已废弃节点执行证据缺失/重放执行者校验”而新增的持久事件类型，不改变 A4 契约；如评审认为 no-op 不应产生事件，需要重新设计等价持久执行证据方案。
2. **精确重放的 TTL 决策**：TTL 只用于阻止未消费的 ISSUED 凭证首次执行；已 CONSUMED 凭证的精确重放不检查 TTL，返回 `REPLAYED/committed=True`。这是为了满足“提交成功但响应丢失，重试不能再次执行也不能错误报告失败”。若评审要求过期一律返回 `AuthorizationExpired`，需要显式修改该契约。
3. **“成功”判定深度**：通用执行层可核验 handler 返回 `domain_result` 结构、`domain_changed/already_applied` 互斥、返回的 `event_id` 在同一事务已写入 `knowledge_events`；它不能对任意自定义 handler 的深层业务语义做形式化证明。内置 `deprecate_node` 通过节点状态、修订、关系与事件测试验证；未来新工具必须提供等价的 `lookup_execution` 持久证据。
4. **descriptor_hash 不覆盖 handler 代码**：hash 覆盖注册描述字段（名称、描述、风险、scope、执行者范围、参数契约、版本），不包含 Python handler 函数体/字节码；若仅替换 handler 实现而未改描述/版本，旧凭证的 descriptor_hash 不会变化。当前内置工具由同一模块固定注册，未提供热替换；如后续允许运行时替换 handler，应引入显式版本/代码指纹策略。
5. **不执行 MEDIUM/HIGH_EXTERNAL**：E2 只执行 HIGH_LOCAL + INTERNAL_DB；MEDIUM preview/confirm、外部 API/邮件/远程设备均不在本入口；HIGH_EXTERNAL 在 E1 已禁用签发与执行。旧 `assistant/tools.py` 内存审批路径未改，仍保持原行为。
6. **异常/故障边界**：提交前故障注入覆盖授权 UPDATE、领域 UPDATE、事件 INSERT，真实子进程覆盖“已写部分领域状态/事件后 `os._exit`”；提交成功后响应丢失用真实子进程 `os._exit` 重放验证。未验证 OS 掉电、磁盘损坏或跨主机复制；SQLite `BEGIN IMMEDIATE`/COMMIT 语义与单机测试为当前证据范围。
7. **未实现部分**：D3-F1 RecoveryInspector、D3-F2、D3 第二/三批、会话持久化、个人任务、个人偏好、M6-B4、Qwen、Teacher、GPU、参数训练均未开始；真实研究库仍 v7 未迁移。
8. **测试清理**：`tests/test_d3_e2_high_local_execution.py` 中不阻断测试的额外清理不影响语义；E2 未改旧 304 项基线行为。

## 7. 等待评审

请评审 E2 的单一 WriteUnit 原子性、`CONSUMED` 与领域成功的区分、精确重放/重复执行/并发/崩溃恢复语义、`TOOL_EXECUTION_NOOP` 持久执行证据、只读保护与真实库不变结果。E2 尚未验收；评审通过前不进入 D3-F1/F2 或其他未授权阶段。
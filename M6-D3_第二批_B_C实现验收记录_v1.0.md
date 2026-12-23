# M6-D3 第二批 B/C 实现与验收记录 v1.0

日期：2026-12-23  
状态：**B 会话持久化与 C 个人任务实现完成并通过全量测试；真实研究库保持只读未迁移**。

## 1. 实现范围

### B 会话持久化（schema v10）
- `cognitive/canonical.py`：`canonical_json_v1`、`parse_json_strict_v1`、UTC 时间规范化与 `sha256:<64hex>` 校验。
- `cognitive/session_request.py`：`turn-request/2` 请求身份、`history-projection/1` 投影哈希、`turn-content/1` 内容哈希与严格字段/类型校验（bool 不冒充 int）。
- `cognitive/session_store.py`：`SessionStore`、`create_session/get_session/list_sessions/archive_session`、`find_turn_by_request`、`load_turns`、`load_history_snapshot`、`append_turn`。
- 原子写入：同一 `WriteUnit` 提交 turn + session 更新 + 确定性事件 `evt_ans_<turn_id>`；唯一约束来源分类仅允许 `(session_id, request_key)` 与 `(session_id, turn_index)` 恢复。
- 完整性校验：`content_hash` 重算、事件精确主键绑定、有效后缀降级（不修补/不重写/不补造）。
- `AssistantRuntime`：可选 `session_store`/`session_id` 接入；单一历史快照、历史标签转义、模型调用前幂等预查、提交成功后再报告持久化；只读路径不写库。
- 真实库护栏：只读 `mode=ro`，核验 SHA256/版本/表集合/行数不变。

### C 个人任务（schema v11）
- `cognitive/personal_task_store.py`：四态状态机、owner 隔离、乐观版本、更新/状态幂等与版本一致性、无变化 `NO_CHANGES`、完整快照 `task-snapshot/1` 与 `event_hash` 追加事件。
- `cognitive/personal_task_event_query.py`：独立只读查询、HMAC-SHA256 游标（至少 32 字节密钥）、快照高水位、损坏行诊断、过滤/分页计数与三类 outcome。
- `memory/database.py`：`SCHEMA_VERSION = 11`；v9→v10（仅 B 两表）→v11（仅 C 两表）分拆迁移，显式事务失败回滚，既有数据保留。

## 2. 验证结果

- D3 第二批相关测试：**53 passed**（B 固定向量/Store/并发/崩溃/真实库护栏 + C Store/事件查询/真实库护栏 + 迁移测试）。
- 全量测试：**475 passed（84.69s）**。
- 真实研究库：SHA256 `e4a1759b074cbbbb18d4692e8800bea58d5255c19da57645568af088b98b2bad`，`PRAGMA user_version=7`，`knowledge_events=84`，`knowledge_proposals=0`，`knowledge_nodes=42`；无 `-wal`/`-shm`，无 B/C 表，未迁移未写入。

## 3. 边界说明

- 真实研究库按设计保持 schema v7 只读，未执行生产迁移。
- 未修改 A4 v1、M4 `learning_tasks`/`autonomy_cli`、F1/F2 RecoveryInspector/Workflow 契约。
- 未实现 C 之外的个人偏好（D3 第三批）或自动摘要/硬删除/自动执行。
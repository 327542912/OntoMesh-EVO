"""SQLite 数据库与全表初始化（M0）。

为什么 SQLite：单文件、零运维、事务与 JSON 足够支撑 V0.1 的知识对象模型；
表结构按「知识对象」设计，后期可迁移到 PG/Neo4j，但 V0.1 拒绝一开始多库。
"""
from __future__ import annotations

import contextvars
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = 11


class WriteUnitError(RuntimeError):
    """WriteUnit 事务边界错误基类。"""


class NestedWriteUnitError(WriteUnitError):
    """同一执行上下文内重复开启 WriteUnit（不提供隐式嵌套复用）。"""


class ActiveWriteUnitError(WriteUnitError):
    """WriteUnit 活跃期间试图绕过它另开连接（connect/cursor/transaction）。"""


class WriteUnit:
    """单连接显式写事务句柄（D3 一致性基础）。

    只由 ``Database.write_unit()`` 创建；所有事务内读写必须显式使用 ``unit.conn``，
    不得在内部再调用 ``Database.connect()/cursor()/transaction()/write_unit()``。
    """

    def __init__(self, db: "Database", conn: sqlite3.Connection):
        self._db = db
        self._conn = conn
        self._active = True

    @property
    def db(self) -> "Database":
        return self._db

    @property
    def conn(self) -> sqlite3.Connection:
        if not self._active:
            raise WriteUnitError("WriteUnit 已结束，连接不可再用")
        return self._conn

    @property
    def active(self) -> bool:
        return self._active

    @property
    def in_transaction(self) -> bool:
        return self._active and self._conn.in_transaction

    def execute(self, sql: str, params: Any = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    def executemany(self, sql: str, seq_of_params: Any) -> sqlite3.Cursor:
        return self.conn.executemany(sql, seq_of_params)

SCHEMA_SQL = r"""
CREATE TABLE IF NOT EXISTS evidence (
    id            TEXT PRIMARY KEY,
    source_type   TEXT NOT NULL,
    source_ref    TEXT NOT NULL,
    excerpt       TEXT NOT NULL DEFAULT '',
    license       TEXT NOT NULL DEFAULT '',
    content_hash  TEXT NOT NULL DEFAULT '',
    meta          TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_nodes (
    id            TEXT PRIMARY KEY,
    node_type     TEXT NOT NULL,
    title         TEXT NOT NULL,
    content       TEXT NOT NULL,
    confidence    REAL NOT NULL,
    status        TEXT NOT NULL,
    version       INTEGER NOT NULL DEFAULT 1,
    lineage_id    TEXT NOT NULL,
    evidence_ids  TEXT NOT NULL DEFAULT '[]',
    tags          TEXT NOT NULL DEFAULT '[]',
    content_hash  TEXT NOT NULL DEFAULT '',
    meta          TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_nodes_status     ON knowledge_nodes(status);
CREATE INDEX IF NOT EXISTS idx_nodes_type       ON knowledge_nodes(node_type);
CREATE INDEX IF NOT EXISTS idx_nodes_hash       ON knowledge_nodes(content_hash);
CREATE INDEX IF NOT EXISTS idx_nodes_lineage    ON knowledge_nodes(lineage_id);

CREATE TABLE IF NOT EXISTS knowledge_node_revisions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id       TEXT NOT NULL,
    version       INTEGER NOT NULL,
    change_type   TEXT NOT NULL,          -- REVISE / TRANSITION / VALIDATE
    snapshot      TEXT NOT NULL,          -- 变更前的完整节点快照（JSON）
    reason        TEXT NOT NULL DEFAULT '',
    evidence_ids  TEXT NOT NULL DEFAULT '[]',
    actor         TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    FOREIGN KEY (node_id) REFERENCES knowledge_nodes(id)
);
CREATE INDEX IF NOT EXISTS idx_revisions_node ON knowledge_node_revisions(node_id);

CREATE TABLE IF NOT EXISTS knowledge_relations (
    id            TEXT PRIMARY KEY,
    source_id     TEXT NOT NULL,
    target_id     TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    confidence    REAL NOT NULL DEFAULT 1.0,
    status        TEXT NOT NULL,
    evidence_ids  TEXT NOT NULL DEFAULT '[]',
    meta          TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);  -- 注意：关系两端的存在性由 RelationManager 校验（非法关系以 CANDIDATE 落库），故不设外键
CREATE INDEX IF NOT EXISTS idx_rel_source ON knowledge_relations(source_id);
CREATE INDEX IF NOT EXISTS idx_rel_target ON knowledge_relations(target_id);

CREATE TABLE IF NOT EXISTS knowledge_events (
    id            TEXT PRIMARY KEY,
    event_type    TEXT NOT NULL,
    actor         TEXT NOT NULL,
    target_type   TEXT NOT NULL,
    target_id     TEXT NOT NULL,
    payload       TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_target ON knowledge_events(target_type, target_id);

CREATE TABLE IF NOT EXISTS knowledge_proposals (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,          -- CREATE_NODE / REVISE_NODE / CREATE_RELATION
    payload       TEXT NOT NULL,
    proposed_by   TEXT NOT NULL,          -- 例如 model:evo-0.5b / user / system
    status        TEXT NOT NULL,          -- PENDING / APPLIED / REJECTED
    created_at    TEXT NOT NULL,
    -- M6-D3-A2 裁决元数据（旧行由迁移补空默认值；不补造历史审批）
    decision              TEXT NOT NULL DEFAULT '',       -- '' / APPROVED / REJECTED
    decided_by            TEXT NOT NULL DEFAULT '',       -- 人类 approver 或 legacy actor
    decided_at            TEXT NOT NULL DEFAULT '',       -- UTC ISO-8601
    execution_id          TEXT NOT NULL DEFAULT '',
    idempotency_key       TEXT NOT NULL DEFAULT '',
    request_fingerprint   TEXT NOT NULL DEFAULT '',
    result_json           TEXT NOT NULL DEFAULT '{}'
);

-- M6-D3-E1：持久化工具授权凭证（不是 A4 审计源，也不是事件日志；只保存绑定指纹与生命周期字段）
CREATE TABLE IF NOT EXISTS tool_authorizations (
    nonce                 TEXT PRIMARY KEY,
    tool_name             TEXT NOT NULL,
    risk                  TEXT NOT NULL,          -- MEDIUM / HIGH_LOCAL
    side_effect_scope     TEXT NOT NULL,          -- INTERNAL_DB
    args_hash             TEXT NOT NULL,
    draft_hash            TEXT NOT NULL DEFAULT '',  -- MEDIUM 必填；HIGH_LOCAL 必须为空
    descriptor_hash       TEXT NOT NULL,
    issued_by             TEXT NOT NULL,
    issued_at             TEXT NOT NULL,
    expires_at            TEXT NOT NULL,
    status                TEXT NOT NULL DEFAULT 'ISSUED' CHECK (status IN ('ISSUED','CONSUMED','CANCELLED')),
    consumed_execution_id TEXT NOT NULL DEFAULT '',
    consumed_at           TEXT NOT NULL DEFAULT '',
    cancelled_by          TEXT NOT NULL DEFAULT '',
    cancelled_at          TEXT NOT NULL DEFAULT '',
    cancel_reason         TEXT NOT NULL DEFAULT '',
    CHECK (length(nonce) > 0),
    CHECK (risk IN ('MEDIUM','HIGH_LOCAL')),
    CHECK (side_effect_scope = 'INTERNAL_DB'),
    CHECK (length(args_hash) > 0),
    CHECK (length(descriptor_hash) > 0),
    CHECK (risk <> 'MEDIUM' OR draft_hash <> ''),
    CHECK (risk <> 'HIGH_LOCAL' OR draft_hash = ''),
    CHECK (status <> 'CONSUMED' OR (consumed_execution_id <> '' AND consumed_at <> '')),
    CHECK (status <> 'CANCELLED' OR (cancelled_by <> '' AND cancelled_at <> ''))
);
CREATE INDEX IF NOT EXISTS idx_tool_authorizations_tool ON tool_authorizations(tool_name);
CREATE INDEX IF NOT EXISTS idx_tool_authorizations_status ON tool_authorizations(status);
CREATE UNIQUE INDEX IF NOT EXISTS uq_tool_authorizations_consumed_execution_id
    ON tool_authorizations(consumed_execution_id) WHERE consumed_execution_id <> '';
CREATE TRIGGER IF NOT EXISTS trg_tool_authorizations_binding_immutable
BEFORE UPDATE OF nonce, tool_name, risk, side_effect_scope, args_hash, draft_hash,
                 descriptor_hash, issued_by, issued_at, expires_at
ON tool_authorizations
BEGIN
    SELECT RAISE(ABORT, 'tool_authorization binding fields are immutable');
END;
CREATE TRIGGER IF NOT EXISTS trg_tool_authorizations_terminal_immutable
BEFORE UPDATE ON tool_authorizations
WHEN OLD.status IN ('CONSUMED','CANCELLED')
BEGIN
    SELECT RAISE(ABORT, 'tool_authorization terminal state is immutable');
END;

CREATE TABLE IF NOT EXISTS validation_records (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    target_type   TEXT NOT NULL,
    target_id     TEXT NOT NULL,
    passed        INTEGER NOT NULL,
    report        TEXT NOT NULL,          -- ValidationReport JSON
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_validation_target ON validation_records(target_type, target_id);

CREATE TABLE IF NOT EXISTS training_samples (
    id            TEXT PRIMARY KEY,
    sample_type   TEXT NOT NULL,
    messages      TEXT NOT NULL,
    source_ids    TEXT NOT NULL,
    expected_answer TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL,
    license       TEXT NOT NULL DEFAULT '',
    created_by    TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    source_type   TEXT NOT NULL DEFAULT '',
    source_version TEXT NOT NULL DEFAULT '',
    source_hash   TEXT NOT NULL DEFAULT '',
    transformation_version TEXT NOT NULL DEFAULT '',
    verification_status TEXT NOT NULL DEFAULT 'UNVERIFIED'
);

CREATE TABLE IF NOT EXISTS datasets (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    version       TEXT NOT NULL,
    manifest_hash TEXT NOT NULL,
    stats         TEXT NOT NULL DEFAULT '{}',
    note          TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    UNIQUE(name, version)
);

CREATE TABLE IF NOT EXISTS dataset_items (
    dataset_id    TEXT NOT NULL,
    sample_id     TEXT NOT NULL,
    split         TEXT NOT NULL,          -- train / val / test
    group_id      TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (dataset_id, sample_id),
    FOREIGN KEY (dataset_id) REFERENCES datasets(id),
    FOREIGN KEY (sample_id) REFERENCES training_samples(id)
);

CREATE TABLE IF NOT EXISTS sample_verifications (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id         TEXT NOT NULL,
    verification_type TEXT NOT NULL,      -- EVIDENCE_CHECK / PROGRAM_TEST / HUMAN_REVIEW
    verifier          TEXT NOT NULL,
    passed            INTEGER NOT NULL,
    claim             TEXT NOT NULL DEFAULT '',   -- 明确验证的是哪一条主张（GPT：不能只给整条样本打通过标签）
    basis             TEXT NOT NULL DEFAULT '',   -- 验证依据（证据节点 id / 测试用例 / 页码）
    detail            TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_verifications_sample ON sample_verifications(sample_id);
CREATE INDEX IF NOT EXISTS idx_dataset_items_split ON dataset_items(dataset_id, split);

CREATE TABLE IF NOT EXISTS model_versions (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    role          TEXT NOT NULL,          -- BASE / STUDENT / ONTOMESH_STUDENT / TEACHER_EVAL_ONLY
    base_model    TEXT NOT NULL DEFAULT '',
    path          TEXT NOT NULL DEFAULT '',
    license       TEXT NOT NULL DEFAULT '',
    metrics       TEXT NOT NULL DEFAULT '{}',
    status        TEXT NOT NULL,          -- REGISTERED / EVALUATING / ACTIVE / ROLLED_BACK / REJECTED
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_jobs (
    id            TEXT PRIMARY KEY,
    model_version_id TEXT NOT NULL,
    config        TEXT NOT NULL DEFAULT '{}',
    status        TEXT NOT NULL,          -- QUEUED / RUNNING / SUCCEEDED / FAILED
    metrics       TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    finished_at   TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version_id TEXT NOT NULL,
    suite         TEXT NOT NULL,
    metrics       TEXT NOT NULL DEFAULT '{}',
    passed        INTEGER,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,          -- CORRECTION / PREFERENCE / RATING
    content       TEXT NOT NULL,
    target_ids    TEXT NOT NULL DEFAULT '[]',
    user_id       TEXT NOT NULL DEFAULT 'owner',
    created_at    TEXT NOT NULL
);

-- M4：自主学习任务队列（缺口 → 学习任务 → 人工审阅闭环）
CREATE TABLE IF NOT EXISTS learning_tasks (
    id            TEXT PRIMARY KEY,
    gap_type      TEXT NOT NULL,          -- MISSING_EVIDENCE / PENDING_VALIDATION / UNVERIFIED_RELATION / HYPOTHESIS_WITHOUT_EVIDENCE_LINK / DATASET_TYPE_MISSING
    task_type     TEXT NOT NULL,          -- ATTACH_EVIDENCE / VALIDATE_NODE / REVIEW_RELATION / SEEK_EVIDENCE / ENRICH_CORPUS
    target_type   TEXT NOT NULL,          -- NODE / RELATION / DATASET_TASK_TYPE
    target_ids    TEXT NOT NULL DEFAULT '[]',
    title         TEXT NOT NULL,
    description   TEXT NOT NULL DEFAULT '',
    priority      INTEGER NOT NULL DEFAULT 50,
    status        TEXT NOT NULL,          -- QUEUED / IN_PROGRESS / WAITING_HUMAN / DONE / REJECTED
    payload       TEXT NOT NULL DEFAULT '{}',
    fingerprint   TEXT NOT NULL UNIQUE,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    claimed_at    TEXT NOT NULL DEFAULT '',
    finished_at   TEXT NOT NULL DEFAULT '',
    result        TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON learning_tasks(status, priority DESC, created_at, id);

CREATE TABLE IF NOT EXISTS learning_task_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       TEXT NOT NULL,
    event_type    TEXT NOT NULL,          -- CREATED / REOPENED / CLAIMED / RESULT_SUBMITTED / RESOLVED
    actor         TEXT NOT NULL DEFAULT '',
    detail        TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_task_events_task ON learning_task_events(task_id);

-- M4.1：模型版本生命周期事件（注册/评估/晋级/回滚审计）
CREATE TABLE IF NOT EXISTS model_version_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version_id TEXT NOT NULL,
    event_type    TEXT NOT NULL,          -- REGISTERED / JOB_FINISHED / EVALUATED / PROMOTED / ROLLED_BACK_TO
    actor         TEXT NOT NULL DEFAULT '',
    detail        TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_model_events_model ON model_version_events(model_version_id);

-- M4 v0.3：Teacher 输出审核（未独立验证+人工批准不得进入正式训练集）
CREATE TABLE IF NOT EXISTS teacher_review_items (
    id TEXT PRIMARY KEY,
    producer TEXT NOT NULL,
    model_repo TEXT NOT NULL DEFAULT '',
    model_revision TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL,
    raw_response TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'TEACHER_OUTPUT',
    source_ref TEXT NOT NULL DEFAULT '',
    license TEXT NOT NULL DEFAULT '',
    sample_type TEXT NOT NULL DEFAULT '',
    verification_records TEXT NOT NULL DEFAULT '[]',
    failure_reasons TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,                -- RECEIVED / VERIFIED / VERIFY_FAILED / WAITING_HUMAN / APPROVED / REJECTED
    approved_by TEXT NOT NULL DEFAULT '',
    approval_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    approved_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_teacher_review_status ON teacher_review_items(status);

CREATE TABLE IF NOT EXISTS teacher_review_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL,
    event_type TEXT NOT NULL,            -- CREATED / VERIFIED / VERIFY_FAILED / SUBMITTED / APPROVED / REJECTED
    actor TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

-- M4 v0.3：训练任务队列审计事件（状态机与重试/取消/超时留痕）
CREATE TABLE IF NOT EXISTS training_job_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_job_events_job ON training_job_events(job_id);
"""


# D3 第二批 B：schema v10（仅 assistant_sessions / assistant_turns；不含 C 表）
SCHEMA_V10_STATEMENTS = [
    """CREATE TABLE IF NOT EXISTS assistant_sessions (
        id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL CHECK(length(trim(owner_id)) > 0),
        title TEXT NOT NULL DEFAULT '' CHECK(length(title) <= 200),
        status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK(status IN ('ACTIVE','ARCHIVED')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        last_turn_index INTEGER NOT NULL DEFAULT 0 CHECK(last_turn_index >= 0)
    )""",
    """CREATE TABLE IF NOT EXISTS assistant_turns (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES assistant_sessions(id),
        turn_index INTEGER NOT NULL CHECK(turn_index >= 1),
        request_key TEXT NOT NULL,
        request_hash TEXT NOT NULL,
        user_text TEXT NOT NULL,
        assistant_text TEXT NOT NULL,
        decision TEXT NOT NULL CHECK(decision IN ('ANSWERABLE','CONFLICT','INSUFFICIENT_EVIDENCE','NOT_FOUND','NOT_ADMITTED')),
        refusal_reason TEXT NOT NULL DEFAULT '',
        model_id TEXT NOT NULL DEFAULT '',
        adapter_id TEXT NOT NULL DEFAULT '',
        readonly INTEGER NOT NULL DEFAULT 0 CHECK(readonly IN (0,1)),
        used_node_ids TEXT NOT NULL DEFAULT '[]',
        evidence_ids TEXT NOT NULL DEFAULT '[]',
        conflict_ids TEXT NOT NULL DEFAULT '[]',
        version_map TEXT NOT NULL DEFAULT '{}',
        content_hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(session_id, turn_index)
    )""",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_assistant_turns_request_key ON assistant_turns(session_id, request_key) WHERE request_key <> ''",
    "CREATE INDEX IF NOT EXISTS idx_assistant_turns_session_index ON assistant_turns(session_id, turn_index)",
    """CREATE TRIGGER IF NOT EXISTS trg_sessions_no_delete
        BEFORE DELETE ON assistant_sessions
        BEGIN SELECT RAISE(ABORT, 'SESSION_DELETE_FORBIDDEN'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_sessions_immutable_identity
        BEFORE UPDATE OF id, owner_id, created_at ON assistant_sessions
        BEGIN SELECT RAISE(ABORT, 'SESSION_IMMUTABLE_FIELD'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_sessions_title_immutable
        BEFORE UPDATE OF title ON assistant_sessions
        WHEN NEW.title <> OLD.title
        BEGIN SELECT RAISE(ABORT, 'SESSION_TITLE_IMMUTABLE'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_sessions_status_transition
        BEFORE UPDATE OF status ON assistant_sessions
        WHEN NEW.status <> OLD.status AND NOT (OLD.status = 'ACTIVE' AND NEW.status = 'ARCHIVED')
        BEGIN SELECT RAISE(ABORT, 'SESSION_STATUS_TRANSITION_FORBIDDEN'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_sessions_turn_index_monotonic
        BEFORE UPDATE OF last_turn_index ON assistant_sessions
        WHEN NEW.last_turn_index < OLD.last_turn_index
        BEGIN SELECT RAISE(ABORT, 'SESSION_TURN_INDEX_MONOTONIC'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_turns_no_update
        BEFORE UPDATE ON assistant_turns
        BEGIN SELECT RAISE(ABORT, 'TURN_IMMUTABLE'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_turns_no_delete
        BEFORE DELETE ON assistant_turns
        BEGIN SELECT RAISE(ABORT, 'TURN_IMMUTABLE'); END""",
]

# D3 第二批 C：schema v11（仅 personal_tasks / personal_task_events；不修改 B 表）
SCHEMA_V11_STATEMENTS = [
    """CREATE TABLE IF NOT EXISTS personal_tasks (
        id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL CHECK(length(trim(owner_id)) > 0),
        title TEXT NOT NULL CHECK(length(title) > 0 AND length(title) <= 200),
        description TEXT NOT NULL DEFAULT '' CHECK(length(description) <= 4000),
        status TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','IN_PROGRESS','DONE','CANCELLED')),
        priority INTEGER NOT NULL DEFAULT 50 CHECK(priority >= 0 AND priority <= 100),
        due_at TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        completed_at TEXT NOT NULL DEFAULT '',
        cancelled_at TEXT NOT NULL DEFAULT '',
        version INTEGER NOT NULL DEFAULT 1 CHECK(version >= 1),
        created_by TEXT NOT NULL CHECK(length(trim(created_by)) > 0),
        updated_by TEXT NOT NULL CHECK(length(trim(updated_by)) > 0),
        create_request_key TEXT NOT NULL DEFAULT '',
        create_request_hash TEXT NOT NULL DEFAULT '',
        CHECK(status <> 'DONE' OR (completed_at <> '' AND cancelled_at = '')),
        CHECK(status <> 'CANCELLED' OR (cancelled_at <> '' AND completed_at = '')),
        CHECK(status IN ('DONE','CANCELLED') OR (completed_at = '' AND cancelled_at = ''))
    )""",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_personal_tasks_create_key ON personal_tasks(owner_id, create_request_key) WHERE create_request_key <> ''",
    "CREATE INDEX IF NOT EXISTS idx_personal_tasks_owner_status ON personal_tasks(owner_id, status, created_at, id)",
    "CREATE INDEX IF NOT EXISTS idx_personal_tasks_owner_created ON personal_tasks(owner_id, created_at, id)",
    """CREATE TABLE IF NOT EXISTS personal_task_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        owner_id TEXT NOT NULL,
        task_id TEXT NOT NULL REFERENCES personal_tasks(id),
        event_type TEXT NOT NULL CHECK(event_type IN ('TASK_CREATED','TASK_UPDATED','TASK_STATUS_CHANGED')),
        actor TEXT NOT NULL CHECK(length(trim(actor)) > 0),
        from_status TEXT NOT NULL,
        to_status TEXT NOT NULL,
        changes TEXT NOT NULL,
        reason TEXT NOT NULL DEFAULT '',
        task_version INTEGER NOT NULL CHECK(task_version >= 1),
        request_key TEXT NOT NULL DEFAULT '',
        request_hash TEXT NOT NULL DEFAULT '',
        occurred_at TEXT NOT NULL,
        task_snapshot TEXT NOT NULL,
        task_snapshot_hash TEXT NOT NULL,
        event_hash TEXT NOT NULL,
        UNIQUE(owner_id, task_id, task_version)
    )""",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_personal_task_events_request_key ON personal_task_events(owner_id, task_id, request_key) WHERE request_key <> ''",
    "CREATE INDEX IF NOT EXISTS idx_personal_task_events_owner_task ON personal_task_events(owner_id, task_id, id)",
    """CREATE TRIGGER IF NOT EXISTS trg_personal_tasks_no_delete
        BEFORE DELETE ON personal_tasks
        BEGIN SELECT RAISE(ABORT, 'TASK_DELETE_FORBIDDEN'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_personal_tasks_terminal_immutable
        BEFORE UPDATE ON personal_tasks
        WHEN OLD.status IN ('DONE','CANCELLED') AND (NEW.status <> OLD.status OR NEW.completed_at <> OLD.completed_at OR NEW.cancelled_at <> OLD.cancelled_at)
        BEGIN SELECT RAISE(ABORT, 'TASK_TERMINAL_IMMUTABLE'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_personal_tasks_identity_immutable
        BEFORE UPDATE OF id, owner_id, created_at, created_by, create_request_key, create_request_hash ON personal_tasks
        WHEN NEW.id <> OLD.id OR NEW.owner_id <> OLD.owner_id OR NEW.created_at <> OLD.created_at
             OR NEW.created_by <> OLD.created_by OR NEW.create_request_key <> OLD.create_request_key
             OR NEW.create_request_hash <> OLD.create_request_hash
        BEGIN SELECT RAISE(ABORT, 'TASK_IDENTITY_IMMUTABLE'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_personal_task_events_no_update
        BEFORE UPDATE ON personal_task_events
        BEGIN SELECT RAISE(ABORT, 'TASK_EVENT_IMMUTABLE'); END""",
    """CREATE TRIGGER IF NOT EXISTS trg_personal_task_events_no_delete
        BEFORE DELETE ON personal_task_events
        BEGIN SELECT RAISE(ABORT, 'TASK_EVENT_IMMUTABLE'); END""",
]



class Database:
    def __init__(self, path: Path | str, readonly: bool = False):
        self.path = Path(path)
        self.readonly = readonly
        # 每个 Database 实例、每个执行上下文单独记录活跃 WriteUnit。
        # 这样同一线程内误开第二连接会被立即拒绝，同时允许独立线程各自开连接做锁竞争测试。
        self._active_write_unit: contextvars.ContextVar[WriteUnit | None] = contextvars.ContextVar(
            f"ontomesh_write_unit_{id(self)}", default=None
        )

    def _connect_raw(self, isolation_level: str | None = "") -> sqlite3.Connection:
        if self.readonly:
            from urllib.parse import quote
            uri = "file:" + quote(str(self.path.resolve())) + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, isolation_level=isolation_level)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), isolation_level=isolation_level)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def active_write_unit(self) -> WriteUnit | None:
        return self._active_write_unit.get()

    def connect(self) -> sqlite3.Connection:
        """普通独立连接；活跃 WriteUnit 期间禁止绕过它另开连接。"""
        if self._active_write_unit.get() is not None:
            raise ActiveWriteUnitError(
                "当前执行上下文已有活跃 WriteUnit；事务内必须复用 unit.conn，"
                "禁止调用 Database.connect()/cursor()/transaction()"
            )
        return self._connect_raw()

    @contextmanager
    def write_unit(self) -> Iterator[WriteUnit]:
        """开启唯一写事务：isolation_level=None + 显式 BEGIN IMMEDIATE。

        退出正常只提交一次；任何异常完整 ROLLBACK；不提供隐式嵌套复用。
        """
        if self.readonly:
            raise WriteUnitError("只读 Database 禁止开启 WriteUnit")
        if self._active_write_unit.get() is not None:
            raise NestedWriteUnitError(
                "当前执行上下文已有活跃 WriteUnit，不支持嵌套；请显式传递 conn"
            )
        conn = self._connect_raw(isolation_level=None)
        unit = WriteUnit(self, conn)
        try:
            conn.execute("BEGIN IMMEDIATE")
        except BaseException:
            conn.close()
            raise
        token = self._active_write_unit.set(unit)
        try:
            yield unit
            if conn.in_transaction:
                conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            unit._active = False
            self._active_write_unit.reset(token)
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """旧兼容边界：独立连接、deferred BEGIN。新写入链请使用 write_unit()。"""
        conn = self.connect()
        try:
            if conn.in_transaction:
                yield conn
                return
            conn.execute("BEGIN")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def cursor(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    # 旧库（v1 → v2）增量补列：CREATE TABLE IF NOT EXISTS 不会改动已存在的表
    _MIGRATIONS_V2 = {
        "training_samples": [
            ("expected_answer", "TEXT NOT NULL DEFAULT ''"),
            ("source_type", "TEXT NOT NULL DEFAULT ''"),
            ("source_version", "TEXT NOT NULL DEFAULT ''"),
            ("source_hash", "TEXT NOT NULL DEFAULT ''"),
            ("transformation_version", "TEXT NOT NULL DEFAULT ''"),
            ("verification_status", "TEXT NOT NULL DEFAULT 'UNVERIFIED'"),
        ],
    }

    def _migrate(self, conn: sqlite3.Connection) -> None:
        for table, cols in self._MIGRATIONS_V2.items():
            existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
            if not existing:
                continue
            for col, ddl in cols:
                if col not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_status ON training_samples(status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_hash ON training_samples(source_hash)")
        cols = {r[1] for r in conn.execute("PRAGMA table_info(dataset_items)")}
        if cols and "group_id" not in cols:
            conn.execute("ALTER TABLE dataset_items ADD COLUMN group_id TEXT NOT NULL DEFAULT ''")
        vcols = {r[1] for r in conn.execute("PRAGMA table_info(sample_verifications)")}
        if vcols:
            for col in ("claim", "basis"):
                if col not in vcols:
                    conn.execute(f"ALTER TABLE sample_verifications ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")
        jcols = {r[1] for r in conn.execute("PRAGMA table_info(training_jobs)")}
        if jcols:
            for col, ddl in (("priority", "INTEGER NOT NULL DEFAULT 50"), ("timeout_seconds", "INTEGER NOT NULL DEFAULT 0"),
                             ("attempts", "INTEGER NOT NULL DEFAULT 0"), ("updated_at", "TEXT NOT NULL DEFAULT ''"),
                             ("blocked_reason", "TEXT NOT NULL DEFAULT ''"), ("error", "TEXT NOT NULL DEFAULT ''"),
                             ("requested_by", "TEXT NOT NULL DEFAULT ''"), ("authorized_by", "TEXT NOT NULL DEFAULT ''"),
                             ("idempotency_key", "TEXT NOT NULL DEFAULT ''"),
                             ("cancelled_at", "TEXT NOT NULL DEFAULT ''")):
                if col not in jcols:
                    conn.execute(f"ALTER TABLE training_jobs ADD COLUMN {col} {ddl}")
        # M6-D3-A2：v7 -> v8，knowledge_proposals 增加裁决元数据；幂等键非空全局唯一由部分唯一索引保证。
        pcols = {r[1] for r in conn.execute("PRAGMA table_info(knowledge_proposals)")}
        if pcols:
            for col, ddl in (("decision", "TEXT NOT NULL DEFAULT ''"),
                             ("decided_by", "TEXT NOT NULL DEFAULT ''"),
                             ("decided_at", "TEXT NOT NULL DEFAULT ''"),
                             ("execution_id", "TEXT NOT NULL DEFAULT ''"),
                             ("idempotency_key", "TEXT NOT NULL DEFAULT ''"),
                             ("request_fingerprint", "TEXT NOT NULL DEFAULT ''"),
                             ("result_json", "TEXT NOT NULL DEFAULT '{}'")):
                if col not in pcols:
                    conn.execute(f"ALTER TABLE knowledge_proposals ADD COLUMN {col} {ddl}")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_knowledge_proposals_idempotency_key "
            "ON knowledge_proposals(idempotency_key) WHERE idempotency_key <> ''"
        )

    def init_schema(self) -> None:
        conn = self.connect()
        try:
            # 基础建表脚本为幂等 DDL；随后显式事务保护 v9->v10->v11 分拆迁移，失败整体回滚。
            conn.executescript(SCHEMA_SQL)
            conn.execute("BEGIN")
            self._migrate(conn)
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version < 10:
                for stmt in SCHEMA_V10_STATEMENTS:
                    conn.execute(stmt)
                conn.execute("PRAGMA user_version = 10")
                version = 10
            if version < 11:
                for stmt in SCHEMA_V11_STATEMENTS:
                    conn.execute(stmt)
                conn.execute("PRAGMA user_version = 11")
                version = 11
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def schema_version(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("PRAGMA user_version").fetchone()[0])

    def reset(self) -> None:
        """仅测试用：删除已有库文件后重建。"""
        if self.path.exists():
            self.path.unlink()
        self.init_schema()
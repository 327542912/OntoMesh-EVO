"""M8.3 助手 Runtime 集成桥：研究库只读读取 + 产品库会话持久化 + 固定基线准入。

三个资源边界显式分开：
- 研究知识：仅通过只读 MemoryReadPort 读取；
- 会话：写入独立产品数据库；
- 模型：必须通过 FixedBaselineGateway 准入，未准入直接拒绝启动。
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from assistant.runtime import AssistantRuntime
from cognitive.personal_task_store import PersonalTaskStore
from cognitive.read_port_factory import open_memory_read_port
from cognitive.session_store import SessionStore
from deployment.gateway import FixedBaselineGateway, ModelNotAdmittedError
from memory.database import Database
from memory.product_database import ProductDatabase, product_db_status
from memory.repository import Repository


class DeploymentRuntime:
    def __init__(self, *, research_db_path: Path | str, product_db_path: Path | str,
                 registry_path: Path | str, model_id: str, owner_id: str = "user:qiu",
                 adapter_factory=None, base_dir: Path | str | None = None):
        self.research_db_path = Path(research_db_path)
        self.product_db_path = Path(product_db_path)
        self.owner_id = owner_id
        self.gateway = FixedBaselineGateway(registry_path=registry_path, model_id=model_id,
                                            adapter_factory=adapter_factory, base_dir=base_dir)
        self.runtime: AssistantRuntime | None = None
        self.product_db: ProductDatabase | None = None
        self.sessions: SessionStore | None = None
        self.tasks: PersonalTaskStore | None = None

    def start(self) -> dict[str, Any]:
        status = product_db_status(self.product_db_path)
        if not status.get("ok"):
            raise RuntimeError(f"产品库核验失败: {status.get('checks') or status.get('reason')}")
        info = self.gateway.initialize()  # 未准入模型在此抛 ModelNotAdmittedError
        read_db = Database(self.research_db_path, readonly=True)
        read_port = open_memory_read_port(Repository(read_db))
        self.product_db = ProductDatabase(self.product_db_path)
        self.sessions = SessionStore(self.product_db)
        self.tasks = PersonalTaskStore(self.product_db)
        self.runtime = AssistantRuntime(
            memory=None, adapter=self.gateway, read_port=read_port,
            session_store=self.sessions, owner_id=self.owner_id,
            read_only=True, session_persistence=True,
        )
        return {"ok": True, "gateway": info, "product_db": str(self.product_db_path),
                "research_db": str(self.research_db_path), "research_readonly": True,
                "session_persistence": True}

    def create_session(self, title: str = "") -> str:
        if self.sessions is None:
            raise RuntimeError("DeploymentRuntime 尚未 start()")
        return self.sessions.create_session(self.owner_id, title).id

    def chat(self, query: str, *, session_id: str | None = None, request_key: str | None = None,
             max_new_tokens: int | None = None, temperature: float | None = None) -> Any:
        if self.runtime is None:
            raise RuntimeError("DeploymentRuntime 尚未 start()")
        if session_id is None:
            session_id = self.create_session("")
        req_key = request_key or ("req_" + uuid.uuid4().hex[:24])
        defaults = self.gateway.generation_defaults
        if max_new_tokens is None:
            max_new_tokens = int(defaults.get("max_new_tokens", 256))
        if temperature is None:
            temperature = float(defaults.get("temperature", 0.7))
        return self.runtime.answer(query, session_id=session_id, request_key=req_key,
                                   max_new_tokens=max_new_tokens, temperature=temperature)

    def list_sessions(self):
        if self.sessions is None:
            raise RuntimeError("DeploymentRuntime 尚未 start()")
        return self.sessions.list_sessions(self.owner_id)

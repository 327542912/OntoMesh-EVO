"""把 M0/M1 的零件组装成一个可用的记忆系统门面（M2 Runtime 将只依赖它）。"""
from __future__ import annotations

from cognitive.node_manager import NodeManager
from cognitive.preference_service import PreferenceService
from cognitive.relation_manager import RelationManager
from cognitive.structure_manager import StructureManager
from cognitive.tool_authorization import AuthorizationQuery, ToolAuthorizationManager
from cognitive.tool_execution import AuthorizedToolExecutor
from core.config import Config
from memory.database import Database
from memory.repository import Repository, utc_now


class OntoMeshMemory:
    def __init__(self, config: Config | None = None, init_schema: bool = True):
        self.config = config or Config.from_env()
        self.db = Database(self.config.db_path)
        if init_schema:
            self.db.init_schema()
        self.repo = Repository(self.db)
        self.nodes = NodeManager(self.repo, self.config)
        self.relations = RelationManager(self.repo, self.config)
        self.structure = StructureManager(self.repo, self.nodes, self.relations, self.config)
        self.preferences = PreferenceService(self)
        self.tool_authorizations = ToolAuthorizationManager(self.db)
        self.authorization_query = AuthorizationQuery(self.db)
        self.tool_execution = AuthorizedToolExecutor(self)

    def digest(self) -> dict:
        """结构化知识导出（M1 DoD：可导出结构化知识；M3 数据集构建的入口）。"""
        return {
            "exported_at": utc_now(),
            "schema_version": self.db.schema_version(),
            "nodes": [n.to_dict() for n in self.repo.find_nodes()],
            "relations": [r.to_dict() for r in self.repo.list_relations()],
            "counts": self.repo.counts(),
        }
"""统一配置（M0）。所有模块只从这里读路径与阈值，禁止散落硬编码。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "ontomesh_evo.db"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Config:
    db_path: Path = DEFAULT_DB_PATH
    # V0.1 四类校验里唯一的数值阈值：置信度准入线（只是准入信号，不等于事实正确）
    confidence_threshold: float = 0.60
    # 单条标题/正文长度上限，防止把整篇文档塞进一个节点
    max_title_chars: int = 200
    max_content_chars: int = 20000

    @classmethod
    def from_env(cls) -> "Config":
        db = os.environ.get("ONTOMESH_EVO_DB")
        return cls(
            db_path=Path(db).expanduser() if db else DEFAULT_DB_PATH,
            confidence_threshold=_env_float("ONTOMESH_EVO_CONF_THRESHOLD", 0.60),
        )
"""默认 MemoryReadPort 组装入口：让 AssistantRuntime 只依赖协议，不依赖具体适配器类。"""
from __future__ import annotations

from typing import Any

from cognitive.memory_port import MemoryReadPort


def open_memory_read_port(source: Any) -> MemoryReadPort:
    """根据可写/只读记忆对象或 Repository 构造统一只读读取端口。"""
    from cognitive.memory_reader_adapter import MemoryReaderAdapter
    return MemoryReaderAdapter(source)
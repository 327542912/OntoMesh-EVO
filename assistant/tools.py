"""工具权限框架（M2 加固）：HIGH 风险操作的授权绑定到「具体工具 + 具体参数」，一次性有效。

GPT 审阅指出：确认一次不能永久授权一类高风险操作，也要防止经由其他路径间接绕过。
因此 HIGH 工具：
  1. 必须先 issue_approval(name, **args) 申请令牌（绑定 name + 参数指纹 + 过期时间）；
  2. invoke(name, approval_token=..., **args) 时令牌必须匹配同一工具同一参数，且用后即焚；
  3. 任何不匹配/过期/复用 → PermissionRequired。
"""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class ToolRisk(str, Enum):
    LOW = "LOW"        # 只读查询
    MEDIUM = "MEDIUM"  # 产生草稿/可撤销写入
    HIGH = "HIGH"      # 不可逆或对外副作用，必须绑定参数的一次性授权


@dataclass
class Tool:
    name: str
    description: str
    risk: ToolRisk
    handler: Callable[..., Any]


class PermissionRequired(Exception):
    pass


def _args_fingerprint(kwargs: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(kwargs, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


class ToolRegistry:
    APPROVAL_TTL_SECONDS = 300

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._approvals: dict[str, dict[str, Any]] = {}
        self.audit_log: list[dict[str, Any]] = []

    def register(self, name: str, description: str, risk: ToolRisk, handler: Callable[..., Any]) -> None:
        if name in self._tools:
            raise ValueError(f"工具已注册: {name}")
        self._tools[name] = Tool(name=name, description=description, risk=risk, handler=handler)

    def list_tools(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description, "risk": t.risk.value}
                for t in self._tools.values()]

    # ---------- HIGH 风险授权 ----------
    def issue_approval(self, name: str, **kwargs: Any) -> str:
        """为一次具体的 HIGH 风险调用签发一次性令牌（由人类确认后调用）。"""
        if name not in self._tools:
            raise KeyError(f"未注册的工具: {name}")
        if self._tools[name].risk != ToolRisk.HIGH:
            raise ValueError(f"工具 {name} 不需要授权令牌（risk={self._tools[name].risk.value}）")
        token = "apr_" + secrets.token_hex(12)
        self._approvals[token] = {"name": name, "args": _args_fingerprint(kwargs), "issued_at": time.time(),
                                  "used": False}
        self.audit_log.append({"tool": name, "action": "APPROVAL_ISSUED", "args_fp": self._approvals[token]["args"]})
        return token

    def _consume_approval(self, name: str, kwargs: dict[str, Any], token: str | None) -> None:
        if not token:
            raise PermissionRequired(f"工具 {name} 为 HIGH 风险，必须先用 issue_approval(name, **相同参数) 取得一次性令牌")
        rec = self._approvals.get(token)
        if rec is None:
            raise PermissionRequired("授权令牌不存在")
        if rec["used"]:
            self.audit_log.append({"tool": name, "action": "APPROVAL_REUSED_REJECTED"})
            raise PermissionRequired("授权令牌已使用过，一次性有效")
        if time.time() - rec["issued_at"] > self.APPROVAL_TTL_SECONDS:
            raise PermissionRequired("授权令牌已过期")
        if rec["name"] != name or rec["args"] != _args_fingerprint(kwargs):
            self.audit_log.append({"tool": name, "action": "APPROVAL_MISMATCH_REJECTED"})
            raise PermissionRequired("授权令牌与本次调用的工具或参数不匹配")
        rec["used"] = True

    def invoke(self, name: str, approval_token: str | None = None, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"未注册的工具: {name}")
        tool = self._tools[name]
        if tool.risk == ToolRisk.HIGH:
            self._consume_approval(name, kwargs, approval_token)
        self.audit_log.append({"tool": name, "risk": tool.risk.value, "approved": tool.risk == ToolRisk.HIGH})
        return tool.handler(**kwargs)

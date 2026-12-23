"""TeacherAdapter 统一接口 + LocalTeacherAdapter（DEEPSEEK_LOCAL_WEIGHTS 路线，CPU 阶段只做适配与测试）。

设计目标（GPT 第六轮 / B 阶段本地部署准备）：
- 实现统一 TeacherAdapter 接口；LocalTeacherAdapter 支持指定 model_path / revision / 推理后端；
- 不依赖 DeepSeek API Key（绝不读取环境变量里的任何 key；本地服务如需要占位 Authorization 用固定字符串）；
- 输出与现有 Teacher runner 兼容（call() 返回与 call_chat_completion 同构的 dict）；
- 保存模型标识、运行参数和响应元数据（identity() 进 run_manifest；响应含 response_model / finish_reason）；
- 支持超时、异常（返回 error 字段而非抛出），由 runner 逐条留档；
- 只允许本机/私网地址，拒绝公网第三方 API（防止误走 DEEPSEEK_API）。
当前环境（2 核 CPU / 4GB / 无 GPU）不加载权重、不启动推理服务。
"""
from __future__ import annotations

import ipaddress
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

ALLOWED_BACKENDS = ("vllm", "sglang", "llamacpp_server", "openai_compatible_local")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class TeacherAdapter(ABC):
    """Teacher 推理后端统一接口。messages 为 OpenAI 风格 [{"role","content"}]。"""

    adapter_id: str = "teacher_base"

    @abstractmethod
    def identity(self) -> dict[str, Any]:
        """返回写进 run_manifest 的身份/配置（model_path、revision、backend 等）。"""

    @abstractmethod
    def call(self, messages: list[dict[str, str]], *, temperature: float, max_tokens: int,
             top_p: float | None = None, seed: int | None = None, timeout: float = 120.0) -> dict[str, Any]:
        """返回 {http_status, raw_body, parsed, latency_ms, error}（与 call_chat_completion 同构）。"""

    def close(self) -> None:  # 可选清理
        return None


def _check_local_url(base_url: str, *, allow_private_network: bool) -> None:
    u = urllib.parse.urlparse(base_url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"base_url 非法：{base_url!r}")
    host = u.hostname.lower()
    if host in LOOPBACK_HOSTS:
        return
    if allow_private_network:
        try:
            if ipaddress.ip_address(host).is_private:
                return
        except ValueError:
            pass
    raise ValueError(
        f"LocalTeacherAdapter 拒绝非本机/非私网地址：{base_url!r}。"
        "本地权重路线禁止调用公网 API（如 api.deepseek.com）；如推理服务在私网另一台机器，请显式传 allow_private_network=True。"
    )


class LocalTeacherAdapter(TeacherAdapter):
    """本地 OpenAI 兼容推理服务（vLLM / SGLang / llama.cpp server / 其他本地兼容服务）适配器。

    只做 HTTP 调用，不导入 torch、不加载权重、不下载任何文件、不读环境变量。
    """

    adapter_id = "local_teacher"

    def __init__(self, *, model_path: str, revision: str = "", backend: str = "vllm",
                 base_url: str = "http://127.0.0.1:8000/v1", served_model_name: str | None = None,
                 quantization: str = "bf16", allow_private_network: bool = False,
                 extra_identity: dict[str, Any] | None = None):
        if backend not in ALLOWED_BACKENDS:
            raise ValueError(f"未知本地推理后端 {backend!r}；可选 {ALLOWED_BACKENDS}")
        if not model_path:
            raise ValueError("LocalTeacherAdapter 需要 model_path（本地权重目录或仓库名+revision）")
        _check_local_url(base_url, allow_private_network=allow_private_network)
        self.model_path = model_path
        self.revision = revision
        self.backend = backend
        self.base_url = base_url.rstrip("/")
        self.served_model_name = served_model_name or "local-model"
        self.quantization = quantization
        self.allow_private_network = allow_private_network
        self.extra_identity = dict(extra_identity or {})
        self._local_auth = "local-no-key"   # 占位，不是任何 API key；本地服务常忽略 Authorization

    def identity(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "backend": self.backend,
            "model_path": self.model_path,
            "revision": self.revision or "未记录（下载/部署时必须填写 revision/commit）",
            "served_model_name": self.served_model_name,
            "quantization": self.quantization,
            "base_url": self.base_url,
            "api_key_required": False,
            "allow_private_network": self.allow_private_network,
            **self.extra_identity,
        }

    def call(self, messages, *, temperature, max_tokens, top_p=None, seed=None, timeout=120.0) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.served_model_name,
            "messages": messages,          # 原样使用冻结题面，不追加提示
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if seed is not None:
            payload["seed"] = seed
        url = self.base_url + "/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self._local_auth}"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                status = resp.status
            error = None
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
            status = e.code
            error = f"HTTPError {e.code}"
        except Exception as e:  # 超时、连接拒绝、DNS 等 → 返回 error 供 runner 留档
            raw, status, error = "", None, f"{type(e).__name__}: {e}"
        latency_ms = int((time.perf_counter() - t0) * 1000)
        parsed = None
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = None
        return {"http_status": status, "raw_body": raw, "parsed": parsed, "latency_ms": latency_ms, "error": error}
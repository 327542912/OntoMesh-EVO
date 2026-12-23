"""M8.2 固定基线推理网关：未准入模型直接拒绝初始化，加载后不热切换。"""
from __future__ import annotations
from pathlib import Path
from typing import Any
from deployment.model_admission import evaluate_model_admission


class ModelNotAdmittedError(PermissionError):
    pass


class FixedBaselineGateway:
    """只封装一个已准入固定基线；不读取实验 checkpoint、不自动挂 LoRA。"""

    def __init__(self, *, registry_path: Path | str, model_id: str, adapter_factory=None,
                 base_dir: Path | str | None = None):
        self.registry_path = Path(registry_path)
        self.model_id = model_id
        self._adapter_factory = adapter_factory
        self._base_dir = base_dir
        self._adapter = None
        self._decision = None
        self._generation_defaults: dict[str, Any] = {}

    def initialize(self) -> dict[str, Any]:
        decision = evaluate_model_admission(self.registry_path, self.model_id, base_dir=self._base_dir)
        self._decision = decision
        if not decision.get("admitted"):
            raise ModelNotAdmittedError(f"{decision['code']}: {decision['message']}")
        inference = decision.get("inference") or {}
        self._generation_defaults = {k: inference[k] for k in ("max_new_tokens", "temperature", "top_p")
                                     if k in inference}
        if self._adapter_factory is None:
            from model.adapter import make_adapter
            kind = decision.get("adapter_kind", "hf")
            if kind == "llamacpp":
                inference = decision.get("inference") or {}
                allowed = {k: inference[k] for k in ("n_ctx", "n_threads", "n_batch", "verbose", "disable_thinking", "warmup")
                           if k in inference}
                adapter = make_adapter("llamacpp", model_path=decision["weights_path"], role="BASE", **allowed)
            else:
                adapter = make_adapter("hf", model_path=decision["model_path"], role="BASE")
        else:
            try:
                adapter = self._adapter_factory(decision)
            except TypeError:
                adapter = self._adapter_factory()
        adapter.load()
        self._adapter = adapter
        return {"ok": True, "decision": decision, "adapter": adapter.describe()}

    def chat(self, messages: list[dict[str, str]], **kwargs: Any):
        if self._adapter is None:
            raise RuntimeError("Gateway 尚未 initialize() 或未获准入")
        return self._adapter.generate(messages, **kwargs)

    @property
    def generation_defaults(self) -> dict[str, Any]:
        return dict(self._generation_defaults)

    # 兼容 AssistantRuntime 的 ModelAdapter 协议（只读单基线）。
    @property
    def is_loaded(self) -> bool:
        return self._adapter is not None

    @property
    def adapter_id(self) -> str:
        return self._adapter.adapter_id if self._adapter is not None else "unloaded"

    def load(self) -> None:
        if self._adapter is None:
            self.initialize()

    def generate(self, messages: list[dict[str, str]], **kwargs: Any):
        return self.chat(messages, **kwargs)

    def unload(self) -> None:
        if self._adapter is not None:
            self._adapter.unload()
        self._adapter = None

    def describe(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "loaded": self._adapter is not None,
                "decision": self._decision}

"""ModelAdapter 抽象（M2）：记忆层/助手层只认这个接口，换底座不改上层代码。

计划 §3：ModelAdapter：HF / LlamaCpp / OntoMeshAdapter 可换；CPU 上只验证接口与组装，不出任何能力结论。
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationResult:
    text: str
    model_id: str
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


class ModelAdapter(ABC):
    """所有推理后端的统一接口。messages 采用 OpenAI 风格 [{"role","content"}]。"""

    adapter_id: str = "base"
    model_id: str = "unknown"
    role: str = "STUDENT"          # BASE / STUDENT / ONTOMESH_STUDENT / TEACHER
    is_remote: bool = False

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 256,
                 temperature: float = 0.7, **kwargs: Any) -> GenerationResult: ...

    @property
    def is_loaded(self) -> bool:
        return bool(getattr(self, "_loaded", False))

    def describe(self) -> dict[str, Any]:
        return {"adapter_id": self.adapter_id, "model_id": self.model_id,
                "role": self.role, "is_remote": self.is_remote, "loaded": self.is_loaded}


class EchoAdapter(ModelAdapter):
    """无模型的测试/垫片后端：只回显最后一条用户消息。仅用于验证运行时管线。"""
    adapter_id = "echo"
    role = "STUB"

    def __init__(self, model_id: str = "echo-stub"):
        self.model_id = model_id
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def generate(self, messages, max_new_tokens=256, temperature=0.7, **kwargs):
        t0 = time.time()
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        return GenerationResult(text=f"[echo:{self.model_id}] {last_user}", model_id=self.model_id,
                                latency_ms=(time.time() - t0) * 1000, meta={"stub": True})


class HuggingFaceAdapter(ModelAdapter):
    """本地 HF 模型（1.5B–3B Student 的正路）。延迟 import torch/transformers，CPU 无 GPU 也能登记配置。"""
    adapter_id = "hf"

    def __init__(self, model_path: str, role: str = "STUDENT", device: str | None = None,
                 torch_dtype: str = "auto", trust_remote_code: bool = False):
        self.model_id = model_path
        self.role = role
        self.device = device
        self.torch_dtype = torch_dtype
        self.trust_remote_code = trust_remote_code
        self._loaded = False
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover - 环境相关
            raise RuntimeError("HuggingFaceAdapter 需要 torch 与 transformers；CPU 阶段请使用 EchoAdapter 验证管线") from e
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=self.trust_remote_code)
        kwargs = {"torch_dtype": self.torch_dtype, "trust_remote_code": self.trust_remote_code}
        # 只有显式指定 device 时传 device_map；CPU 部署不依赖 accelerate。
        if self.device:
            kwargs["device_map"] = self.device
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self._model.eval()
        self._loaded = True

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._loaded = False
        try:
            import torch, gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(self, messages, max_new_tokens=256, temperature=0.7, **kwargs):
        if not self.is_loaded:
            raise RuntimeError("Adapter 未 load()")
        import torch
        t0 = time.time()
        try:
            # Qwen3 等模型支持关闭 thinking，避免把输出预算耗在 <think> 上；不支持则退回默认模板。
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                         enable_thinking=False)
        except TypeError:
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens,
                                       do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                       pad_token_id=self._tokenizer.eos_token_id)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return GenerationResult(text=text.strip(), model_id=self.model_id,
                                latency_ms=(time.time() - t0) * 1000)


class LlamaCppAdapter(ModelAdapter):
    """本地 GGUF/CPU 推理后端（llama.cpp）：只做推理，不做自定义架构训练。

    适用于 4GB 内存级别的 Q4 量化模型；默认 n_ctx=2048、关闭 thinking。
    """
    adapter_id = "llamacpp"

    def __init__(self, model_path: str, role: str = "STUDENT", n_ctx: int = 2048,
                 n_threads: int | None = None, n_batch: int = 256, verbose: bool = False,
                 disable_thinking: bool = True, warmup: bool = False):
        self.model_id = model_path
        self.role = role
        self.n_ctx = int(n_ctx)
        self.n_threads = n_threads
        self.n_batch = int(n_batch)
        self.verbose = bool(verbose)
        self.disable_thinking = bool(disable_thinking)
        self.warmup = bool(warmup)
        self._loaded = False
        self._llm = None

    def load(self) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError("LlamaCppAdapter 需要 llama-cpp-python（未安装）") from e
        self._llm = Llama(
            model_path=self.model_id, n_ctx=self.n_ctx, n_threads=self.n_threads,
            n_batch=self.n_batch, n_gpu_layers=0, use_mmap=True, verbose=self.verbose,
        )
        self._loaded = True
        if self.warmup:
            # 1 token 预热：把 mmap 权重页载入并初始化 KV/计算图，避免首个用户请求卡顿。
            try:
                try:
                    self._llm.create_chat_completion(
                        messages=[{"role": "user", "content": "你好"}], max_tokens=1,
                        temperature=0.0, chat_template_kwargs={"enable_thinking": False})
                except TypeError:
                    self._llm.create_chat_completion(
                        messages=[{"role": "user", "content": "你好"}], max_tokens=1, temperature=0.0)
            except Exception:
                pass

    def unload(self) -> None:
        self._llm = None
        self._loaded = False

    def generate(self, messages, max_new_tokens=256, temperature=0.7, **kwargs):
        if not self.is_loaded:
            raise RuntimeError("Adapter 未 load()")
        t0 = time.time()
        base = {"messages": messages, "max_tokens": int(max_new_tokens),
                "temperature": 0.0 if temperature <= 0 else float(temperature),
                "top_p": float(kwargs.get("top_p", 0.9))}
        try:
            if self.disable_thinking:
                # Qwen3/Qwen3.5 系列在 chat template 中支持 enable_thinking；
                # 较老 llama-cpp-python 不接受该参数时回退到默认模板。
                try:
                    res = self._llm.create_chat_completion(
                        **base, chat_template_kwargs={"enable_thinking": False})
                except TypeError:
                    res = self._llm.create_chat_completion(**base)
            else:
                res = self._llm.create_chat_completion(**base)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"llama.cpp 生成失败: {exc}") from exc
        msg = res["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        usage = res.get("usage") or {}
        self.last_generation_info = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "max_new_tokens": int(max_new_tokens),
        }
        return GenerationResult(text=text, model_id=self.model_id,
                                latency_ms=(time.time() - t0) * 1000,
                                meta={"usage": usage})

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update({"n_ctx": self.n_ctx, "n_threads": self.n_threads,
                  "disable_thinking": self.disable_thinking})
        return d


class OntoMeshAdapter(ModelAdapter):
    """三通道 OntoMesh 自定义架构适配器占位（M5 GPU 阶段实现），接口先行。"""
    adapter_id = "ontomesh"

    def __init__(self, checkpoint_path: str, role: str = "ONTOMESH_STUDENT"):
        self.model_id = checkpoint_path
        self.role = role
        self._loaded = False

    def load(self) -> None:
        raise NotImplementedError("OntoMeshAdapter 属 M5 GPU 阶段；CPU 阶段禁止做架构实验")

    def unload(self) -> None:
        self._loaded = False

    def generate(self, messages, max_new_tokens=256, temperature=0.7, **kwargs):
        raise NotImplementedError("OntoMeshAdapter 属 M5 GPU 阶段")


ADAPTER_REGISTRY: dict[str, type[ModelAdapter]] = {
    "echo": EchoAdapter, "hf": HuggingFaceAdapter, "llamacpp": LlamaCppAdapter, "ontomesh": OntoMeshAdapter,
}


def make_adapter(kind: str, model_path: str = "", **kwargs) -> ModelAdapter:
    if kind not in ADAPTER_REGISTRY:
        raise ValueError(f"未知 adapter 类型: {kind}；可选 {sorted(ADAPTER_REGISTRY)}")
    cls = ADAPTER_REGISTRY[kind]
    if kind == "echo":
        return cls(**kwargs)
    if not model_path:
        raise ValueError(f"{kind} adapter 需要 model_path")
    return cls(model_path, **kwargs)
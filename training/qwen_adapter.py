"""M5-B/M5-C 本地 Qwen3 探针适配器：只加载显式本地模型目录（可用 LoRA adapter），不联网、不训练。

真实模型目录到位后：
- M5-B 未微调基线：`QwenProbeAdapter(model_dir=..., model_id=...)`，`adapter_dir=None`；
- M5-C LoRA 后评估：同一底座 + `adapter_dir=.../adapter`。
输出只交给 `training.probe_eval` 留档与机械统计；真实效果仍需盲评。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from training.probe_eval import ProbeEvalError


class QwenProbeAdapter:
    is_real_model = True

    def __init__(self, *, model_dir: Path | str, model_id: str, adapter_dir: Path | str | None = None,
                 dtype: str = "float32", device: str = "cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if dtype not in ("float32", "bfloat16"):
            raise ProbeEvalError("dtype 仅支持 float32/bfloat16")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ProbeEvalError("model_id 必须非空")
        md = Path(model_dir)
        if not md.is_dir():
            raise ProbeEvalError(f"本地模型目录不存在（不自动下载）: {md}")
        self.model_id = model_id.strip()
        self.model_dir = str(md)
        self.adapter_dir = str(adapter_dir) if adapter_dir is not None else None
        self.adapter_id = f"qwen-local:{self.model_id}" + (f"+lora:{Path(adapter_dir).name}" if adapter_dir else "")
        self.is_adapter = adapter_dir is not None
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(md), local_files_only=True, trust_remote_code=False)
            self.model = AutoModelForCausalLM.from_pretrained(
                str(md), local_files_only=True, trust_remote_code=False,
                torch_dtype=getattr(torch, dtype), low_cpu_mem_usage=True)
        except Exception as exc:  # noqa: BLE001
            raise ProbeEvalError(f"加载本地模型目录失败（不会联网下载）: {exc}") from exc
        if adapter_dir is not None:
            ad = Path(adapter_dir)
            if not (ad / "adapter_config.json").is_file() or not (ad / "adapter_model.pt").is_file():
                raise ProbeEvalError(f"LoRA adapter 目录不完整: {ad}")
            from training.lora import load_adapter_dir
            try:
                load_adapter_dir(self.model, ad)
            except Exception as exc:  # noqa: BLE001
                raise ProbeEvalError(f"加载 LoRA adapter 失败: {exc}") from exc
        self.model.to(device)
        self.model.eval()
        self.device = device

    def generate(self, prompt: str, *, enable_thinking: bool, do_sample: bool,
                 max_new_tokens: int) -> str:
        import torch
        if do_sample is not False:
            raise ProbeEvalError("冻结评估协议只允许 greedy（do_sample=False）")
        if not isinstance(prompt, str) or not prompt:
            raise ProbeEvalError("prompt 必须是非空字符串")
        msgs = [{"role": "user", "content": prompt}]
        enc = self.tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True,
            enable_thinking=bool(enable_thinking), return_dict=True)
        ids = torch.tensor([list(enc["input_ids"])], dtype=torch.long, device=self.device)
        attention = torch.ones_like(ids)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        with torch.no_grad():
            out = self.model.generate(
                input_ids=ids, attention_mask=attention, max_new_tokens=int(max_new_tokens),
                do_sample=False, pad_token_id=pad_id, eos_token_id=self.tokenizer.eos_token_id)
        gen_ids = out[0, ids.shape[1]:].tolist()
        self.last_generation_info = {
            "prompt_token_count": int(ids.shape[1]),
            "generated_token_count": len(gen_ids),
            "max_new_tokens": int(max_new_tokens),
            "truncated": len(gen_ids) >= int(max_new_tokens),
        }
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

    def metadata(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "model_dir": self.model_dir,
                "adapter_dir": self.adapter_dir, "is_adapter": self.is_adapter,
                "adapter_id": self.adapter_id, "device": self.device}
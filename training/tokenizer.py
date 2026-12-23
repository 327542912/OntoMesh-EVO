"""字节级分词器（M4.1）：

为什么不从零训练 BPE/加载外部 tokenizer：CPU 冒烟阶段要的是零依赖、确定性、可复现；
UTF-8 字节覆盖任意中文/英文/符号，词表固定 256 + 3 个特殊 token。
代价是序列变长、语义效率低——只适合验证训练/评估/回滚链路，不代表最终 Student 的 tokenizer。
"""
from __future__ import annotations

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
VOCAB_SIZE = 259


class ByteTokenizer:
    vocab_size = VOCAB_SIZE
    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = list((text or "").encode("utf-8"))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for i in ids:
            i = int(i)
            if i == EOS_ID:
                break
            if 0 <= i < 256:
                out.append(i)
        return out.decode("utf-8", errors="replace")

    def state_dict(self) -> dict:
        return {"type": "byte", "vocab_size": VOCAB_SIZE, "pad_id": PAD_ID, "bos_id": BOS_ID, "eos_id": EOS_ID}

    @classmethod
    def from_state_dict(cls, d: dict) -> "ByteTokenizer":
        if d.get("type") != "byte":
            raise ValueError(f"不支持的分词器类型: {d.get('type')}")
        return cls()
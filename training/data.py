"""M4.1 数据集打包：从已冻结导出（ontomesh-research v0.2.0）读取 splits，构造 prompt+answer 训练样本。

- 只读已审核（APPROVED）导出文件，不直接读数据库、不自动把模型输出写回；
- 损失只算 assistant 答案 token（prompt 部分 label=-100），等价于 Response 蒸馏的序列级模仿；
- 这是规则构建的审核样本，不是 Teacher 生成数据；Teacher 数据仍 BLOCKED_GPU。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from training.tokenizer import PAD_ID, EOS_ID


def load_export(path: Path | str) -> dict:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if "splits" not in data or not all(k in data["splits"] for k in ("train", "val", "test")):
        raise ValueError("导出文件缺 splits.train/val/test")
    return data


def item_texts(item: dict) -> tuple[str, str]:
    prompt = "\n".join(m["content"] for m in item["messages"] if m.get("role") == "user") + "\n答："
    answer = "\n".join(m["content"] for m in item["messages"] if m.get("role") == "assistant")
    return prompt, answer


def encode_example(item: dict, tokenizer, max_seq_len: int) -> dict:
    prompt, answer = item_texts(item)
    p_ids = tokenizer.encode(prompt)
    a_ids = tokenizer.encode(answer) + [EOS_ID]
    truncated = False
    if len(p_ids) + len(a_ids) > max_seq_len:
        truncated = True
        max_prompt = max_seq_len - min(len(a_ids), max(8, max_seq_len // 2))
        p_ids = p_ids[:max(1, max_prompt)]
        remain = max_seq_len - len(p_ids)
        a_ids = a_ids[:remain]
        if not a_ids or a_ids[-1] != EOS_ID:
            # 保证最后一个是 EOS（覆盖最后一位）且至少保留 1 个答案 token
            if remain >= 1:
                a_ids = a_ids[:remain - 1] + [EOS_ID]
            else:
                p_ids = p_ids[:max_seq_len - 1]
                a_ids = [EOS_ID]
    ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    assert len(ids) == len(labels) <= max_seq_len
    return {"id": item["id"], "sample_type": item["sample_type"], "prompt_ids": p_ids,
            "answer_ids": a_ids, "ids": ids, "labels": labels, "truncated": truncated}


class PackedSplit(torch.utils.data.Dataset):
    def __init__(self, items: list[dict], tokenizer, max_seq_len: int):
        self.examples = [encode_example(it, tokenizer, max_seq_len) for it in items]
        self.pad_id = getattr(tokenizer, "pad_id", PAD_ID)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

    def collate(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        T = max(len(x["ids"]) for x in batch)
        B = len(batch)
        ids = torch.full((B, T), self.pad_id, dtype=torch.long)
        labels = torch.full((B, T), -100, dtype=torch.long)
        for i, x in enumerate(batch):
            n = len(x["ids"])
            ids[i, :n] = torch.tensor(x["ids"], dtype=torch.long)
            labels[i, :n] = torch.tensor(x["labels"], dtype=torch.long)
        # 输入是 ids[:, :-1]，目标是 labels[:, 1:]；因此模型输入统一去掉最后一个位置
        x = ids[:, :-1]
        y = labels[:, 1:].clone()
        # 最后一个位置的 padding 也被 -100 屏蔽；首位置没有前驱 → label 不可能在位置 0 的 answer（prompt 非空）
        return {"input_ids": x, "labels": y}
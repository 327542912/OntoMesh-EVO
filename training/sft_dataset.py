"""M5-C SFT 数据冻结：将 `ontomesh-research` 导出中的 train split 编成 Qwen ChatML token 序列与答案掩码。

边界：
- 只允许 train split；强制 train 与 val/test 来源组、样本 id 完全隔离；
- 仅使用本地冻结的 tokenizer 快照（不下载/加载模型权重）；
- prompt 与 ChatML 控制 token 全部 label=-100，仅 assistant 回答及结束 token 计入损失；
- 产物目录不可变；不修改原始数据集、不写真实研究库、不启动训练。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

DATASET_PATH = Path("data/ontomesh-research_v0.3.0.json")
SFT_FORMAT = "ontomesh-qwen-sft/1"


class SftDataError(ValueError):
    """SFT 数据构造或校验失败。"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_export(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SftDataError(f"数据集不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict) or "splits" not in data or "dataset" not in data:
        raise SftDataError("数据集缺 dataset/splits")
    for split in ("train", "val", "test"):
        if not isinstance(data["splits"].get(split), list):
            raise SftDataError(f"数据集缺 split: {split}")
    return data


def _extract_prompt_answer(item: dict[str, Any]) -> tuple[str, str]:
    if not isinstance(item, dict) or not isinstance(item.get("messages"), list):
        raise SftDataError(f"样本 {item.get('id') if isinstance(item, dict) else '?'} 缺 messages")
    msgs = item["messages"]
    roles = [m.get("role") for m in msgs if isinstance(m, dict)]
    if roles != ["user", "assistant"]:
        raise SftDataError(f"样本 {item.get('id')} 必须恰为 user→assistant 两条消息，实际 {roles}")
    prompt, answer = msgs[0].get("content"), msgs[1].get("content")
    if not isinstance(prompt, str) or not prompt.strip():
        raise SftDataError(f"样本 {item.get('id')} prompt 为空")
    if not isinstance(answer, str) or not answer.strip():
        raise SftDataError(f"样本 {item.get('id')} assistant answer 为空")
    return prompt, answer


def _load_tokenizer(tokenizer_dir: Path):
    from transformers import AutoTokenizer
    if not tokenizer_dir.is_dir():
        raise SftDataError(f"tokenizer 快照目录不存在: {tokenizer_dir}")
    try:
        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, trust_remote_code=False)
    except Exception as exc:  # noqa: BLE001
        raise SftDataError(f"加载本地 tokenizer 快照失败: {exc}") from exc
    if tok.pad_token_id is None:
        raise SftDataError("tokenizer 缺 pad_token_id")
    return tok


def _tokenize_pair(tok, prompt: str, answer: str, max_seq_len: int) -> dict[str, Any]:
    msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    full = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False,
                                   enable_thinking=False, return_dict=True)["input_ids"]
    prefix = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True,
                                     enable_thinking=False, return_dict=True)["input_ids"]
    full = list(full); prefix = list(prefix)
    if not full or len(prefix) >= len(full):
        raise SftDataError("chat template 未产生 assistant 回答 token")
    if full[:len(prefix)] != prefix:
        raise SftDataError("assistant 前缀 token 与完整序列不一致，无法可靠构造掩码")
    if len(full) > max_seq_len:
        raise SftDataError(f"样本长度 {len(full)} 超过 max_seq_len={max_seq_len}（当前策略拒绝截断答案）")
    labels = [-100] * len(prefix) + full[len(prefix):]
    return {"input_ids": full, "labels": labels, "prompt_token_count": len(prefix),
            "answer_token_count": len(full) - len(prefix), "total_token_count": len(full)}


def build_sft_dataset(*, dataset_path: Path | str = DATASET_PATH, tokenizer_dir: Path | str,
                      out_dir: Path | str, max_seq_len: int = 1024,
                      model_key: str = "qwen3_0_6b") -> dict[str, Any]:
    dp = Path(dataset_path)
    export = _load_export(dp)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"输出目录非空，拒绝覆盖冻结 SFT 数据: {out}")
    train = export["splits"]["train"]
    val = export["splits"]["val"]
    test = export["splits"]["test"]
    if not train:
        raise SftDataError("train split 为空")
    train_ids = [x.get("id") for x in train]
    if len(set(train_ids)) != len(train_ids):
        raise SftDataError("train 样本 id 重复")
    eval_ids = {x.get("id") for x in val + test}
    if set(train_ids) & eval_ids:
        raise SftDataError("train 与 val/test 样本 id 重叠，拒绝构建")
    train_groups = {x.get("source_group_id") for x in train}
    eval_groups = {x.get("source_group_id") for x in val + test}
    if None in train_groups:
        raise SftDataError("train 样本缺 source_group_id")
    if train_groups & eval_groups:
        raise SftDataError(f"train 与 val/test 来源组重叠: {sorted(train_groups & eval_groups)[:5]}")

    tok = _load_tokenizer(Path(tokenizer_dir))
    records = []
    for item in train:
        prompt, answer = _extract_prompt_answer(item)
        enc = _tokenize_pair(tok, prompt, answer, max_seq_len)
        records.append({
            "id": item["id"], "sample_type": item.get("sample_type"),
            "source_group_id": item.get("source_group_id"),
            "messages": item["messages"], **enc,
        })
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "train_v0.1.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tok_manifest = Path(tokenizer_dir).parent / "manifest.json"
    by_type: dict[str, int] = {}
    by_group: dict[str, int] = {}
    for r in records:
        by_type[r["sample_type"]] = by_type.get(r["sample_type"], 0) + 1
        by_group[r["source_group_id"]] = by_group.get(r["source_group_id"], 0) + 1
    manifest = {
        "format": SFT_FORMAT, "status": "FROZEN_FOR_M5C",
        "dataset": {**{k: export["dataset"].get(k) for k in ("id", "name", "version", "manifest_hash")},
                    "export_path": str(dp), "export_sha256": _sha256_file(dp)},
        "split": "train",
        "splits_excluded_from_training": ["val", "test"],
        "leakage_checks": {"train_val_test_id_overlap": 0,
                           "train_val_test_source_group_overlap": 0,
                           "train_groups": len(train_groups), "excluded_sample_ids": sorted(eval_ids)},
        "tokenizer": {"snapshot_dir": str(tokenizer_dir), "model_key": model_key,
                      "snapshot_manifest": str(tok_manifest) if tok_manifest.is_file() else None,
                      "snapshot_manifest_sha256": _sha256_file(tok_manifest) if tok_manifest.is_file() else None},
        "chat_template": {"apply_chat_template": True, "enable_thinking": False,
                          "loss_mask": "仅 assistant 回答与 <|im_end|> 计损失；user/系统/模板控制 token 全部 -100",
                          "max_seq_len": max_seq_len, "truncation": "none（超长直接拒绝）"},
        "n_samples": len(records), "sample_ids": sorted(train_ids),
        "by_type": dict(sorted(by_type.items())), "by_source_group": dict(sorted(by_group.items())),
        "total_tokens": sum(r["total_token_count"] for r in records),
        "total_prompt_tokens": sum(r["prompt_token_count"] for r in records),
        "total_supervised_answer_tokens": sum(r["answer_token_count"] for r in records),
        "max_observed_len": max(r["total_token_count"] for r in records),
        "jsonl_file": jsonl_path.name, "jsonl_sha256": _sha256_file(jsonl_path),
        "note": "Qwen3-0.6B 正式 SFT/LoRA 的冻结 CPU 数据准备；仅 train64，不下载/加载权重、不启动训练。",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def verify_sft_dataset(out_dir: Path | str) -> dict[str, Any]:
    d = Path(out_dir)
    reasons: list[str] = []
    mp = d / "manifest.json"
    if not mp.is_file():
        return {"ok": False, "reasons": ["manifest.json 缺失"]}
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except ValueError as exc:
        return {"ok": False, "reasons": [f"manifest.json 非法: {exc}"]}
    if m.get("format") != SFT_FORMAT:
        reasons.append("format 不匹配")
    jp = d / str(m.get("jsonl_file", ""))
    if not jp.is_file():
        reasons.append("jsonl 缺失")
    elif _sha256_file(jp) != m.get("jsonl_sha256"):
        reasons.append("jsonl SHA256 与清单不一致")
    if not reasons:
        rows = [json.loads(line) for line in jp.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != m.get("n_samples"):
            reasons.append("样本数与清单不一致")
        max_len = int(m.get("chat_template", {}).get("max_seq_len", 0))
        for r in rows:
            ids, labels = r.get("input_ids"), r.get("labels")
            if not isinstance(ids, list) or not isinstance(labels, list) or len(ids) != len(labels) or not ids:
                reasons.append(f"样本 {r.get('id')} 的 ids/labels 非法"); break
            if len(ids) > max_len:
                reasons.append(f"样本 {r.get('id')} 超过 max_seq_len"); break
            n_prompt = r.get("prompt_token_count")
            if any(x != -100 for x in labels[:n_prompt]):
                reasons.append(f"样本 {r.get('id')} prompt 段泄漏损失"); break
            if any(x == -100 for x in labels[n_prompt:]):
                reasons.append(f"样本 {r.get('id')} answer 段被错误屏蔽"); break
            if labels[n_prompt:] != ids[n_prompt:]:
                reasons.append(f"样本 {r.get('id')} labels 与 answer token 不一致"); break
        if not reasons:
            if sorted(r["id"] for r in rows) != sorted(m.get("sample_ids", [])):
                reasons.append("样本 id 集合与清单不一致")
            if sum(r["answer_token_count"] for r in rows) != m.get("total_supervised_answer_tokens"):
                reasons.append("监督 token 总数与清单不一致")
    return {"ok": not reasons, "reasons": reasons, "path": str(d),
            "n_samples": m.get("n_samples"), "jsonl_sha256": m.get("jsonl_sha256")}
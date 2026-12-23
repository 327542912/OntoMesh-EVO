"""v0.7 诊断轮公共工具：通用 tokenizer 适配、编码/生成与 L1–L3 小型读取任务。

不训练 Qwen 模型、不读取 Qwen 权重；仅离线加载已冻结的 Qwen tokenizer 快照做编码层对照。
"""
from __future__ import annotations

import json, math, random, re, time
from pathlib import Path
import torch

from training.tokenizer import ByteTokenizer, EOS_ID
from training.tiny_gpt import TinyGPT, TinyGPTConfig, count_parameters

ROOT = Path(__file__).resolve().parent.parent
QWEN_TOK_DIR = ROOT / "data/student_eval/tokenizer_snapshots/qwen3_0_6b"
V7_ROOT = ROOT / "data/diagnostics_v0.7"
V7_ROOT.mkdir(parents=True, exist_ok=True)

FACTS = [
    {"id": "F1", "attr": "退货申请期限", "value": "10天", "train_q": "退货申请期限是多少天？"},
    {"id": "F2", "attr": "退货审核时效", "value": "3个工作日", "train_q": "退货审核时效是多久？"},
    {"id": "F3", "attr": "退款到账周期", "value": "5个工作日", "train_q": "退款到账周期是多久？"},
    {"id": "F4", "attr": "发票补开期限", "value": "30天", "train_q": "发票补开期限是几天？"},
    {"id": "F5", "attr": "会员积分有效期", "value": "1年", "train_q": "会员积分有效期是多久？"},
    {"id": "F6", "attr": "保修起始日", "value": "签收日", "train_q": "保修起始日是哪天？"},
    {"id": "N1", "attr": "换货办理期限", "value": "15天", "train_q": "换货办理期限是几天？"},
    {"id": "N2", "attr": "客服服务时间", "value": "9点至18点", "train_q": "客服服务时间是几点？"},
]


def norm(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip()).rstrip("。.!！?").lower()


class QwenTokenizerAdapter:
    """只读本地 tokenizer.json 的适配器，接口与 ByteTokenizer 对齐（encode/decode/eos_id/pad_id）。"""

    def __init__(self, path: Path = QWEN_TOK_DIR):
        from transformers import AutoTokenizer
        self.path = str(path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        self.vocab_size = len(self.tokenizer)
        self.eos_id = int(self.tokenizer.eos_token_id)
        pad = self.tokenizer.pad_token_id
        self.pad_id = int(pad) if pad is not None else self.eos_id
        self.type = "qwen3_0_6b_tokenizer_json"

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = list(self.tokenizer.encode(text or "", add_special_tokens=False))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            out.append(i)
        return self.tokenizer.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def pieces(self, text: str) -> list[str]:
        return [self.tokenizer.decode([i], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                for i in self.tokenizer.encode(text, add_special_tokens=False)]

    def state_dict(self) -> dict:
        return {"type": self.type, "path": self.path, "vocab_size": self.vocab_size,
                "eos_id": self.eos_id, "pad_id": self.pad_id}


def make_tokenizer(name: str):
    if name == "byte":
        return ByteTokenizer()
    if name == "qwen":
        return QwenTokenizerAdapter()
    raise ValueError(name)


def encode_padded_generic(prompt: str, answer: str, tok, seq_len: int):
    p = tok.encode(prompt + "\n答：")
    a = tok.encode(answer) + [tok.eos_id]
    ids = p + a
    labels = ([-100] * len(p)) + a
    assert len(ids) <= seq_len, (len(ids), seq_len, prompt, answer)
    pad = seq_len - len(ids)
    return (
        torch.tensor([ids + [tok.pad_id] * pad]),
        torch.tensor([labels + [-100] * pad]),
    )


@torch.no_grad()
def generate_text(model: TinyGPT, tok, prompt: str, max_new_tokens: int = 64) -> str:
    model.eval()
    ids = tok.encode(prompt + "\n答：")
    out = list(ids)
    for _ in range(max_new_tokens):
        x = torch.tensor([out[-model.cfg.max_seq_len:]], dtype=torch.long)
        logits, _ = model(x)
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt == tok.eos_id:
            break
        out.append(nxt)
        # byte tokenizer 只允许 0..255 进入解码；非法 token 直接截断为乱码
        if tok.vocab_size == 259 and nxt >= 259:
            break
    return tok.decode(out[len(ids):])


def exact_match(raw: str, expected: str) -> bool:
    return norm(raw) == norm(expected)


def build_level_items(level: str, permuted: bool = False, seed: int = 7):
    """构造 L1/L2/L3 的 train(2 模板/事实) 与 held-out test(3 模板/事实)。

    permuted=True 时按 seed 对 8 个事实的 value 做确定性随机置换（ID/属性/问句保留原位），
    用于控制“固定编号-数值”或固定语义先验。
    """
    values = [f["value"] for f in FACTS]
    if permuted:
        r = random.Random(1000 + seed)
        r.shuffle(values)
    slots = [{**f, "value": values[i]} for i, f in enumerate(FACTS)]
    train, test = [], []
    for f in slots:
        fid, attr, val = f["id"], f["attr"], f["value"]
        if level == "L1":
            tp = [f"键：{fid}", f"[ID:{fid}]"]
            ep = [f"记录号：{fid}", f"请读取{fid}的值", f"{fid} 对应什么？"]
            t_names = ["t1", "t2", "t3"]
        elif level == "L2":
            tp = [f"字段：{attr}", f"属性：{attr}"]
            ep = [f"请读取“{attr}”", f"“{attr}”的值是什么？", f"查询{attr}"]
            t_names = ["t1", "t2", "t3"]
        elif level == "L3":
            tp = [f["train_q"], f"请问，{attr}是多少？"]
            ep = [f"资料卡：{attr}一栏写着____。请补全这个空。",
                  f"员工手册摘录：{attr} = ____。请填写等号后面的内容。",
                  f"便签上写着“{attr}：____”，请把空缺值写出来。"]
            t_names = ["cloze", "manual", "note"]
        else:
            raise ValueError(level)
        for i, p in enumerate(tp):
            train.append({"id": f"{level}_{fid}_tr{i}", "level": level, "fact_id": fid, "template": f"train{i}",
                          "prompt": p, "expected": val})
        for i, p in enumerate(ep):
            test.append({"id": f"{level}_{fid}_{t_names[i]}", "level": level,
                         "fact_id": fid, "template": t_names[i],
                         "prompt": p, "expected": val})
    return slots, train, test


def model_config(system: str, tok) -> TinyGPTConfig:
    if system == "byte_149k":
        return TinyGPTConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=128, dropout=0.0)
    if system == "byte_694k":
        return TinyGPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, ffn_dim=256, max_seq_len=128, dropout=0.0)
    if system in ("byte_small", "qwen_small"):
        return TinyGPTConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=4, ffn_dim=64, max_seq_len=64, dropout=0.0)
    raise ValueError(system)


def make_model_v7(system: str, seed: int, tok):
    cfg = model_config(system, tok)
    torch.manual_seed(seed)
    return TinyGPT(cfg)


def param_breakdown(model: TinyGPT):
    total = count_parameters(model)
    emb = model.tok_emb.weight.numel()
    return {"total_parameters": total, "embedding_parameters": emb,
            "embedding_share": round(emb / total, 4), "head_parameters": 0,
            "note": "head 与 tok_emb 权重绑定，不重复计参数"}


def eval_items_v7(model, tok, items, max_new=64):
    rows = []
    for it in items:
        raw = generate_text(model, tok, it["prompt"], max_new_tokens=max_new)
        ok = exact_match(raw, it["expected"])
        rows.append({"id": it["id"], "level": it["level"], "fact_id": it["fact_id"], "template": it["template"],
                     "prompt": it["prompt"], "expected": it["expected"], "raw_output": raw, "passed": ok,
                     "garble": "\ufffd" in raw})
    passed = sum(r["passed"] for r in rows)
    by_t = {}
    for r in rows:
        d = by_t.setdefault(r["template"], {"passed": 0, "total": 0})
        d["total"] += 1; d["passed"] += int(r["passed"])
    return {"passed": passed, "total": len(rows), "accuracy": round(passed / max(1, len(rows)), 4),
            "garble_rate": round(sum(r["garble"] for r in rows) / max(1, len(rows)), 4),
            "by_template": by_t, "rows": rows}


def run_layers_one(system: str, level: str, seed: int, steps: int = 400, batch: int = 4, lr: float = 3e-3,
                   permuted: bool = False, lr_tag: str = "base"):
    """训练单层单系统；返回 train/test 指标与 tokenizer/params 账本。"""
    tok = make_tokenizer("qwen" if system.startswith("qwen") else "byte")
    model = make_model_v7(system, seed, tok)
    slots, train_items, test_items = build_level_items(level, permuted=permuted, seed=seed)
    seq_len = 32 if system.startswith("qwen") else (64 if system == "byte_small" else 128)
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed + 100)
    rng = random.Random(seed + 100)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    cache = {}
    total_prompt_bytes = total_answer_bytes = 0
    for it in train_items:
        total_prompt_bytes += len((it["prompt"] + "\n答：").encode("utf-8"))
        total_answer_bytes += len(it["expected"].encode("utf-8"))
    sup_tokens = 0; proc_tokens = 0; losses = []; grad_norms = []; clip_hits = 0
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(batch):
            it = train_items[rng.randrange(len(train_items))]
            key = (it["prompt"], it["expected"])
            if key not in cache:
                cache[key] = encode_padded_generic(it["prompt"], it["expected"], tok, seq_len)
            x, y = cache[key]
            _, loss = model(x[:, :-1], y[:, 1:])
            (loss / batch).backward()
            step_loss += float(loss.detach()) / batch
            sup_tokens += int((y[0] != -100).sum().item())
            proc_tokens += seq_len
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if gn > 1.0:
            clip_hits += 1
        opt.step()
        losses.append(step_loss); grad_norms.append(gn)
    model.eval()
    train_eval = eval_items_v7(model, tok, train_items)
    test_eval = eval_items_v7(model, tok, test_items)
    elapsed = round(time.perf_counter() - t0, 2)
    # Qwen tokenizer 样本长度与中文词语切分记录（文本显示用 decode 单 id）
    train_len_info = None
    if system.startswith("qwen"):
        prompt_lens = [len(tok.encode(it["prompt"] + "\n答：")) for it in train_items]
        answer_lens = [len(tok.encode(it["expected"])) + 1 for it in train_items]
        examples = {}
        for text in ["退货申请期限", "退货申请期限是多少天？", "在期限内", "超过", "已失效", "当前", "旧值", "差值", "10天", "9点至18点"]:
            examples[text] = {"n_tokens": len(tok.encode(text)), "pieces": tok.pieces(text)}
        train_len_info = {"prompt_tokens_mean": round(sum(prompt_lens) / len(prompt_lens), 2),
                          "prompt_tokens_max": max(prompt_lens), "answer_tokens_mean": round(sum(answer_lens) / len(answer_lens), 2),
                          "answer_tokens_max": max(answer_lens), "examples": examples}
    return {
        "system": system, "level": level, "seed": seed, "permuted": permuted, "steps": steps, "batch": batch,
        "lr": lr, "lr_tag": lr_tag, "seq_len": seq_len,
        "tokenizer": tok.state_dict(), "params": param_breakdown(model),
        "budget": {"train_samples": len(train_items), "test_samples": len(test_items),
                   "processed_tokens": proc_tokens, "supervised_answer_tokens": sup_tokens,
                   "processed_bytes": total_prompt_bytes + total_answer_bytes,
                   "processed_bytes_note": "按训练样本原始 UTF-8 字节统计一次（非 steps×batch 累计）"},
        "train": {"loss_initial": round(losses[0], 4), "loss_final": round(losses[-1], 4),
                  "loss_last20_mean": round(sum(losses[-20:]) / 20, 4),
                  "grad_clip_ratio": round(clip_hits / steps, 4),
                  "grad_norm_max": round(max(grad_norms), 4),
                  "grad_norm_first": round(grad_norms[0], 4), "grad_norm_last": round(grad_norms[-1], 4)},
        "train_fit": train_eval, "heldout_test": test_eval, "elapsed_seconds": elapsed,
        "tokenizer_length_info": train_len_info,
    }
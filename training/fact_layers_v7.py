"""v0.7 诊断实验一/二：事实读取 L1/L2/L3 分层 + 字节/Qwen tokenizer 对照（CPU-only）。

- L1 键值读取：事实 ID -> 值
- L2 属性定位：属性名 -> 值
- L3 自然问句：自然问法 -> 值
- 各层独立训练 2 模板/事实，held-out 测试 3 模板/事实；不把不同层混在一起训练。
- 控制：byte_149k 上对 value 做 seed 相关随机置换，检查固定编号-数值/语义先验依赖。
- Tokenizer 对照：byte_149k / byte_694k 原基线；byte_small 与 qwen_small 同骨干维度(d32/1层)
  仅换 tokenizer；另记录总参数、embedding 占比、token 长度、processed bytes/tokens、耗时与峰值 RSS。
"""
from __future__ import annotations

import json, os, random, resource, time
from pathlib import Path
import torch

from training.diagnostics_v7_common import (
    V7_ROOT, FACTS, QWEN_TOK_DIR, build_level_items, make_tokenizer, run_layers_one,
)
from training.tokenizer import ByteTokenizer

SYSTEMS = ["byte_149k", "byte_694k", "byte_small", "qwen_small"]
LEVELS = ["L1", "L2", "L3"]
SEEDS = (7, 13, 29)
STEPS = 300
OUT = V7_ROOT / "fact-layers-report.json"


def rss_mb():
    # Linux ru_maxrss 为 KB；进程峰值 RSS
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def summarize(runs):
    out = {}
    for sysname in SYSTEMS:
        out[sysname] = {}
        for lv in LEVELS:
            rs = [r for r in runs if r["system"] == sysname and r["level"] == lv and not r["permuted"]]
            if not rs:
                continue
            by_t = {}
            for t in rs[0]["heldout_test"]["by_template"]:
                p = sum(r["heldout_test"]["by_template"].get(t, {}).get("passed", 0) for r in rs)
                n = sum(r["heldout_test"]["by_template"].get(t, {}).get("total", 0) for r in rs)
                by_t[t] = {"passed": p, "total": n, "accuracy": round(p / max(1, n), 4)}
            out[sysname][lv] = {
                "n_seeds": len(rs),
                "train_fit_mean": round(sum(r["train_fit"]["accuracy"] for r in rs) / len(rs), 4),
                "train_fit_passed": [r["train_fit"]["passed"] for r in rs],
                "heldout_test_mean": round(sum(r["heldout_test"]["accuracy"] for r in rs) / len(rs), 4),
                "heldout_test_passed": [r["heldout_test"]["passed"] for r in rs],
                "heldout_test_total": rs[0]["heldout_test"]["total"],
                "heldout_by_template": by_t,
                "garble_rate_mean": round(sum(r["heldout_test"]["garble_rate"] for r in rs) / len(rs), 4),
                "elapsed_seconds_mean": round(sum(r["elapsed_seconds"] for r in rs) / len(rs), 2),
                "params": rs[0]["params"],
                "tokenizer": rs[0]["tokenizer"],
                "process_peak_rss_mb": rss_mb(),
            }
    return out


def summarize_control(runs):
    rs = [r for r in runs if r["permuted"]]
    out = {}
    for lv in LEVELS:
        xs = [r for r in rs if r["level"] == lv]
        if not xs:
            continue
        out[lv] = {
            "n_seeds": len(xs),
            "train_fit_mean": round(sum(r["train_fit"]["accuracy"] for r in xs) / len(xs), 4),
            "heldout_test_mean": round(sum(r["heldout_test"]["accuracy"] for r in xs) / len(xs), 4),
            "heldout_test_passed": [r["heldout_test"]["passed"] for r in xs],
            "heldout_test_total": xs[0]["heldout_test"]["total"],
            "garble_rate_mean": round(sum(r["heldout_test"]["garble_rate"] for r in xs) / len(xs), 4),
        }
    return out


def tokenizer_audit():
    """记录冻结 Qwen tokenizer 的中文切分样例与训练样本 token 长度（不加载 Qwen 权重）。"""
    qt = make_tokenizer("qwen")
    bt = ByteTokenizer()
    texts = ["退货申请期限", "退货申请期限是多少天？", "在期限内", "超过", "不在服务时间内",
             "已失效", "当前", "旧值", "差值", "10天", "9点至18点"]
    examples = {}
    for t in texts:
        examples[t] = {"qwen_n_tokens": len(qt.encode(t)), "qwen_pieces": qt.pieces(t),
                       "byte_n_tokens": len(bt.encode(t)), "byte_n_bytes": len(t.encode("utf-8"))}
    per_level = {}
    for lv in LEVELS:
        _, tr, te = build_level_items(lv)
        q_lens = [len(qt.encode(i["prompt"] + "\n答：")) + len(qt.encode(i["expected"])) + 1 for i in tr]
        q_test = [len(qt.encode(i["prompt"] + "\n答：")) + len(qt.encode(i["expected"])) + 1 for i in te]
        b_lens = [len(bt.encode(i["prompt"] + "\n答：")) + len(bt.encode(i["expected"])) + 1 for i in tr]
        b_test = [len(bt.encode(i["prompt"] + "\n答：")) + len(bt.encode(i["expected"])) + 1 for i in te]
        per_level[lv] = {"qwen_train_tokens_mean": round(sum(q_lens) / len(q_lens), 2),
                         "qwen_train_tokens_max": max(q_lens), "qwen_test_tokens_max": max(q_test),
                         "byte_train_tokens_mean": round(sum(b_lens) / len(b_lens), 2),
                         "byte_train_tokens_max": max(b_lens), "byte_test_tokens_max": max(b_test)}
    return {"qwen_tokenizer_path": str(QWEN_TOK_DIR.relative_to(V7_ROOT.parent.parent)),
            "qwen_vocab_size": qt.vocab_size, "qwen_eos_id": qt.eos_id, "qwen_pad_id": qt.pad_id,
            "note": "Qwen tokenizer 只读本地 tokenizer.json；未加载任何 Qwen 权重。",
            "term_tokenization": examples, "per_level_lengths": per_level}


def main():
    torch.set_num_threads(1)
    runs = []
    t0 = time.time()
    # 主实验：4 系统 × 3 层 × 3 seeds
    for sysname in SYSTEMS:
        for lv in LEVELS:
            for seed in SEEDS:
                r = run_layers_one(sysname, lv, seed, steps=STEPS)
                runs.append(r)
                print(f"layer done {sysname} {lv} seed{seed}: fit={r['train_fit']['passed']}/16 "
                      f"test={r['heldout_test']['passed']}/24 loss={r['train']['loss_final']} "
                      f"{r['elapsed_seconds']}s", flush=True)
    # 控制：byte_149k × 3 层 × 3 seeds，value 随机置换
    for lv in LEVELS:
        for seed in SEEDS:
            r = run_layers_one("byte_149k", lv, seed, steps=STEPS, permuted=True)
            r["system"] = "byte_149k_permuted"
            runs.append(r)
            print(f"control done {lv} seed{seed}: fit={r['train_fit']['passed']}/16 "
                  f"test={r['heldout_test']['passed']}/24 {r['elapsed_seconds']}s", flush=True)
    report = {
        "version": "v0.7_diag_layers_tokenizer",
        "status": "DIAGNOSTIC_EXPLORATORY",
        "scope": "只诊断不提升能力：L1/L2/L3 分层 + 随机置换控制 + 字节/Qwen tokenizer 编码对照；CPU-only，无 Qwen 权重/GPU",
        "design": {
            "steps": STEPS, "batch": 4, "lr": 3e-3, "seeds": list(SEEDS),
            "levels": {"L1": "事实 ID -> 值", "L2": "属性名 -> 值", "L3": "自然问句 -> 值"},
            "train_templates_per_fact": 2, "test_templates_per_fact": 3,
            "systems": {
                "byte_149k": "v0.5 149k 配置，ByteTokenizer",
                "byte_694k": "v0.5 694k 配置，ByteTokenizer",
                "byte_small": "d32/1层/ffn64 小骨干，ByteTokenizer（与 qwen_small 同骨干维度）",
                "qwen_small": "d32/1层/ffn64 小骨干，Qwen3-0.6B 冻结 tokenizer（vocab 151,669，仅编码层对照）",
                "byte_149k_permuted": "byte_149k + value 按 seed 随机置换控制",
            },
            "note": "不同 tokenizer/词表会改变 embedding 参数量、总参数与 token 长度；原始 processed bytes/tokens/supervised tokens/params 全部单列，不宣称等参数或等 token。",
        },
        "tokenizer_audit": tokenizer_audit(),
        "summary": summarize(runs),
        "control_permuted": summarize_control(runs),
        "runs": runs,
        "total_elapsed_seconds": round(time.time() - t0, 2),
        "process_peak_rss_mb": rss_mb(),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", OUT, "elapsed", report["total_elapsed_seconds"], flush=True)
    return report


if __name__ == "__main__":
    main()
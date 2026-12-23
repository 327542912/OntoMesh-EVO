"""M5-B/M5-C 中文探针评估执行器（机械指标与原始输出留档；不做自由文本质量自动打分）。

边界：
- 固定 36 题冻结探针，逐题按冻结解码协议调用传入的 adapter（greedy / enable_thinking=False / max_new_tokens=256）；
- 仅计算机械统计：非空率、字符长度、参考文本规范化精确匹配（描述性）、output_stability 重复组一致性；
- 不计算总分、不评级自由文本 rubric（需另行盲评）；不写真实研究库、不把 stub 输出当作模型基线。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Protocol

PROBE_PATH = Path("data/m5_plan/chinese-probe-v0.1.json")
EVAL_FORMAT = "ontomesh-probe-eval/1"
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


class ProbeEvalError(ValueError):
    pass


class ProbeModelAdapter(Protocol):
    """真实模型适配器协议：仅返回文本并声明身份；不在此层落盘或改库。"""
    adapter_id: str
    is_real_model: bool

    def generate(self, prompt: str, *, enable_thinking: bool, do_sample: bool,
                 max_new_tokens: int) -> str: ...


class DeterministicStubAdapter:
    """仅用于验证评估执行器协议的确定性桩，不是模型，输出不能用于任何基线/质量结论。"""
    adapter_id = "stub-deterministic-v1"
    is_real_model = False

    def generate(self, prompt: str, *, enable_thinking: bool, do_sample: bool,
                 max_new_tokens: int) -> str:
        # 仅机械回显可区分题目的固定前缀，非模型生成
        text = "STUB:" + prompt[:24]
        return text[:max_new_tokens]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize(text: str) -> str:
    return " ".join((text or "").strip().casefold().split())


def _repetition_rate(text: str, n: int = 4) -> float:
    """机械重复率：规范化字符 4-gram 中重复 gram 的占比；短文本记 0。"""
    norm = _normalize(text).replace(" ", "")
    if len(norm) < 2 * n:
        return 0.0
    grams = [norm[i:i + n] for i in range(len(norm) - n + 1)]
    return round(1.0 - len(set(grams)) / len(grams), 4) if grams else 0.0


def _metric_summary(rs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rs)
    tokens = [r["output_tokens"] for r in rs if r.get("output_tokens") is not None]
    truncs = [r["truncated"] for r in rs if r.get("truncated") is not None]
    return {
        "avg_output_tokens": round(sum(tokens) / len(tokens), 2) if tokens else None,
        "truncated_rate": round(sum(bool(x) for x in truncs) / len(truncs), 4) if truncs else None,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rs) / n, 4) if n else 0.0,
        "repetition_rate": round(sum(r["repetition_rate"] for r in rs) / n, 4) if n else 0.0,
        "mixed_language_rate": round(sum(bool(r["mixed_language"]) for r in rs) / n, 4) if n else 0.0,
    }


def _load_probe(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProbeEvalError(f"探针文件非法: {exc}") from exc
    if data.get("status") != "FROZEN_FOR_M5_PREP" or len(data.get("probes", [])) != 36:
        raise ProbeEvalError("探针必须是冻结的 36 题 FROZEN_FOR_M5_PREP 文件")
    ids = [p.get("id") for p in data["probes"]]
    if len(set(ids)) != 36:
        raise ProbeEvalError("探针 id 重复或缺失")
    return data


def run_probe_eval(*, probe_path: Path | str = PROBE_PATH, adapter: ProbeModelAdapter,
                   out_dir: Path | str, run_name: str, model_id: str,
                   extra_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    pp = Path(probe_path)
    probe = _load_probe(pp)
    out = Path(out_dir) / run_name
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"评估输出目录非空，拒绝覆盖: {out}")
    if not isinstance(adapter.adapter_id, str) or not adapter.adapter_id.strip():
        raise ProbeEvalError("adapter_id 必须非空")
    proto = probe["decoding_protocol"]
    if proto.get("enable_thinking") is not False or proto.get("do_sample") is not False:
        raise ProbeEvalError("冻结解码协议必须是 greedy 且 enable_thinking=False")
    max_new = int(proto["max_new_tokens"])
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for pr in probe["probes"]:
        t_item = time.perf_counter()
        gen = adapter.generate(pr["prompt"], enable_thinking=False, do_sample=False, max_new_tokens=max_new)
        if not isinstance(gen, str):
            raise ProbeEvalError(f"adapter 输出非字符串: {pr['id']}")
        latency_ms = round((time.perf_counter() - t_item) * 1000.0, 4)
        info = getattr(adapter, "last_generation_info", None) or {}
        norm = _normalize(gen)
        row = {
            "probe_id": pr["id"], "dimension": pr["dimension"], "prompt": pr["prompt"],
            "repeat_group": pr.get("repeat_group"), "repeat_index": pr.get("repeat_index"),
            "output": gen, "normalized_output": norm, "char_len": len(gen),
            "non_empty": bool(gen.strip()),
            "normalized_exact_match_reference": norm == _normalize(pr["reference_answer"]) if norm else False,
            "human_rubric_rating": None,
            "output_tokens": info.get("generated_token_count"),
            "truncated": info.get("truncated"),
            "latency_ms": latency_ms,
            "repetition_rate": _repetition_rate(gen),
            "mixed_language": bool(_CJK_RE.search(gen) and _LATIN_RE.search(gen)),
        }
        rows.append(row)
    elapsed = round(time.perf_counter() - t0, 3)
    raw_path = out / "raw_outputs.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    dims = probe["dimensions"]
    by_dim = {}
    for d in dims:
        rs = [r for r in rows if r["dimension"] == d]
        n = len(rs)
        by_dim[d] = {
            "n": n,
            "non_empty_rate": round(sum(r["non_empty"] for r in rs) / n, 4),
            "avg_chars": round(sum(r["char_len"] for r in rs) / n, 2),
            "normalized_exact_match_reference_rate": round(
                sum(r["normalized_exact_match_reference"] for r in rs) / n, 4),
            "human_rubric_scoring": "PENDING_BLIND_RATING",
            **_metric_summary(rs),
        }
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r["dimension"] == "output_stability" and r.get("repeat_group"):
            groups.setdefault(r["repeat_group"], []).append(r)
    stability = []
    for g, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda x: x.get("repeat_index") or 0)
        if len(rs) != 2:
            raise ProbeEvalError(f"重复组 {g} 不是恰好 2 条: {len(rs)}")
        same = rs[0]["normalized_output"] == rs[1]["normalized_output"]
        stability.append({"repeat_group": g, "probe_ids": [x["probe_id"] for x in rs],
                          "normalized_agree": same,
                          "normalized_outputs": [x["normalized_output"] for x in rs]})
    stable_count = sum(1 for x in stability if x["normalized_agree"])
    report = {
        "format": EVAL_FORMAT, "status": "COMPLETED_MECHANICAL_ONLY", "run_name": run_name,
        "probe_manifest": {"path": str(pp), "sha256": _sha256_file(pp), "name": probe["name"],
                           "version": probe["version"], "n": 36},
        "model_id": model_id, "adapter_id": adapter.adapter_id,
        "adapter_is_real_model": bool(getattr(adapter, "is_real_model", True)),
        "baseline_valid": bool(getattr(adapter, "is_real_model", True)),
        "extra_metadata": extra_metadata or {},
        "decoding_protocol": dict(proto), "elapsed_s": elapsed,
        "no_single_total_score": True,
        "protocol_metrics": _metric_summary(rows),
        "per_dimension": by_dim,
        "stability": {"pairs": len(stability), "normalized_agree_count": stable_count,
                      "normalized_agree_rate": round(stable_count / len(stability), 4) if stability else None,
                      "groups": stability},
        "human_rubric_pending": True,
        "raw_outputs_file": raw_path.name, "raw_outputs_sha256": _sha256_file(raw_path),
        "note": "仅机械指标与原始输出留档；自由文本质量需独立盲评；stub 输出不是模型基线。",
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def verify_probe_eval(out_dir: Path | str) -> dict[str, Any]:
    d = Path(out_dir)
    reasons: list[str] = []
    rp = d / "report.json"
    if not rp.is_file():
        return {"ok": False, "reasons": ["report.json 缺失"]}
    try:
        rep = json.loads(rp.read_text(encoding="utf-8"))
    except ValueError as exc:
        return {"ok": False, "reasons": [f"report.json 非法: {exc}"]}
    if rep.get("format") != EVAL_FORMAT:
        reasons.append("format 不匹配")
    raw = d / str(rep.get("raw_outputs_file", ""))
    if not raw.is_file():
        reasons.append("raw_outputs.jsonl 缺失")
    elif _sha256_file(raw) != rep.get("raw_outputs_sha256"):
        reasons.append("raw_outputs.jsonl SHA256 与报告不一致")
    if not reasons:
        rows = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(rows) != 36:
            reasons.append(f"输出行数 {len(rows)} != 36")
        if len({r.get("probe_id") for r in rows}) != len(rows):
            reasons.append("probe_id 重复")
    return {"ok": not reasons, "reasons": reasons, "path": str(d),
            "run_name": rep.get("run_name"), "adapter_id": rep.get("adapter_id"),
            "adapter_is_real_model": rep.get("adapter_is_real_model"),
            "raw_outputs_sha256": rep.get("raw_outputs_sha256")}
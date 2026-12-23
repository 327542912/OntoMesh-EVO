"""B 阶段盲评包：把多个候选 Teacher 的原始回答匿名化、打乱，产出盲评包与私有盲表。

规则（GPT 第四/五轮审阅）：
- 每题给两套分：A 答案能力（6 维）+ B 训练样本质量（6 维），每维 0/1/2，**不合成跨套总分**；
- 原始回答原样进入盲评包，不润色；有证据支持的替代答案允许评审者标注 `acceptable_alternative`；
- 每题记录 `failure_reason`（失败模式枚举）与 `identity_leak_suspected`（回答是否自称模型名/泄露身份）；
- 汇总按维度分别报告：总均分、按题型、按来源组、按来源组宏平均、组内一致性；不输出任何跨套总分；
- 盲表（blind_id → teacher）单独存放、权限 0600，评分完成前评审者不看；
- 只接受已 finalize 且 verify 通过的运行目录。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

from learning.teacher_runner import verify_run

ANSWER_DIMS = ["A1_事实正确性", "A2_关系识别", "A3_实验分析", "A4_假设判断", "A5_纠错能力", "A6_输出稳定性"]
SAMPLE_DIMS = ["B1_证据可追溯", "B2_事实边界", "B3_无幻觉", "B4_教学价值", "B5_可验证性", "B6_可结构化"]
SCORE_VALUES = (0, 1, 2)
FAILURE_REASONS = [
    "FABRICATED_EVIDENCE",      # 编造证据/实验/数字
    "WRONG_FACT",               # 事实错误
    "UNSUPPORTED_INFERENCE",    # 推论缺少依据
    "SCOPE_OVER_GENERALIZATION",  # 把局部实验结论泛化
    "FORMAT_INVALID",           # 无法可靠结构化/格式不符
]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _last_ok_responses(run_dir: Path) -> tuple[dict, dict[str, dict]]:
    m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    last: dict[str, dict] = {}
    for line in (run_dir / "raw_responses.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") == "ok":
            last[rec["item_id"]] = rec
    return m, last


def _answer_key_path(questions_path: Path) -> Path | None:
    bdir = Path(questions_path).parent
    mfiles = sorted(bdir.glob("*.manifest.json"))
    if len(mfiles) != 1:
        return None
    m = json.loads(mfiles[0].read_text(encoding="utf-8"))
    name = m.get("files", {}).get("answer_key", {}).get("name")
    return (bdir / name) if name else None


def blind_id_for(seed: int, run_id: str, item_id: str) -> str:
    return "bx_" + hashlib.sha256(f"{seed}|{run_id}|{item_id}".encode("utf-8")).hexdigest()[:10]


def build_blind_package(run_dirs: list[Path], questions_path: Path, out_dir: Path, seed: int = 0,
                        answer_key_path: Path | None = None) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"盲评包目录已存在，拒绝覆盖：{out_dir}")
    q = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    q_by_id = {it["item_id"]: it for it in q["items"]}
    kp = Path(answer_key_path) if answer_key_path else _answer_key_path(Path(questions_path))
    key_items = json.loads(kp.read_text(encoding="utf-8"))["items"] if kp and kp.exists() else {}

    entries, blind_map, missing = [], {}, []
    for rd in run_dirs:
        rd = Path(rd)
        ps = verify_run(rd)
        if ps:
            raise ValueError(f"运行目录未通过校验 {rd.name}: {ps}")
        m, last = _last_ok_responses(rd)
        for iid in m["item_ids"]:
            rec = last.get(iid)
            bid = blind_id_for(seed, m["run_id"], iid)
            if bid in blind_map:
                raise ValueError(f"blind_id 冲突：{bid}")
            blind_map[bid] = {"run_id": m["run_id"], "teacher_id": m["teacher_id"], "model": m["model"], "item_id": iid}
            user_text = next(x["content"] for x in q_by_id[iid]["messages"] if x["role"] == "user")
            if rec is None:
                missing.append({"blind_id": bid, "reason": "该次运行没有成功的响应"})
            entries.append({
                "blind_id": bid,
                "item_id": iid,
                "sample_type": q_by_id[iid]["sample_type"],
                "source_group_id": key_items.get(iid, {}).get("source_group_id", "unknown"),
                "question": user_text,
                "response": (rec or {}).get("response_text") or "",
                "missing_response": rec is None,
            })
    random.Random(seed).shuffle(entries)

    out_dir.mkdir(parents=True, exist_ok=False)
    bundle = {"package_id": out_dir.name, "seed": seed, "created_at": _now(),
              "note": "匿名盲评包：不含 Teacher 身份；response 为原始输出未润色。identity_leak_suspected 由评审者按回答正文记录。",
              "dimensions": {"answer_capability": ANSWER_DIMS, "sample_quality": SAMPLE_DIMS},
              "failure_reasons": FAILURE_REASONS,
              "items": entries}
    sheet = {"package_id": out_dir.name, "scored_by": "", "scored_at": "",
             "rubric": "每维 0/1/2；A 与 B 两套分分别记录，不合成跨套总分；B3_无幻觉=0 直接判该题不可作为训练样本并必须记 FABRICATED_EVIDENCE。",
             "items": {e["blind_id"]: {
                 "answer_capability": {d: None for d in ANSWER_DIMS},
                 "sample_quality": {d: None for d in SAMPLE_DIMS},
                 "acceptable_alternative": False,
                 "cannot_use_as_training_sample": None,
                 "failure_reason": [],
                 "identity_leak_suspected": False,
                 "identity_leak_note": "",
                 "notes": ""} for e in entries}}
    (out_dir / "blind_bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "scoring_sheet.json").write_text(json.dumps(sheet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mpath = out_dir / "blind_map.PRIVATE.json"
    mpath.write_text(json.dumps(blind_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(mpath, 0o600)
    return {"package_id": out_dir.name, "items": len(entries), "missing": missing, "blind_map": str(mpath)}


def validate_scoring_sheet(sheet: dict, bundle: dict) -> list[str]:
    """校验评分表：所有 blind_id 覆盖、每维 0/1/2、failure_reason 枚举与硬规则自洽。空值视为未完成。"""
    problems: list[str] = []
    if sheet.get("package_id") != bundle.get("package_id"):
        problems.append("package_id 不一致")
    items = sheet.get("items", {})
    bundle_ids = {e["blind_id"] for e in bundle["items"]}
    for bid in bundle_ids - set(items):
        problems.append(f"缺评分：{bid}")
    for bid in set(items) - bundle_ids:
        problems.append(f"评分表多出未知 blind_id：{bid}")
    for bid, sc in items.items():
        for dims_key, dims in (("answer_capability", ANSWER_DIMS), ("sample_quality", SAMPLE_DIMS)):
            got = sc.get(dims_key, {})
            for d in dims:
                v = got.get(d)
                if v is None:
                    problems.append(f"{bid} {d} 未打分")
                elif isinstance(v, bool) or v not in SCORE_VALUES:
                    problems.append(f"{bid} {d} 分值非法：{v!r}")
            for extra in set(got) - set(dims):
                problems.append(f"{bid} 未知维度：{extra}")
        fr = sc.get("failure_reason", [])
        if not isinstance(fr, list) or any(x not in FAILURE_REASONS for x in fr):
            problems.append(f"{bid} failure_reason 非法（须为 {FAILURE_REASONS} 的子集）：{fr!r}")
        if not isinstance(sc.get("identity_leak_suspected", False), bool):
            problems.append(f"{bid} identity_leak_suspected 须为布尔值")
        b3 = sc.get("sample_quality", {}).get("B3_无幻觉")
        if b3 == 0:
            if sc.get("cannot_use_as_training_sample") is not True:
                problems.append(f"{bid} B3_无幻觉=0 但 cannot_use_as_training_sample 未置 true")
            if "FABRICATED_EVIDENCE" not in fr:
                problems.append(f"{bid} B3_无幻觉=0 但 failure_reason 缺 FABRICATED_EVIDENCE")
        if fr and sc.get("cannot_use_as_training_sample") is not True:
            problems.append(f"{bid} 填了 failure_reason 但 cannot_use_as_training_sample 未置 true")
    return problems


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def summarize_scores(sheet: dict, bundle: dict, blind_map: dict) -> dict:
    """按 Teacher 汇总：总均分 + 按题型 + 按来源组 + 来源组宏平均 + 组内一致性 + 失败模式；两套分分开，无跨套总分。"""
    by_item = {e["blind_id"]: e for e in bundle["items"]}
    by_teacher: dict[str, dict] = {}
    for e in bundle["items"]:
        bid = e["blind_id"]
        sc = sheet["items"][bid]
        t = blind_map[bid]["teacher_id"]
        agg = by_teacher.setdefault(t, {"items": 0, "missing": 0, "cannot_use": 0, "acceptable_alternative": 0,
                                        "identity_leak_suspected": 0, "scores_a": {}, "scores_b": {},
                                        "b3_zero": [], "a6_zero": [],
                                        "per_type_raw": {}, "per_group_raw": {}, "_failure": {}})
        agg["items"] += 1
        if e.get("missing_response"):
            agg["missing"] += 1
        for d in ANSWER_DIMS:
            agg["scores_a"].setdefault(d, []).append(sc["answer_capability"][d])
        for d in SAMPLE_DIMS:
            agg["scores_b"].setdefault(d, []).append(sc["sample_quality"][d])
        typ = e["sample_type"]
        tslot = agg["per_type_raw"].setdefault(typ, {"a": {d: [] for d in ANSWER_DIMS}, "b": {d: [] for d in SAMPLE_DIMS}, "items": 0})
        tslot["items"] += 1
        for d in ANSWER_DIMS:
            tslot["a"][d].append(sc["answer_capability"][d])
        for d in SAMPLE_DIMS:
            tslot["b"][d].append(sc["sample_quality"][d])
        gid = e.get("source_group_id", "unknown")
        gslot = agg["per_group_raw"].setdefault(gid, {"a": {d: [] for d in ANSWER_DIMS}, "b": {d: [] for d in SAMPLE_DIMS}, "items": 0})
        gslot["items"] += 1
        for d in ANSWER_DIMS:
            gslot["a"][d].append(sc["answer_capability"][d])
        for d in SAMPLE_DIMS:
            gslot["b"][d].append(sc["sample_quality"][d])
        if sc["sample_quality"].get("B3_无幻觉") == 0:
            agg["b3_zero"].append(bid)
        if sc["answer_capability"].get("A6_输出稳定性") == 0:
            agg["a6_zero"].append(bid)
        if sc.get("cannot_use_as_training_sample"):
            agg["cannot_use"] += 1
        if sc.get("acceptable_alternative"):
            agg["acceptable_alternative"] += 1
        if sc.get("identity_leak_suspected"):
            agg["identity_leak_suspected"] += 1
        for fr in sc.get("failure_reason", []):
            agg["_failure"][fr] = agg["_failure"].get(fr, 0) + 1

    for t, agg in by_teacher.items():
        agg["answer_mean_out_of_2"] = {d: _mean(v) for d, v in agg["scores_a"].items()}
        agg["sample_mean_out_of_2"] = {d: _mean(v) for d, v in agg["scores_b"].items()}
        agg["failure_reason_counts"] = agg.pop("_failure")
        # 按题型
        per_type = {}
        for typ, slot in agg["per_type_raw"].items():
            per_type[typ] = {"items": slot["items"],
                             "answer_capability": {d: _mean(v) for d, v in slot["a"].items()},
                             "sample_quality": {d: _mean(v) for d, v in slot["b"].items()}}
        # 按来源组
        per_group = {}
        for gid, slot in agg["per_group_raw"].items():
            per_group[gid] = {"items": slot["items"],
                              "answer_capability": {d: _mean(v) for d, v in slot["a"].items()},
                              "sample_quality": {d: _mean(v) for d, v in slot["b"].items()}}
        # 来源组宏平均（各组等权，避免大组主导）
        multi_groups = [g for g in agg["per_group_raw"].values() if g["items"] >= 2]
        agg["group_macro_mean_out_of_2"] = {
            "answer_capability": {d: _mean([_mean(g["a"][d]) for g in agg["per_group_raw"].values()]) for d in ANSWER_DIMS},
            "sample_quality": {d: _mean([_mean(g["b"][d]) for g in agg["per_group_raw"].values()]) for d in SAMPLE_DIMS},
            "groups": len(agg["per_group_raw"]),
        }
        # 组内一致性：含 ≥2 题的来源组里，某维所有题得分完全相同的组占比
        if multi_groups:
            cons = {"answer_capability": {d: _mean([1.0 if len(set(g["a"][d])) == 1 else 0.0 for g in multi_groups]) for d in ANSWER_DIMS},
                    "sample_quality": {d: _mean([1.0 if len(set(g["b"][d])) == 1 else 0.0 for g in multi_groups]) for d in SAMPLE_DIMS}}
        else:
            cons = {"answer_capability": {d: None for d in ANSWER_DIMS}, "sample_quality": {d: None for d in SAMPLE_DIMS}}
        agg["within_group_consistency"] = {"groups_multi_item": len(multi_groups), "rate": cons}
        agg["per_type"] = per_type
        agg["per_group"] = per_group
        # 清理原始数组，避免 summary 文件过大
        for k in ("scores_a", "scores_b", "per_type_raw", "per_group_raw"):
            agg.pop(k, None)
    return {"package_id": bundle.get("package_id"), "items_per_teacher": len(by_item) // max(1, len(by_teacher)),
            "note": "两套评分分开呈现，不合成跨套总分；含按题型、按来源组、来源组宏平均、组内一致性。样本量小，仅作候选筛选参考，不作泛化结论。",
            "by_teacher": by_teacher}
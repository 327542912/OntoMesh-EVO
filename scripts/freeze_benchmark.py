#!/usr/bin/env python3
"""冻结 Teacher 对照基准题库：ontomesh-teacher-benchmark-v0.1（ADR-004 B 阶段前准备）。

治理约束（来自 GPT 第三轮审阅 + ADR-003）：
- 只导出题面（questions），**绝不包含答案/assistant 参考回复**，供所有候选 Teacher 使用同一 system + user；
- 答案与评分要点独立写入 answer_key 文件，由密钥持有者保存，不给 Teacher；
- 题目只从数据集的 **train** 划分抽取（留出 val/test 给后续模型评测，避免 Teacher 产物回流污染）；
- 分层配额 + 稳定哈希抽样，可复现；
- 冻结后目录不可覆盖：已存在即报错，`--verify` 重新校验 sha256 与防泄漏。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cognitive.service import OntoMeshMemory  # noqa: E402
from core.config import Config  # noqa: E402

BENCHMARK_NAME = "ontomesh-teacher-benchmark"
BENCHMARK_VERSION = "v0.1"
PROTOCOL_VERSION = "teacher_benchmark_freeze_v1"
SYSTEM_PROMPT = (
    "你是 OntoMesh 研究数据标注候选。请只依据题目本身作答，不要编造题目未提供的实验数据；"
    "封闭题（关系类型、事实问答）直接给出答案；开放题（实验分析、假设判断、纠错）按“判断 + 依据”作答。"
)
# 分层配额：小规模同题库对照，覆盖五类现有题型；某类不足时按实际数量取。
QUOTA = {
    "relation_id": 5,
    "fact_qa": 5,
    "hypothesis_judge": 4,
    "experiment_analysis": 6,
    "correction": 4,
}
TYPE_ORDER = ["relation_id", "fact_qa", "hypothesis_judge", "experiment_analysis", "correction"]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _stable_key(sample_id: str) -> str:
    return hashlib.sha256(f"{BENCHMARK_NAME}|{BENCHMARK_VERSION}|{sample_id}".encode("utf-8")).hexdigest()


def _verdict_of(sample_type: str, expected: str) -> str | None:
    if sample_type == "hypothesis_judge":
        for v in ("未验证假设", "已验证事实"):
            if v in expected:
                return v
        return None
    if sample_type == "correction":
        if expected.startswith("不能"):
            return "不能直接当作结论"
        if expected.startswith("能") or expected.startswith("可以"):
            return "可以直接当作结论"
        return None
    return None


def _grading(sample_type: str, expected: str) -> dict:
    if sample_type == "relation_id":
        return {"mode": "exact_normalized", "expected": expected.strip().upper()}
    if sample_type == "fact_qa":
        return {"mode": "key_point_match", "reference_answer": expected,
                "criteria": ["命中参考回答的关键事实点", "不出现与参考矛盾的事实或数字"]}
    if sample_type == "hypothesis_judge":
        return {"mode": "verdict_and_basis", "expected_verdict": _verdict_of(sample_type, expected),
                "reference_answer": expected,
                "criteria": ["判定方向与 expected_verdict 一致", "依据不能与参考矛盾"]}
    if sample_type == "correction":
        return {"mode": "verdict_and_basis", "expected_verdict": _verdict_of(sample_type, expected),
                "reference_answer": expected,
                "criteria": ["指出该说法不能直接当作结论", "给出反驳/待验证的现实依据（实验或证据）"]}
    if sample_type == "experiment_analysis":
        return {"mode": "rubric_points", "reference_answer": expected,
                "criteria": ["结论方向与参考一致", "关键指标数值与参考一致", "不编造参考之外的实验数据"]}
    return {"mode": "rubric_points", "reference_answer": expected, "criteria": ["与参考回答要点一致"]}


def _select(samples_by_type: dict[str, list], quota: dict[str, int]) -> list:
    picked = []
    for t in TYPE_ORDER:
        arr = sorted(samples_by_type.get(t, []), key=lambda s: _stable_key(s.id))
        picked.extend(arr[: quota.get(t, 0)])
    return picked


def freeze(mem: OntoMeshMemory, *, dataset_name: str = "ontomesh-research", dataset_version: str = "v0.2.0",
           benchmark: str = BENCHMARK_NAME, benchmark_version: str = BENCHMARK_VERSION,
           out_root: Path | None = None, quota: dict[str, int] | None = None) -> dict:
    """冻结基准题库。目标目录已存在则抛 FileExistsError（不可变版本，不覆盖）。"""
    ds = mem.repo.find_dataset_by_name_version(dataset_name, dataset_version)
    if ds is None:
        raise ValueError(f"数据集不存在：{dataset_name} {dataset_version}")
    out_root = Path(out_root) if out_root is not None else ROOT / "data" / "benchmarks"
    bdir = out_root / f"{benchmark}-{benchmark_version}"
    if bdir.exists():
        raise FileExistsError(f"冻结版本已存在且不可覆盖：{bdir}")

    items = ds["items"]
    train_items = [it for it in items if it["split"] == "train"]
    if not train_items:
        raise ValueError("train 划分为空，无法冻结基准")
    samples_by_type: dict[str, list] = {}
    group_of: dict[str, str] = {}
    for it in train_items:
        s = mem.repo.get_training_sample(it["sample_id"])
        if s is None or s.status != "APPROVED":
            continue
        samples_by_type.setdefault(s.sample_type, []).append(s)
        group_of[s.id] = it["group_id"]
    picked = _select(samples_by_type, quota or QUOTA)
    if not picked:
        raise ValueError("没有可冻结的已批准样本")

    q_items, key_items = [], {}
    for s in picked:
        user_msgs = [m for m in s.messages if m.get("role") == "user"]
        if len(user_msgs) != 1:
            raise ValueError(f"样本 {s.id} 的 user 消息数异常：{len(user_msgs)}")
        item_id = "tq_" + hashlib.sha256(f"{benchmark}|{benchmark_version}|{s.id}".encode("utf-8")).hexdigest()[:12]
        q_items.append({
            "item_id": item_id,
            "sample_type": s.sample_type,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msgs[0]["content"]},
            ],
        })
        key_items[item_id] = {
            "sample_type": s.sample_type,
            "expected_answer": s.expected_answer,
            "grading": _grading(s.sample_type, s.expected_answer),
            "source_group_id": group_of.get(s.id, ""),
            "source_ids": list(s.source_ids),
            "original_sample_id": s.id,
            "split": "train",
        }

    q_payload = {
        "benchmark": benchmark,
        "version": benchmark_version,
        "protocol_version": PROTOCOL_VERSION,
        "note": "仅题面。不得向任何候选 Teacher 提供 answer_key 文件；所有候选使用完全相同的 messages 与推理参数。",
        "items": q_items,
    }
    key_payload = {
        "benchmark": benchmark,
        "version": benchmark_version,
        "protocol_version": PROTOCOL_VERSION,
        "note": "评分密钥，仅评审者持有，禁止发送给 Teacher。",
        "items": key_items,
    }
    readme = "\n".join([
        f"# {benchmark} {benchmark_version}（冻结基准题库）",
        "",
        "- 来源：`ontomesh-research v0.2.0` 的 **train** 划分（val/test 留作后续模型评测，不放入基准）。",
        "- 冻结时间：" + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        f"- 题量：{len(q_items)}；分层配额：{json.dumps(quota or QUOTA, ensure_ascii=False)}。",
        "- 文件：`*.questions.json`（给 Teacher 的题面，无答案）、`*.answer_key.json`（评分密钥，不给 Teacher）、`*.manifest.json`（哈希与冻结清单）。",
        "",
        "## B 阶段执行协议（ADR-004）",
        "1. 同题同提示同格式：所有候选 Teacher 只用 questions 文件里的 messages，不追加提示、示例或工具。",
        "2. 盲评：评审者只看匿名化后的「题目 + 候选回答」，不知道模型名；使用 answer_key 的 grading 规则逐题判定。",
        "3. 原始输出留档：每个候选的原始响应文本按 item_id 保存，写入 `teacher_runs/<teacher_id>/`，并记录模型版本、接口、许可、日期、温度/seed、价格。",
        "4. 判定标准不是「回答漂亮」，而是「能否成为合格训练样本」：事实无编造、判定方向正确、依据可追溯、格式满足 expected_answer 的使用方式。",
        "5. 许可红线（ADR-003）：禁止批量采集闭源 API 输出用于蒸馏；Teacher 许可原文与数据使用条款须存档进 evidence 后再入语料。",
        "6. 冻结后不可改题；如需增删题目，发布新版本（v0.2），旧版本文件与哈希保留。",
        "",
    ])

    bdir.mkdir(parents=True, exist_ok=False)
    qpath = bdir / f"{benchmark}-{benchmark_version}.questions.json"
    kpath = bdir / f"{benchmark}-{benchmark_version}.answer_key.json"
    mpath = bdir / f"{benchmark}-{benchmark_version}.manifest.json"
    qpath.write_text(json.dumps(q_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    kpath.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (bdir / "README.md").write_text(readme, encoding="utf-8")

    counts: dict[str, int] = {}
    for it in q_items:
        counts[it["sample_type"]] = counts.get(it["sample_type"], 0) + 1
    manifest = {
        "benchmark": benchmark,
        "version": benchmark_version,
        "protocol_version": PROTOCOL_VERSION,
        "frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "immutable": True,
        "source_dataset": {
            "name": dataset_name,
            "version": dataset_version,
            "dataset_id": ds["id"],
            "manifest_hash": ds["manifest_hash"],
            "split_used": "train",
            "selection": "stratified_stable_hash_v1",
            "quota": quota or QUOTA,
            "seed_policy": "sha256(benchmark|version|sample_id) 排序取前 quota 条",
        },
        "counts": {"total": len(q_items), "by_type": counts,
                   "source_groups": len({v["source_group_id"] for v in key_items.values()})},
        "files": {
            "questions": {"name": qpath.name, "sha256": _sha256_file(qpath), "contains_answers": False},
            "answer_key": {"name": kpath.name, "sha256": _sha256_file(kpath), "contains_answers": True, "send_to_teacher": False},
        },
        "item_ids": [it["item_id"] for it in q_items],
        "answer_key_sha256": _sha256_bytes(json.dumps(key_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")),
        "content_digest": _sha256_bytes(json.dumps(q_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")),
    }
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_profile(bdir)
    return manifest


def verify(bdir: Path) -> list[str]:
    """校验冻结目录：哈希一致、题面不含答案、题面与密钥 item_id 对齐。返回问题列表（空=OK）。"""
    bdir = Path(bdir)
    problems: list[str] = []
    mfiles = sorted(bdir.glob("*.manifest.json"))
    if len(mfiles) != 1:
        return [f"manifest 文件数量异常：{len(mfiles)}"]
    manifest = json.loads(mfiles[0].read_text(encoding="utf-8"))
    for role in ("questions", "answer_key"):
        finfo = manifest.get("files", {}).get(role)
        if not finfo:
            problems.append(f"manifest 缺少 {role} 文件记录"); continue
        p = bdir / finfo["name"]
        if not p.exists():
            problems.append(f"{role} 文件缺失：{p.name}"); continue
        if _sha256_file(p) != finfo["sha256"]:
            problems.append(f"{role} 文件 sha256 与 manifest 不一致（被改动或损坏）")
    qp = bdir / manifest["files"]["questions"]["name"]
    kp = bdir / manifest["files"]["answer_key"]["name"]
    q, k = json.loads(qp.read_text(encoding="utf-8")), json.loads(kp.read_text(encoding="utf-8"))
    q_text = qp.read_text(encoding="utf-8")
    if "expected_answer" in q_text or "reference_answer" in q_text:
        problems.append("questions 文件泄漏了答案字段")
    for it in q.get("items", []):
        if any(m.get("role") == "assistant" for m in it.get("messages", [])):
            problems.append(f"questions 样本 {it.get('item_id')} 含 assistant 消息")
        if any(key in it for key in ("expected_answer", "grading", "reference_answer")):
            problems.append(f"questions 样本 {it.get('item_id')} 含答案/评分键")
        if it.get("item_id") not in k.get("items", {}):
            problems.append(f"item_id 在 answer_key 中缺失：{it.get('item_id')}")
    qids = {it["item_id"] for it in q.get("items", [])}
    for kid in k.get("items", {}):
        if kid not in qids:
            problems.append(f"answer_key 多出题目：{kid}")
    if sorted(manifest.get("item_ids", [])) != sorted(qids):
        problems.append("manifest.item_ids 与 questions 不一致")
    if len(q.get("items", [])) != manifest.get("counts", {}).get("total"):
        problems.append("题量与 manifest.counts.total 不一致")
    return problems


def build_group_profile(q_payload: dict, key_payload: dict) -> dict:
    """统计基准题目的来源组分布（GPT 第四轮要求：评测报告必须能解释结果的来源结构）。"""
    q_by_id = {it["item_id"]: it for it in q_payload["items"]}
    groups: dict[str, list[str]] = {}
    for iid, v in key_payload["items"].items():
        groups.setdefault(v["source_group_id"], []).append(iid)
    total = len(q_payload["items"])
    per_group = []
    for gid, ids in groups.items():
        by_type: dict[str, int] = {}
        for iid in ids:
            t = q_by_id[iid]["sample_type"]
            by_type[t] = by_type.get(t, 0) + 1
        first_user = next((m["content"] for m in q_by_id[ids[0]]["messages"] if m.get("role") == "user"), "")
        per_group.append({"group_id": gid, "items": len(ids), "share": round(len(ids) / total, 4),
                          "by_type": dict(sorted(by_type.items())), "example_prompt": first_user[:80]})
    per_group.sort(key=lambda x: (-x["items"], x["group_id"]))
    by_type_total: dict[str, int] = {}
    for it in q_payload["items"]:
        by_type_total[it["sample_type"]] = by_type_total.get(it["sample_type"], 0) + 1
    top3 = sum(g["items"] for g in per_group[:3])
    return {
        "benchmark": q_payload["benchmark"], "version": q_payload["version"],
        "total_items": total, "source_groups": len(groups),
        "by_type": by_type_total,
        "per_group": per_group,
        "largest_group": per_group[0] if per_group else None,
        "top3_groups_items": top3, "top3_share": round(top3 / total, 4),
        "concentration_note": (
            f"最大来源组贡献 {per_group[0]['items'] if per_group else 0}/{total} 题；"
            f"前 3 个来源组合计 {top3}/{total} 题（{top3 / total:.0%}）。"
            "题目按任务类型分层，不保证来源组均衡；单一来源组的多道题不是独立样本，"
            "类别得分单题波动大，本基准只适合小规模候选筛选，不适合精确排名。"
        ),
    }


def write_profile(bdir: Path) -> dict:
    """在冻结目录旁补写来源组分布说明（不改动已冻结的 questions/answer_key/manifest 哈希文件）。"""
    bdir = Path(bdir)
    mfiles = sorted(bdir.glob("*.manifest.json"))
    if len(mfiles) != 1:
        raise ValueError(f"manifest 文件数量异常：{len(mfiles)}")
    manifest = json.loads(mfiles[0].read_text(encoding="utf-8"))
    q = json.loads((bdir / manifest["files"]["questions"]["name"]).read_text(encoding="utf-8"))
    k = json.loads((bdir / manifest["files"]["answer_key"]["name"]).read_text(encoding="utf-8"))
    prof = build_group_profile(q, k)
    prof["addendum"] = "GPT 第四轮审阅后增补；冻结文件（questions/answer_key/manifest）哈希未变。"
    (bdir / "source_group_profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    L = [f"# {prof['benchmark']} {prof['version']} 来源结构说明（增补，不改冻结内容）\n",
         f"- 题量 {prof['total_items']}；独立来源组 {prof['source_groups']} 个；各题型数量：" + "、".join(f"{k2} {v}" for k2, v in prof["by_type"].items()),
         f"- **最大来源组贡献 {prof['largest_group']['items']}/{prof['total_items']} 题（{prof['largest_group']['share']:.0%}）**；前 3 组共 {prof['top3_groups_items']} 题（{prof['top3_share']:.0%}）。",
         "", "| 来源组 | 题数 | 占比 | 题型分布 | 该组首题（截断） |", "|---|---|---|---|---|"]
    for g in prof["per_group"]:
        L.append(f"| `{g['group_id']}` | {g['items']} | {g['share']:.0%} | {g['by_type']} | {g['example_prompt'].replace('|', '/')} |")
    L += ["", f"> {prof['concentration_note']}", "",
          "结论口径：评测报告须按「组」报告一致性（同一来源组内多题是否同时答对/同时失败），不得把同组多题当独立样本算显著性；24 题仅作小规模候选筛选。", ""]
    (bdir / "来源结构说明.md").write_text("\n".join(L), encoding="utf-8")
    return prof


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", default=None, help="校验已冻结目录")
    ap.add_argument("--profile", default=None, help="为已冻结目录补写 source_group_profile.json 与 来源结构说明.md（不改冻结文件）")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--dataset", default="ontomesh-research")
    ap.add_argument("--dataset-version", default="v0.2.0")
    a = ap.parse_args()
    if a.verify:
        ps = verify(Path(a.verify))
        print("verify:", "OK" if not ps else ps)
        return 0 if not ps else 1
    if a.profile:
        prof = write_profile(Path(a.profile))
        print("profile ->", Path(a.profile) / "source_group_profile.json")
        print(json.dumps({k2: prof[k2] for k2 in ("total_items", "source_groups", "by_type", "largest_group", "top3_groups_items", "top3_share")}, ensure_ascii=False, indent=2))
        ps = verify(Path(a.profile))
        print("verify:", "OK" if not ps else ps)
        return 0 if not ps else 1
    mem = OntoMeshMemory(Config.from_env())
    try:
        m = freeze(mem, dataset_name=a.dataset, dataset_version=a.dataset_version,
                   out_root=Path(a.out_root) if a.out_root else None)
    except FileExistsError as e:
        print("拒绝覆盖：", e); return 2
    bdir = (Path(a.out_root) if a.out_root else ROOT / "data" / "benchmarks") / f"{m['benchmark']}-{m['version']}"
    print("frozen ->", bdir)
    print(json.dumps(m, ensure_ascii=False, indent=2))
    ps = verify(bdir)
    print("verify:", "OK" if not ps else ps)
    return 0 if not ps else 1


if __name__ == "__main__":
    raise SystemExit(main())
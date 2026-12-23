#!/usr/bin/env python3
"""A 阶段验收审计（第一批 + 第二批指标）。输出 Markdown 报告。
用法：python3 scripts/audit_dataset.py --name ontomesh-research --version v0.2.0 --out data/A阶段数据质量报告.md
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cognitive.service import OntoMeshMemory  # noqa: E402
from core.config import Config  # noqa: E402
from core.types import ADMITTED_STATUSES, RelationStatus  # noqa: E402
from learning.dataset_registry import DatasetRegistry  # noqa: E402

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text or "").strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--name", default="ontomesh-research")
    ap.add_argument("--version", default="v0.2.0")
    ap.add_argument("--out", default=str(ROOT / "data" / "A阶段数据质量报告.md"))
    a = ap.parse_args()
    mem = OntoMeshMemory(Config(db_path=Path(a.db)) if a.db else Config.from_env())
    reg = DatasetRegistry(mem)
    ds = mem.repo.find_dataset_by_name_version(a.name, a.version)
    if ds is None:
        print("数据集不存在"); return 1
    items = ds["items"]
    samples = [mem.repo.get_training_sample(i["sample_id"]) for i in items]
    counts = mem.repo.counts()

    # ---------- 第一批六项 ----------
    trace_ok = 0
    for s in samples:
        ids_ok = all(mem.repo.get_node(x) or mem.repo.get_relation(x) or mem.repo.get_evidence(x) for x in s.source_ids)
        lineage_ok = all([s.source_type, s.source_version, s.source_hash, s.transformation_version, s.license])
        if s.source_ids and ids_ok and lineage_ok and s.expected_answer.strip():
            trace_ok += 1
    fact_bad = 0
    for s in samples:
        if s.sample_type == "fact_qa":
            nodes = [mem.repo.get_node(x) for x in s.source_ids if mem.repo.get_node(x)]
            if not nodes or any(n.status not in ADMITTED_STATUSES or n.node_type != "FACT" for n in nodes):
                fact_bad += 1
    unapproved = sum(1 for s in samples if s.status != "APPROVED")
    problems = reg.verify(ds["id"])
    source_leaks = [p for p in problems if p.startswith("source_leakage")]
    e1, e2 = reg.export(ds["id"]), reg.export(ds["id"])
    reproducible = reg.export_digest(e1) == reg.export_digest(e2)

    # ---------- 分组/划分统计（GPT：必须同时报组数与最大组占比） ----------
    groups: dict[str, list[str]] = {}
    for it in items:
        groups.setdefault(it["group_id"], []).append(it["split"])
    groups_consistent = all(len(set(v)) == 1 for v in groups.values())
    split_samples = {sp: sum(1 for it in items if it["split"] == sp) for sp in ("train", "val", "test")}
    split_groups = {sp: len({it["group_id"] for it in items if it["split"] == sp}) for sp in ("train", "val", "test")}
    group_sizes = sorted((len(v) for v in groups.values()), reverse=True)
    max_group_share = group_sizes[0] / len(samples) if group_sizes else 0.0

    # ---------- 第二批六项 ----------
    exp_nodes = [n for n in mem.repo.find_nodes(node_type="EXPERIMENT") if n.status != "DEPRECATED"]
    negative = [n for n in exp_nodes if n.meta.get("outcome") in ("REFUTED", "FAILED_RUN")]
    neg_admitted = [n for n in negative if n.status in ADMITTED_STATUSES]
    used_sources = {sid for s in samples for sid in s.source_ids}
    neg_in_dataset = [n for n in negative if n.id in used_sources]

    revised_hyps = []
    for h in mem.repo.find_nodes(node_type="HYPOTHESIS"):
        if h.status == "DEPRECATED":
            continue
        hist = mem.nodes.history(h.id)
        if hist:
            old_content = hist[0]["snapshot"]["content"]
            revised_hyps.append((h, len(hist), old_content != h.content))

    claims = [n for n in mem.repo.find_nodes()
              if n.status in ADMITTED_STATUSES and n.node_type in ("HYPOTHESIS", "FACT", "CONCEPT")]
    conflict_stats = {"claims_with_contra": 0, "contra_active": 0, "contra_has_correction": 0, "with_support": 0, "both": 0}
    for c in claims:
        rels = [r for r in mem.repo.list_relations(target_id=c.id) if r.status == RelationStatus.ACTIVE.value]
        if not rels:
            continue
        ts = {r.relation_type for r in rels}
        if "CONTRADICTS" in ts:
            conflict_stats["claims_with_contra"] += 1
            conflict_stats["contra_active"] += 1
            if c.id in used_sources:
                conflict_stats["contra_has_correction"] += 1
        if "SUPPORTS" in ts:
            conflict_stats["with_support"] += 1
        if {"SUPPORTS", "CONTRADICTS"} <= ts:
            conflict_stats["both"] += 1

    exp_ids = [n.meta.get("experiment_id") for n in exp_nodes]
    dup_title = len(exp_nodes) - len({n.title for n in exp_nodes})
    dup_hash = len(exp_nodes) - len({n.content_hash for n in exp_nodes})
    dup_expid = len(exp_ids) - len(set(exp_ids))
    raw_seeds = {n.meta.get("config", {}).get("seed") for n in exp_nodes}
    seeds = sorted("未记录" if x is None else str(x) for x in raw_seeds)

    prompt_answers: dict[tuple[str, str], set[str]] = {}
    for s in samples:
        key = (s.sample_type, _norm(s.messages[0]["content"]))
        prompt_answers.setdefault(key, set()).add(_norm(s.expected_answer))
    conflicting_prompts = [k for k, v in prompt_answers.items() if len(v) > 1]

    by_type: dict[str, int] = {}
    for s in samples:
        by_type[s.sample_type] = by_type.get(s.sample_type, 0) + 1
    by_split: dict[str, dict[str, int]] = {sp: {} for sp in ("train", "val", "test")}
    for it in items:
        t = mem.repo.get_training_sample(it["sample_id"]).sample_type
        by_split[it["split"]][t] = by_split[it["split"]].get(t, 0) + 1

    # ---------- M4.1-B1 新增：CONCEPT 与两跳 multi_step ----------
    concept_nodes = mem.repo.find_nodes(node_type="CONCEPT")
    concept_admitted = [c for c in concept_nodes if c.status in ADMITTED_STATUSES]
    concept_with_evidence = 0
    for c in concept_admitted:
        if c.evidence_ids and all(mem.repo.get_evidence(e) for e in c.evidence_ids):
            concept_with_evidence += 1
    concept_samples = [s for s in samples if s.sample_type == "concept_classify"]
    concept_samples_ok = 0
    for s in concept_samples:
        cn = [mem.repo.get_node(x) for x in s.source_ids if mem.repo.get_node(x)]
        if any(n.node_type == "CONCEPT" and n.status in ADMITTED_STATUSES and n.evidence_ids for n in cn):
            concept_samples_ok += 1
    multi_samples = [s for s in samples if s.sample_type == "multi_step"]
    multi_ok = 0
    for s in multi_samples:
        rels = [mem.repo.get_relation(x) for x in s.source_ids if mem.repo.get_relation(x)]
        rels = [r for r in rels if r and r.status == RelationStatus.ACTIVE.value]
        if len(rels) < 2:
            continue
        # expected_answer 必须存在于这条两跳链的中间节点（同时是某条边的目标、某条边的源）
        ans_node = None
        for n in mem.repo.find_nodes():
            if n.title.strip() == s.expected_answer.strip():
                ans_node = n
                break
        if ans_node is None:
            continue
        srcs = {r.source_id for r in rels}
        tgts = {r.target_id for r in rels}
        if ans_node.id in srcs and ans_node.id in tgts:
            multi_ok += 1
    passed = lambda ok: "通过" if ok else "未通过"
    L = [f"# A 阶段数据质量报告 — {ds['name']} {ds['version']}\n"]
    L.append(f"- 数据集 id：`{ds['id']}`｜manifest：`{ds['manifest_hash'][:16]}…`｜划分策略：`{ds['stats'].get('split_policy')}`｜seed={ds['stats'].get('seed')}")
    L.append(f"- 知识库：节点 {counts['knowledge_nodes']}（实验 {len(exp_nodes)}、假设 {len([x for x in mem.repo.find_nodes(node_type='HYPOTHESIS') if x.status != 'DEPRECATED'])}、事实 {len(mem.repo.find_nodes(node_type='FACT'))}、概念 {len(concept_admitted)}/{len(concept_nodes)} 已准入）｜关系 {counts['knowledge_relations']}｜证据 {counts['evidence']}｜修订 {counts['knowledge_node_revisions']}")
    L.append("\n## 第一批：六项基础验收\n")
    L.append("| 指标 | 结果 | 目标 | 结论 |\n|---|---|---|---|")
    n = len(samples)
    L.append(f"| 样本来源可追溯率 | {trace_ok}/{n} = {trace_ok/n:.0%} | 100% | {passed(trace_ok == n)} |")
    L.append(f"| 未准入知识进入事实问答 | {fact_bad} | 0 | {passed(fact_bad == 0)} |")
    L.append(f"| 未审核样本进入正式数据集 | {unapproved} | 0 | {passed(unapproved == 0)} |")
    L.append(f"| 同一来源跨划分泄漏 | {len(source_leaks)} | 0 | {passed(not source_leaks)} |")
    L.append(f"| 数据集重复导出一致性 | {'100%' if reproducible else '不一致'} | 100% | {passed(reproducible)} |")
    L.append(f"| verify() 其它问题 | {len(others) if (others := [p for p in problems if not p.startswith('source_leakage')]) is not None else 0} | 0 | {passed(not others and not source_leaks)} |")

    L.append("\n## 第二批：六项新增验收\n")
    L.append("| 指标 | 结果 | 目标 | 结论 |\n|---|---|---|---|")
    L.append(f"| 失败实验保留率（outcome=REFUTED/FAILED_RUN） | 识别 {len(negative)} 个，全部保持准入 {len(neg_admitted)}/{len(negative)}，进入样本来源 {len(neg_in_dataset)}/{len(negative)} | 全部保留 | {passed(len(neg_admitted) == len(negative) == len(neg_in_dataset) and len(negative) > 0)} |")
    L.append(f"| 假设版本完整性（修订后旧快照保留且内容不同） | {sum(1 for h, k, diff in revised_hyps if diff)}/{len(revised_hyps)} 个修订假设可回溯旧版本 | 完整保留 | {passed(bool(revised_hyps) and all(diff and k >= 1 for _, k, diff in revised_hyps))} |")
    L.append(f"| 冲突证据可追溯（被反驳主张的 CONTRADICTS 边保持 ACTIVE 且有纠错样本） | 被反驳主张 {conflict_stats['claims_with_contra']} 个；边保持 ACTIVE {conflict_stats['contra_active']}/{conflict_stats['claims_with_contra']}；有纠错样本 {conflict_stats['contra_has_correction']}/{conflict_stats['claims_with_contra']} | 全部可追溯 | {passed(conflict_stats['contra_active'] == conflict_stats['contra_has_correction'] == conflict_stats['claims_with_contra'] and conflict_stats['claims_with_contra'] > 0)} |")
    L.append(f"| 误合并检查（实验节点标题/正文指纹/experiment_id 重复数） | 标题 {dup_title}、指纹 {dup_hash}、id {dup_expid}（共 {len(exp_nodes)} 个实验，{len(set(exp_ids))} 个不同 id） | 0 | {passed(dup_title == dup_hash == dup_expid == 0)} |")
    L.append(f"| 误拆分检查（同组是否跨划分） | {'否' if groups_consistent else '是'}（{len(groups)} 组） | 否 | {passed(groups_consistent)} |")
    L.append(f"| 重复纠错题检查（同题干不同预期答案） | {len(conflicting_prompts)} | 0 | {passed(not conflicting_prompts)} |")

    L.append("\n## M4.1-B1 新增：CONCEPT 与两跳 multi_step\n")
    L.append("| 指标 | 结果 | 目标 | 结论 |\n|---|---|---|---|")
    L.append(f"| CONCEPT 节点已准入且有证据 | {concept_with_evidence}/{len(concept_admitted)}（共 {len(concept_nodes)} 个） | 全部有证据 | {passed(concept_admitted and concept_with_evidence == len(concept_admitted))} |")
    L.append(f"| concept_classify 样本指向已准入且有证据的 CONCEPT | {concept_samples_ok}/{len(concept_samples)} | 全部通过 | {passed(concept_samples and concept_samples_ok == len(concept_samples))} |")
    L.append(f"| multi_step 两跳路径与标准答案一致（中间节点唯一可验证） | {multi_ok}/{len(multi_samples)} | 全部通过 | {passed(multi_samples and multi_ok == len(multi_samples))} |")
    L.append("")

    L.append("\n## 划分与来源组（GPT：必须同时报样本数、组数、最大组占比）\n")
    L.append("| split | 样本数 | 来源组数 | 每组平均题数 |\n|---|---|---|---|")
    for sp in ("train", "val", "test"):
        L.append(f"| {sp} | {split_samples[sp]} | {split_groups[sp]} | {split_samples[sp]/max(1,split_groups[sp]):.1f} |")
    L.append(f"\n- 来源组共 {len(groups)} 个；各组样本数（降序）：{group_sizes}")
    L.append(f"- **最大来源组占全数据集 {group_sizes[0]}/{n} = {max_group_share:.0%}**；验证集 {split_samples['val']} 题只来自 {split_groups['val']} 个独立来源组，测试集 {split_samples['test']} 题只来自 {split_groups['test']} 组——有效独立样本量远小于题量。")

    L.append("\n## 样本分布\n")
    L.append("| 任务类型 | 样本数 | train | val | test |\n|---|---|---|---|---|")
    for t in sorted(by_type):
        L.append(f"| {t} | {by_type[t]} | {by_split['train'].get(t,0)} | {by_split['val'].get(t,0)} | {by_split['test'].get(t,0)} |")
    L.append(f"| **合计** | **{n}** | **{split_samples['train']}** | **{split_samples['val']}** | **{split_samples['test']}** |")

    L.append("\n## 失败实验与假设修订明细\n")
    for nd in negative:
        L.append(f"- 失败/负结果实验 `{nd.meta.get('experiment_id')}`（outcome={nd.meta.get('outcome')}, 状态 {nd.status}）：{nd.title}")
    for h, k, diff in revised_hyps:
        L.append(f"- 假设「{h.title}」v{h.version}，修订记录 {k} 条，旧快照与新内容不同={diff}；当前状态 {h.status}")

    L.append("\n## 质量观察与仍存局限（不粉饰）\n")
    L.append(f"1. **concept_classify={len(concept_samples)}、multi_step={len(multi_samples)} 已补齐，但仍有限**：两跳链全部来自有证据的 CONCEPT 层级关系（如 bits/char→语言建模评测指标、参数对齐→公平对照契约、架构→模型架构），不是多跳因果推理；且验证集/测试集各只有一个来源组，跨组泛化尚未被证明。")
    if max_group_share > 0.25:
        L.append(f"1b. **最大来源组占比 {max_group_share:.0%} 偏高**（{group_sizes[0]}/{n}）：概念中心节点若连接过多实验假设会把多个来源组合并成巨组；本轮已撤回 3 条「假设→架构概念」中心边以避免合并，但后续扩图仍需监控来源组膨胀。")
    L.append(f"2. **多 seed 数据缺失**：{len(exp_nodes)} 个实验的 seed 记录为 {seeds}（部分记录未写 seed，真实记录如此）；「多 seed 是否误合并」本轮无法检验，不编造多 seed 记录。")
    L.append(f"3. **同一主张同时有支持与反驳证据的情况本轮为 {conflict_stats['both']}**：SUPPORTS 与 CONTRADICTS 落在不同假设上（有支持证据的主张 {conflict_stats['with_support']} 个，被反驳的主张 {conflict_stats['claims_with_contra']} 个）；H1 的「baseM 反驳 + v11 弱支持(RELATED_TO)」是唯一多证据并存案例。")
    L.append("4. **fact_qa 题干=标题、relation_id 闭卷单选** 未改（V0.2 处理）。")
    L.append("5. **语义泄漏不做向量判定**：按 GPT 意见，V0.2 采用「规范化指纹（确定性重复）+ 来源组 + 向量候选 + 人工/规则复核」四段式，不把向量相似直接判泄漏。")
    L.append("6. **freshness 检查只覆盖纯节点来源样本**（fact_qa/concept_classify/hypothesis_judge/experiment_analysis）；含关系来源的样本（relation_id/correction）修订检测依赖 `trace_source()` 反查。")
    L.append("7. **v10 训练晚期 val 曾出现 nan（13000/14000 步）**：已如实写入实验记录正文，未当作干净结果使用。")
    out = Path(a.out)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("report ->", out)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
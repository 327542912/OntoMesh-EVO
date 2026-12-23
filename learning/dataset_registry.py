"""Dataset Registry（M3）：数据集版本、样本哈希、确定性划分、复现导出与回溯。

- 只允许 APPROVED 样本进数据集；
- 同一规范化指纹不得重复；
- train/val/test 划分由 (seed, sample_id) 哈希确定性决定：同输入同版本 → 同划分同 manifest；
- trace_source(source_id)：反查受某原始知识/证据影响的全部样本与数据集（错误知识回溯用）。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from cognitive.service import OntoMeshMemory
from core.types import SampleStatus, TrainingSample
from learning.data_filter import dedupe_hash
from learning.dataset_builder import BUILD_VERSION


def _rank(seed: int | str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def compute_source_groups(mem: OntoMeshMemory, samples: list[TrainingSample]) -> dict[str, str]:
    """Group Split（GPT 审阅问题 1）：共享任一知识节点/关系的样本归为同一 source group。

    用并查集对样本来源的 KnowledgeNode / KnowledgeRelation 求连通分量；
    同一实验记录派生的样本（事实问答/关系识别/纠错/多步）必然共享节点 → 同组 → 同划分。
    证据 id 不参与分组（同一份日志可能服务多个实验，按它合并会把一切并成一组）。
    """
    repo = mem.repo
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sample_nodes: dict[str, list[str]] = {}
    for s in samples:
        ids = [sid for sid in s.source_ids if repo.get_node(sid) is not None or repo.get_relation(sid) is not None]
        # 关系 id 也折到它两端的节点上，保证「关系样本」和「节点样本」连通
        expanded: list[str] = []
        for sid in ids:
            rel = repo.get_relation(sid)
            if rel is not None:
                expanded.extend([rel.source_id, rel.target_id])
            else:
                expanded.append(sid)
        expanded = sorted(set(expanded))
        sample_nodes[s.id] = expanded
        for a, b in zip(expanded, expanded[1:]):
            union(a, b)
    comp: dict[str, list[str]] = {}
    for nodes in sample_nodes.values():
        for n in nodes:
            comp.setdefault(find(n), []).append(n)
    comp_members = {root: sorted(set(v)) for root, v in comp.items()}
    out: dict[str, str] = {}
    for s in samples:
        nodes = sample_nodes[s.id]
        if not nodes:
            out[s.id] = "grp_s_" + hashlib.sha256(s.id.encode()).hexdigest()[:12]
        else:
            root = find(nodes[0])
            out[s.id] = "grp_" + hashlib.sha256("|".join(comp_members[root]).encode()).hexdigest()[:12]
    return out


class DatasetRegistry:
    def __init__(self, memory: OntoMeshMemory):
        self.mem = memory
        self.repo = memory.repo

    def create(self, name: str, version: str, sample_ids: list[str], seed: int = 7,
               ratios: tuple[float, float, float] = (0.8, 0.1, 0.1), note: str = "") -> dict[str, Any]:
        ids = sorted(set(sample_ids))
        if len(ids) < 3:
            raise ValueError("至少需要 3 条 APPROVED 样本才能划分 train/val/test")
        samples: list[TrainingSample] = []
        for sid in ids:
            s = self.repo.get_training_sample(sid)
            if s is None:
                raise ValueError(f"样本不存在: {sid}")
            if s.status != SampleStatus.APPROVED.value:
                raise ValueError(f"样本未获批，不能进数据集: {sid}（状态 {s.status}）")
            samples.append(s)
        hashes = [dedupe_hash(s) for s in samples]
        if len(set(hashes)) != len(hashes):
            raise ValueError("存在规范化重复样本，先回去重")
        assert abs(sum(ratios) - 1.0) < 1e-9, "ratios 之和必须为 1"
        # ---- Group Split：按来源连通分量分组，整组进同一个划分 ----
        groups = compute_source_groups(self.mem, samples)
        by_group: dict[str, list[str]] = {}
        for s in samples:
            by_group.setdefault(groups[s.id], []).append(s.id)
        n = len(samples)
        n_val = max(1, int(round(n * ratios[1])))
        n_test = max(1, int(round(n * ratios[2])))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError("样本太少，训练集为空")
        if len(by_group) < 3:
            raise ValueError(f"来源分组只有 {len(by_group)} 组，不足以同时划分 train/val/test（需要至少 3 个互不共享来源的组）")
        # 先把 val / test 各挑一组「体积最接近目标」的组（并列按 seed 哈希定序），其余全进 train。
        # 这样小数据集也能保证 val/test 非空且不拆组；组按 seed 哈希排序保证可复现。
        remaining = sorted(by_group, key=lambda g: _rank(seed, g))
        split_of_group: dict[str, str] = {}
        for sp, target in (("val", n_val), ("test", n_test)):
            pick = min(remaining, key=lambda g: (abs(len(by_group[g]) - target), _rank(seed, g)))
            split_of_group[pick] = sp
            remaining.remove(pick)
        for gid in remaining:
            split_of_group[gid] = "train"
        cur = {sp: sum(len(by_group[g]) for g, x in split_of_group.items() if x == sp)
               for sp in ("train", "val", "test")}
        if cur["train"] < 1:
            raise ValueError("来源分组不足：除 val/test 外没有剩余组可进 train")
        items = [(sid, split_of_group[gid], gid) for gid, sids in by_group.items() for sid in sids]
        items.sort()
        manifest = hashlib.sha256(json.dumps({
            "name": name, "version": version, "seed": seed,
            "transform": BUILD_VERSION, "split_policy": "group_by_shared_source_v1",
            "items": [(sid, sp, gid, self.repo.get_training_sample(sid).source_hash) for sid, sp, gid in items],
        }, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        dataset_id = "ds_" + hashlib.sha256(f"{name}@{version}:{manifest}".encode()).hexdigest()[:12]
        stats = {"total": n, "train": cur["train"], "val": cur["val"], "test": cur["test"], "seed": seed,
                 "groups": len(by_group), "split_policy": "group_by_shared_source_v1",
                 "by_type": {t: sum(1 for s in samples if s.sample_type == t)
                             for t in sorted({s.sample_type for s in samples})}}
        existing = self.repo.find_dataset_by_name_version(name, version)
        if existing is not None:
            if existing["manifest_hash"] == manifest:
                return existing                      # 幂等：同输入同版本 → 直接返回已登记版本
            raise ValueError(f"数据集 {name}@{version} 已存在且 manifest 不同（内容变化请升 version）")
        self.repo.insert_dataset(dataset_id, name, version, manifest, stats, note, items)
        return self.repo.get_dataset(dataset_id)

    def export(self, dataset_id: str) -> dict[str, Any]:
        """确定性导出：同数据集重复导出得到逐字节相同 JSON。"""
        ds = self.repo.get_dataset(dataset_id)
        if ds is None:
            raise KeyError(f"数据集不存在: {dataset_id}")
        out_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for item in ds["items"]:
            s = self.repo.get_training_sample(item["sample_id"])
            out_splits[item["split"]].append({
                "id": s.id, "source_group_id": item["group_id"], "sample_type": s.sample_type,
                "messages": [*s.messages, {"role": "assistant", "content": s.expected_answer}],
                "source_ids": s.source_ids, "source_hash": s.source_hash,
                "transformation_version": s.transformation_version, "license": s.license,
            })
        for sp in out_splits:
            out_splits[sp].sort(key=lambda x: x["id"])
        return {"dataset": {k: ds[k] for k in ("id", "name", "version", "manifest_hash", "stats", "note")},
                "splits": out_splits}

    @staticmethod
    def export_digest(payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    # ---------------- 回溯 ----------------
    def trace_source(self, source_id: str) -> dict[str, Any]:
        """某原始知识/证据变动时，找出所有受影响的样本与数据集（按 source_hash 血缘）。"""
        affected_samples = [s.id for s in self.repo.list_training_samples() if source_id in s.source_ids]
        datasets = []
        for d in self.repo.list_datasets():
            ids = {sid for sid, _, _ in self.repo.list_dataset_items(d["id"])}
            hit = sorted(ids & set(affected_samples))
            if hit:
                datasets.append({"dataset_id": d["id"], "name": d["name"], "version": d["version"], "samples": hit})
        return {"source_id": source_id, "affected_samples": sorted(affected_samples), "datasets": datasets}

    # ---------------- 一致性检查 ----------------
    def verify(self, dataset_id: str) -> list[str]:
        ds = self.repo.get_dataset(dataset_id)
        if ds is None:
            raise KeyError(f"数据集不存在: {dataset_id}")
        problems = []
        seen_ids, seen_hash = set(), {}
        for it in ds["items"]:
            sid, sp = it["sample_id"], it["split"]
            if sp not in ("train", "val", "test"):
                problems.append(f"bad_split:{sid}")
            if sid in seen_ids:
                problems.append(f"duplicate_item:{sid}")
            seen_ids.add(sid)
            s = self.repo.get_training_sample(sid)
            if s is None:
                problems.append(f"missing_sample:{sid}"); continue
            if s.status != SampleStatus.APPROVED.value:
                problems.append(f"not_approved:{sid}")
            h = dedupe_hash(s)
            if h in seen_hash and seen_hash[h] != sp:
                problems.append(f"leakage_across_splits:{seen_hash[h]}<->{sp}:{sid}")
            seen_hash[h] = sp
        # 来源级泄漏（GPT 问题 1）：同一知识节点/关系出现在不同划分 → 报错
        owner: dict[str, str] = {}
        for it in ds["items"]:
            s = self.repo.get_training_sample(it["sample_id"])
            if s is None:
                continue
            for sid in s.source_ids:
                if self.repo.get_node(sid) is None and self.repo.get_relation(sid) is None:
                    continue   # 证据/其他 id 不作为分组来源
                prev = owner.get(sid)
                if prev is None:
                    owner[sid] = it["split"]
                elif prev != it["split"]:
                    problems.append(f"source_leakage:{sid}:{min(prev, it['split'])}<->{max(prev, it['split'])}")
        return problems
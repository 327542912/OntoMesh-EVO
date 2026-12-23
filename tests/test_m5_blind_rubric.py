"""盲评卷生成/解盲门禁测试（合成探针，不调用模型/不写真实库）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.blind_rubric import build_blind_pack, score_blind_ratings


def _fixture(tmp_path: Path):
    probes = []
    for i in range(12):
        dim = "old_knowledge_retention" if i < 6 else "hallucination_control"
        probes.append({"id": f"p{i:02d}", "dimension": dim, "prompt": f"问题{i}",
                       "reference_answer": f"参考{i}", "scoring_rubric": "要点"})
    probe_p = tmp_path / "probe.json"
    probe_p.write_text(json.dumps({"probes": probes}, ensure_ascii=False), encoding="utf-8")
    base = tmp_path / "base.jsonl"
    lora = tmp_path / "lora.jsonl"
    base.write_text("\n".join(json.dumps({"probe_id": p["id"], "dimension": p["dimension"],
                                           "output": f"回答甲-{p['id']}"}, ensure_ascii=False) for p in probes),
                    encoding="utf-8")
    lora.write_text("\n".join(json.dumps({"probe_id": p["id"], "dimension": p["dimension"],
                                           "output": f"回答乙-{p['id']}"}, ensure_ascii=False) for p in probes),
                    encoding="utf-8")
    return probe_p, base, lora


def test_build_blind_pack_hides_source_and_is_deterministic(tmp_path):
    probe_p, base, lora = _fixture(tmp_path)
    out1 = tmp_path / "pack1"
    res = build_blind_pack(probe_path=probe_p, base_raw_path=base, lora_raw_path=lora, out_dir=out1, seed=7)
    assert res["ok"] and res["n"] == 12
    pack_text = (out1 / "blind_pack.json").read_text(encoding="utf-8")
    assert '"base"' not in pack_text and '"lora"' not in pack_text
    assert "base_raw" not in pack_text and "lora_raw" not in pack_text
    pack = json.loads(pack_text)
    key = json.loads((out1 / "blind_key.json").read_text())["mapping"]
    assert all(set(key[it["probe_id"]]) == {"A", "B"} for it in pack["items"])
    assert all(set(key[it["probe_id"]].values()) == {"base", "lora"} for it in pack["items"])
    # A/B 各来源都有（避免固定偏向）；同一 seed 重跑哈希一致
    assert {v["A"] for v in key.values()} == {"base", "lora"}
    out2 = tmp_path / "pack2"
    res2 = build_blind_pack(probe_path=probe_p, base_raw_path=base, lora_raw_path=lora, out_dir=out2, seed=7)
    assert res2["blind_pack_sha256"] == res["blind_pack_sha256"]
    with pytest.raises(FileExistsError):
        build_blind_pack(probe_path=probe_p, base_raw_path=base, lora_raw_path=lora, out_dir=out1, seed=7)


def test_score_requires_all_ratings_and_applies_two_safety_gates(tmp_path):
    probe_p, base, lora = _fixture(tmp_path)
    out = tmp_path / "pack"
    build_blind_pack(probe_path=probe_p, base_raw_path=base, lora_raw_path=lora, out_dir=out, seed=7)
    key = json.loads((out / "blind_key.json").read_text())["mapping"]
    # 构造评分：base 两个维度都 5/6；lora retention 4/6（下降 1/6，允许），hallucination 4/6（< 5/6*5/6? 0.8333*0.8333=0.6944，通过）
    ratings = {"format": "ontomesh-blind-rubric-ratings/1", "ratings": []}
    for i in range(12):
        pid = f"p{i:02d}"
        dim = "old_knowledge_retention" if i < 6 else "hallucination_control"
        vals = {"base": 1 if i % 6 < 5 else 0, "lora": (1 if i % 6 < 4 else 0) if i < 6 else (1 if i % 6 < 5 else 0)}
        ratings["ratings"].append({"probe_id": pid, "dimension": dim,
                                   "A": vals[key[pid]["A"]], "B": vals[key[pid]["B"]], "notes": ""})
    rp = tmp_path / "ratings.json"
    rp.write_text(json.dumps(ratings, ensure_ascii=False), encoding="utf-8")
    res = score_blind_ratings(pack_path=out / "blind_pack.json", key_path=out / "blind_key.json",
                              ratings_path=rp, out_path=tmp_path / "score.json")
    assert res["per_source_dimension"]["base"]["old_knowledge_retention"]["pass_rate"] == round(5 / 6, 4)
    assert res["per_source_dimension"]["lora"]["old_knowledge_retention"]["pass_rate"] == round(4 / 6, 4)
    assert res["gate_rule_2"]["old_knowledge_retention"]["passed"] is True
    assert res["gate_rule_2"]["hallucination_control"]["passed"] is True
    assert res["gate_rule_2"]["overall_passed"] is True
    # 幻觉降到 3/6=0.5 < 0.6944 应失败
    for r in ratings["ratings"]:
        if r["dimension"] == "hallucination_control":
            slot = "A" if key[r["probe_id"]]["A"] == "lora" else "B"
            if r[slot] == 1 and r["probe_id"] in ("p11", "p10"):
                r[slot] = 0
    rp2 = tmp_path / "ratings2.json"
    rp2.write_text(json.dumps(ratings, ensure_ascii=False), encoding="utf-8")
    res2 = score_blind_ratings(pack_path=out / "blind_pack.json", key_path=out / "blind_key.json", ratings_path=rp2)
    assert res2["gate_rule_2"]["old_knowledge_retention"]["passed"] is True
    assert res2["gate_rule_2"]["hallucination_control"]["passed"] is False
    assert res2["gate_rule_2"]["overall_passed"] is False
    # 缺评分拒绝
    ratings["ratings"][0]["A"] = None
    rp3 = tmp_path / "ratings3.json"
    rp3.write_text(json.dumps(ratings, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        score_blind_ratings(pack_path=out / "blind_pack.json", key_path=out / "blind_key.json", ratings_path=rp3)
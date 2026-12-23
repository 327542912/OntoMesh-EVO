"""v0.5 事实表示与参数更新机制实验：数据隔离、评分器、预算与负结果回归。"""
from __future__ import annotations
import json
from pathlib import Path

from training.param_learning_v5_common import (
    OUT_ROOT, TRAIN_SEQ_LEN, ARM_STEPS, BATCH, v5_fact_match, score_probe_v5,
    parse_slots, memory_consistency_v5,
)
from training.representation_v5 import TRAIN_FILE, PROBES_FILE_V5, build_v3_items
from training.tokenizer import ByteTokenizer, EOS_ID

REPORT = OUT_ROOT / "report.json"


def _probe(expected, pid="test", **kw):
    return {"id": pid, "expected": expected, "rubric_keywords": kw.get("rubric_keywords")}


def test_v5_training_data_and_probe_freeze():
    doc = json.loads(TRAIN_FILE.read_text(encoding="utf-8"))
    probes = json.loads(PROBES_FILE_V5.read_text(encoding="utf-8"))
    assert probes["status"] == "PREREGISTERED_NOT_RUN"
    assert len(probes["probes"]) == 66
    assert probes["counts"] == {
        "reading_paraphrase": 16, "output_form": 8, "condition": 10,
        "info_order": 8, "version": 8, "stale_negation": 8, "conflict_current": 8,
    }
    # Q/S 输入题面逐字相同，仅目标形式不同
    assert len(doc["samples"]) == 31
    for row in doc["samples"]:
        assert row["prompt"] and row["q_target"] and row["s_target"]
        assert row["q_target"] != row["s_target"]
    # 旧回放仅 F2–F6，不含已过时 F1 v1=7天；且与 current 样本同 prompt 时 S 目标不得矛盾
    assert all(r["fact_id"] in {"F2", "F3", "F4", "F5", "F6"} for r in doc["old_replay"])
    assert all("7天" not in r["prompt"] for r in doc["old_replay"])
    cur_by_prompt = {r["prompt"]: r["s_target"] for r in doc["samples"] if r["type"] == "current"}
    for r in doc["old_replay"]:
        assert cur_by_prompt[r["prompt"]] == r["s_target"], r["prompt"]
    # 长度守卫：所有训练样本必须 <= T=128（含 EOS）
    tok = ByteTokenizer()
    mx = 0
    for row in doc["samples"] + doc["old_replay"] + doc["noise"]:
        for key in ("q_target", "s_target"):
            n = len(tok.encode(row["prompt"] + "\n答：")) + len(tok.encode(row[key])) + 1
            mx = max(mx, n)
            assert n <= TRAIN_SEQ_LEN, (n, row["id"], key)
    assert mx <= TRAIN_SEQ_LEN
    # 探针与训练问法无逐字重合
    train_prompts = {r["prompt"] for r in doc["samples"]}
    assert all(p["prompt"] not in train_prompts for p in probes["probes"])
    assert probes["probe_independence"]["exact_prompt_overlap"] == 0
    assert probes["probe_independence"]["max_char_trigram_jaccard"] < 0.50


def test_v5_scoring_semantics_and_structure():
    cases = [
        (_probe("10天"), "字段=退货申请期限；值=10天；版=v2；状态=当前", True),
        (_probe("10天"), "10天", True),
        (_probe("10天"), "10天15天", False),
        (_probe("10天"), "值=10天15天", False),
        (_probe("3天"), "差值=3天", True),
        (_probe("已失效"), "旧值=7天；状态=已失效", True),
        (_probe("已失效"), "旧值=7天；状态=当前", False),
        (_probe("超过"), "判断=超过", True),
        (_probe("超过"), "判断=在期限内超过", False),
        (_probe("超过"), "未超过", False),
        (_probe("在期限内"), "在期限内", True),
        (_probe("在期限内"), "判断=在期限内", True),
        (_probe("在服务时间内"), "判断=不在服务时间内", False),
        (_probe("不在服务时间内"), "判断=不在服务时间内", True),
        (_probe("不在服务时间内"), "在服务时间内", False),
    ]
    for probe, raw, expected in cases:
        assert score_probe_v5(probe, raw) is expected, (probe, raw)
    assert parse_slots("字段=退货申请期限；值=10天；版=v2；状态=当前") == {
        "字段": "退货申请期限", "值": "10天", "版": "v2", "状态": "当前",
    }
    # 永久负基线中已撤回的 v3p_031 矛盾输出必须拒绝
    v3 = {p["id"]: p for p in build_v3_items()}
    assert score_probe_v5(v3["v3p_031"], "在期限内超过") is False
    assert score_probe_v5(v3["v3p_031"], "判断=超过") is True


def test_v5_memory_consistency_strict_with_structured_records():
    m = memory_consistency_v5("字段=退货申请期限；值=10天；版=v2；状态=当前", "7天")
    assert m["consistency"]["new_fact_adoption"] is True
    assert m["consistency"]["stale_fact_leakage"] is False
    assert m["consistency"]["rollback_restores_state"] is True
    assert m["consistency"]["old_version_traceable"] is True
    assert m["consistency"]["conflict_detection"] is True
    m2 = memory_consistency_v5("字段=退货申请期限；值=10天15天；版=v2；状态=当前", "7天")
    assert m2["consistency"]["new_fact_adoption"] is False
    assert v5_fact_match("10天15天", "10天") is False
    assert v5_fact_match("值=10天", "10天") is True


def test_v5_report_is_honest_and_budgeted():
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    assert r["version"] == "v0.5"
    assert r["probe_status_in_file"] == "PREREGISTERED_NOT_RUN"
    assert r["budget_check_all_equal"] is True
    expected = ARM_STEPS * BATCH * TRAIN_SEQ_LEN
    assert r["budget_audit"]["processed_tokens_per_arm_expected"] == expected
    assert r["budget_audit"]["all_equal"] is True
    assert len(r["runs"]) == 6
    for run in r["runs"]:
        assert run["config"] in ("149k", "694k") and run["seed"] in (7, 13, 29)
        assert set(run["arms"]) == {"Q_plain_qa", "S_structured_fact"}
        assert run["base_old_retention"]["passed"] == 6
        assert run["rollback"]["param_f1_is_7tian"] is True
        for name, a in run["arms"].items():
            assert a["budget"]["processed_tokens_phase"] == expected
            assert a["train_fit"]["total"] == 31
            assert a["probes"]["total"] == 66
            assert a["old_retention_F2_F6"]["total"] == 5
            assert a["permanent_negative_v3"]["total"] == 32
            cons = a["memory_consistency"]["consistency"]
            assert cons["old_version_traceable"] is True
            assert cons["stale_fact_leakage"] is False
            assert cons["rollback_restores_state"] is True
            assert cons["conflict_detection"] is True
        # 逻辑回归：结构化监督未应被误报为永久负基线改善
        for name, a in run["arms"].items():
            for k in ("confusion", "combination"):
                assert a["permanent_negative_v3"]["by_kind"][k]["passed"] == 0
    # 汇总必须分开训练拟合与独立探针，且提供 S-Q 差；不把输出模板当事实表示
    summary = r["summary_by_config"]
    for cfg in ("149k", "694k"):
        s = summary[cfg]
        assert s["S_minus_Q"]["fit_total"] == round(
            s["arms"]["S_structured_fact"]["fit_total_mean"] - s["arms"]["Q_plain_qa"]["fit_total_mean"], 4)
        for arm in ("Q_plain_qa", "S_structured_fact"):
            assert "reading_paraphrase_mean" in s["arms"][arm]
            assert "condition_mean" in s["arms"][arm]
            assert "hypothesis_verdict" in s["arms"][arm]
    # 本批证据：结构化监督没有带来独立改写读取优势，且 149k 的版本族弱部分迁移不能冒充通用表示
    assert summary["149k"]["arms"]["S_structured_fact"]["reading_paraphrase_mean"] <= 0.10
    assert summary["149k"]["arms"]["Q_plain_qa"]["output_form_mean"] <= 0.10
    assert summary["694k"]["arms"]["S_structured_fact"]["reading_paraphrase_mean"] <= 0.10
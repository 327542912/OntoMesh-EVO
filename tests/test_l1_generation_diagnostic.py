"""L1 Greedy vs Teacher-forced 行为诊断的回归检查。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "data/l1_fact_binding_v0.1"
PREREG = DIR / "generation_diagnostic_preregistration.json"
REPORT = DIR / "generation_diagnostic_report.json"
V01 = DIR / "report.json"
CATS = {"WRONG_VALUE", "TRUNCATED_ANSWER", "BYTE_OR_DECODE_ERROR", "REPETITION", "CROSS_FACT_COLLISION", "OTHER"}


def load():
    return json.loads(REPORT.read_text(encoding="utf-8")), json.loads(V01.read_text(encoding="utf-8"))


def row(rows, tag, seed, step, fid, tmpl, split="heldout"):
    return next(r for r in rows if r["tag"] == tag and r["seed"] == seed and r["step"] == step
                and r["fact_id"] == fid and r["template"] == tmpl and r["split"] == split)


def test_diagnostic_prereg_and_checkpoint_verification():
    r, v01 = load()
    pre = json.loads(PREREG.read_text(encoding="utf-8"))
    assert pre["status"] == "PREREGISTERED_BEFORE_RUN"
    assert pre["params"] == 149184 and pre["lr"] == 1e-3 and pre["seeds"] == [7, 13, 29]
    assert pre["checkpoints"] == [200, 600]
    assert pre["teacher_forced_definition"]["prompt_loss_excluded"] is True
    assert "EOS" in pre["teacher_forced_definition"]["answer_sequence"]
    assert r["status"] == "BEHAVIORAL_DIAGNOSTIC_COMPLETE"
    assert len(r["checkpoint_reconstruction_and_verification"]) == 12
    assert all(c["verified_against_v01"] for c in r["checkpoint_reconstruction_and_verification"])
    # 重建 checkpoint 的 train/heldout 计数必须与 v0.1 report 完全一致
    for c in r["checkpoint_reconstruction_and_verification"]:
        vrun = next(x for x in v01["runs"] if x["tag"] == c["tag"] and x["seed"] == c["seed"])
        ck = vrun["checkpoints"][str(c["step"])]
        assert c["train_passed"] == ck["train_passed"] == 16
        assert c["heldout_passed"] == ck["heldout_passed"]
        assert Path(ROOT / c["path"]).exists()


def test_all_rows_and_counts():
    r, _ = load()
    rows = r["rows"]
    assert len(rows) == 480  # 2 tags × 3 seeds × 2 checkpoints × 40 items
    counts = {}
    for x in rows:
        k = (x["tag"], x["step"], x["split"])
        counts.setdefault(k, [0, 0])
        counts[k][0] += 1
        counts[k][1] += bool(x["classification"]["exact_normalized"])
    for k, v in counts.items():
        assert v[0] == (48 if k[2] == "train" else 72)  # 3 seeds × (16 train / 24 heldout)
    assert all(counts[(tag, step, "train")][1] == 48 for tag in ("original", "permuted") for step in (200, 600))
    assert counts[("original", 200, "heldout")][1] == 15
    assert counts[("original", 600, "heldout")][1] == 12
    assert counts[("permuted", 200, "heldout")][1] == 10
    assert counts[("permuted", 600, "heldout")][1] == 5
    for x in rows:
        assert set(x["classification"]["labels"]) <= CATS
        assert isinstance(x["classification"]["labels"], list)
        if x["classification"]["exact_normalized"]:
            assert x["classification"]["labels"] == []
            assert x["first_mismatch_byte_index"] is None


def test_teacher_forced_definition_per_position_and_eos():
    r, _ = load()
    rows = r["rows"]
    for x in rows:
        tf = x["teacher_forced"]
        g = x["greedy"]
        exp = bytes(x["expected_utf8_bytes"])
        assert tf["prompt_loss_excluded"] is True
        assert tf["answer_byte_count"] == len(exp)
        assert tf["answer_token_count"] == len(exp) + 1
        assert len(tf["per_position"]) == tf["answer_token_count"]
        assert tf["answer_eos_index"] == len(tf["per_position"]) - 1
        assert tf["per_position"][-1]["is_eos"] is True
        assert tf["per_position"][-1]["target_token_id"] == 258
        assert abs(tf["eos_loss"] - tf["per_position"][-1]["ce_loss"]) < 1e-6
        mean = sum(p["ce_loss"] for p in tf["per_position"]) / len(tf["per_position"])
        assert abs(tf["mean_answer_loss_all_tokens"] - mean) < 2e-5
        bytes_mean = sum(p["ce_loss"] for p in tf["per_position"][:-1]) / len(tf["per_position"][:-1])
        assert abs(tf["mean_answer_loss_bytes_only"] - bytes_mean) < 2e-5
        assert tf["max_position_index"] == max(range(len(tf["per_position"])),
                                               key=lambda i: tf["per_position"][i]["ce_loss"])
        # 第一不匹配字节定义（全是字节 token）
        raw = bytes(g["raw_bytes"])
        if raw == exp:
            assert x["first_mismatch_byte_index"] is None
        else:
            m = min(len(raw), len(exp))
            want = next((i for i in range(m) if raw[i] != exp[i]), m)
            assert x["first_mismatch_byte_index"] == want
        # greedy 原始 bytes 与解码字段一致
        assert g["raw_hex"] == raw.hex()
        assert g["decoded_text"] == raw.decode("utf-8", errors="replace")
        valid = True
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            valid = False
        assert g["utf8_valid"] is valid
        assert g["contains_replacement"] is ("\ufffd" in g["decoded_text"])


def test_classification_examples_and_multi_label():
    r, _ = load()
    rows = r["rows"]
    # seed13 original step600 F2: 3作日；不是严格前缀，但为缺中间字节的子序列，且与 N2 同串
    x = row(rows, "original", 13, 600, "F2", "heldout2")
    assert x["greedy"]["decoded_text"] == "3作日"
    assert x["greedy"]["raw_hex"] == "33e4bd9ce697a5"
    assert x["first_mismatch_byte_index"] == 2
    assert "CROSS_FACT_COLLISION" in x["classification"]["labels"]
    assert "TRUNCATED_ANSWER" not in x["classification"]["labels"]  # 不是严格字节前缀
    assert x["classification"]["strict_prefix"] is False
    assert x["classification"]["subsequence_partial"] is True
    assert "N2" in x["classification"]["same_greedy_other_facts_same_template"]
    assert x["greedy"]["eos_emitted"] is True
    # 均值低但逐位置在首个不匹配字节出现局部高 CE
    assert x["teacher_forced"]["mean_answer_loss_all_tokens"] < 0.2
    assert x["ce_at_first_mismatch_byte"] > 0.5
    assert x["teacher_forced"]["max_position_index"] == 2
    assert x["teacher_forced"]["max_position_loss"] > x["ce_at_first_mismatch_byte"] - 1e-6

    # N2 输出 3作日（与 F2 同串）；对自身期望答案 9点至18点 的首字节与 EOS loss 高
    y = row(rows, "original", 13, 600, "N2", "heldout0")
    assert y["greedy"]["decoded_text"] == "3作日"
    assert y["classification"]["same_greedy_other_facts_same_template"] == ["F2"]
    assert y["first_mismatch_byte_index"] == 0
    assert y["teacher_forced"]["per_position"][0]["ce_loss"] > 1.0
    assert y["teacher_forced"]["eos_loss"] > 1.0

    # seed29 step200 F2 输出 F4 的完整正确值 30天：WRONG_VALUE + CROSS_FACT_COLLISION 多标签
    z = row(rows, "original", 29, 200, "F2", "heldout0")
    assert z["greedy"]["decoded_text"] == "30天"
    assert "WRONG_VALUE" in z["classification"]["labels"]
    assert "CROSS_FACT_COLLISION" in z["classification"]["labels"]
    assert "F4" in z["classification"]["matching_expected_value_facts"]

    # 字节截断样本：raw bytes 为真实不完整 UTF-8；EOS 已输出，无特殊 token
    w = row(rows, "original", 7, 200, "F3", "heldout1")
    assert w["greedy"]["raw_hex"] == "35e5b9"
    assert w["greedy"]["utf8_valid"] is False
    assert w["greedy"]["eos_emitted"] is True
    assert w["greedy"]["special_non_eos_ids"] == []
    assert "BYTE_OR_DECODE_ERROR" in w["classification"]["labels"]


def test_train_rows_perfect_and_diagnostic_reports_have_required_fields():
    r, _ = load()
    rows = r["rows"]
    for x in rows:
        if x["split"] == "train":
            assert x["classification"]["exact_normalized"] is True
            assert x["teacher_forced"]["mean_answer_loss_all_tokens"] < 0.2
    # 每个 row 都含用户要求的字段
    for x in rows:
        for key in ("expected_text", "expected_utf8_bytes", "greedy", "teacher_forced", "first_mismatch_byte_index", "tf_bucket"):
            assert key in x
        for key in ("raw_bytes", "raw_hex", "decoded_text", "eos_emitted", "hit_max_new", "special_non_eos_ids"):
            assert key in x["greedy"]
        for key in ("mean_answer_loss_all_tokens", "mean_answer_loss_bytes_only", "eos_loss", "per_position", "prompt_loss_excluded"):
            assert key in x["teacher_forced"]
        for key in ("labels", "subsequence_partial", "strict_prefix", "matching_expected_value_facts",
                    "same_greedy_other_facts_same_template", "same_greedy_other_facts_any_template"):
            assert key in x["classification"]
    assert r["diagnostic_branches"]["flags"] == ["INSPECT_LATE_TRAINING_COMPETITION_PARAMETER_DRIFT", "RAW_BYTES_VS_DECODE_AUDIT"]
    assert r["late_change_breakdown"]["original"]["exact_lost"] == 4
    assert r["late_change_breakdown"]["permuted"]["exact_lost"] == 7
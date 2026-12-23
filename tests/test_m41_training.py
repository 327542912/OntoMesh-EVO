"""M4.1 CPU 蒸馏管线验收：分词/模型/打包/训练+续训/评估/模型版本晋级回滚。"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from training.data import PackedSplit, encode_example, item_texts, load_export
from training.eval import evaluate_export, load_checkpoint, normalize
from training.registry import ModelRegistry, evaluate_gate
from training.tiny_gpt import PRESETS, TinyGPT, TinyGPTConfig, count_parameters
from training.tokenizer import ByteTokenizer, EOS_ID, PAD_ID
from training.train import TrainConfig, run_train
from memory.database import Database, SCHEMA_VERSION

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "ontomesh-research_v0.2.0.json"


def test_byte_tokenizer_roundtrip_chinese_and_eos():
    tok = ByteTokenizer()
    assert tok.vocab_size == 259 and tok.pad_id == PAD_ID
    text = "三通道 OntoMesh：关系 CONTRADICTS"
    ids = tok.encode(text, add_eos=True)
    assert ids[-1] == EOS_ID and len(ids) == len(text.encode("utf-8")) + 1
    assert tok.decode(ids) == text
    assert tok.decode([65, EOS_ID, 66]) == "A"
    assert tok.decode([300, 255]) == "\ufffd"


def test_presets_parameter_counts():
    smoke = TinyGPT(PRESETS["smoke"])
    assert 100_000 < count_parameters(smoke) < 1_000_000
    cfg30 = PRESETS["30m"]
    m30 = TinyGPT(TinyGPTConfig(**cfg30.to_dict()))
    n30 = count_parameters(m30)
    assert 20_000_000 < n30 < 35_000_000
    del m30


def test_encode_example_masks_prompt_and_truncates():
    export = load_export(DATASET)
    item = export["splits"]["train"][0]
    tok = ByteTokenizer()
    ex = encode_example(item, tok, max_seq_len=4096)
    prompt, answer = item_texts(item)
    assert ex["labels"][:len(ex["prompt_ids"])] == [-100] * len(ex["prompt_ids"])
    assert ex["labels"][len(ex["prompt_ids"]):] == ex["answer_ids"]
    assert ex["answer_ids"][-1] == EOS_ID and not ex["truncated"]
    ex2 = encode_example(item, tok, max_seq_len=64)
    assert ex2["truncated"] and len(ex2["ids"]) <= 64 and len(ex2["ids"]) == len(ex2["labels"])
    assert ex2["answer_ids"][-1] == EOS_ID and any(l != -100 for l in ex2["labels"])


def test_packed_split_collate_shapes():
    export = load_export(DATASET)
    tok = ByteTokenizer()
    ds = PackedSplit(export["splits"]["train"][:2], tok, max_seq_len=512)
    batch = ds.collate([ds[0], ds[1]])
    T = max(len(ds.examples[0]["ids"]), len(ds.examples[1]["ids"]))
    assert batch["input_ids"].shape == (2, T - 1) and batch["labels"].shape == (2, T - 1)
    # padding 目标被忽略；至少有一个有效答案 token
    assert bool((batch["labels"] == -100).any()) and bool((batch["labels"] != -100).any())
    model = TinyGPT(PRESETS["smoke"])
    logits, loss = model(batch["input_ids"], batch["labels"])
    assert logits.shape == (2, T - 1, 259) and torch.isfinite(loss)


def test_train_checkpoint_resume_and_refuse_overwrite(tmp_path):
    out = tmp_path / "runs"
    m1 = run_train(dataset_path=DATASET, out_root=out, run_name="smoke_a", preset="smoke",
                   train_cfg=TrainConfig(steps=2, batch_size=2, eval_every=1, seed=7, max_seq_len_override=256))
    rd = out / "smoke_a"
    assert m1["status"] == "completed" and m1["steps_done"] == 2 and m1["n_params"] < 1_000_000
    assert (rd / "checkpoints" / "latest.pt").exists()
    assert (rd / "checkpoints" / "step_000001.pt").exists() and (rd / "checkpoints" / "step_000002.pt").exists()
    assert (rd / "train_log.jsonl").read_text(encoding="utf-8").count("\n") == 2
    assert torch.isfinite(torch.tensor(m1["final_loss"]))
    with pytest.raises(FileExistsError):
        run_train(dataset_path=DATASET, out_root=out, run_name="smoke_a", preset="smoke",
                  train_cfg=TrainConfig(steps=1, batch_size=2, max_seq_len_override=256))

    # 续训到 4 步：不新建目录、不从 0 重来
    m2 = run_train(dataset_path=DATASET, out_root=out, run_name="smoke_a", preset="smoke",
                   train_cfg=TrainConfig(steps=4, batch_size=2, eval_every=1, seed=7, max_seq_len_override=256),
                   resume_from=rd / "checkpoints" / "latest.pt")
    assert m2["steps_done"] == 4 and len(m2["resume_history"]) == 1
    assert (rd / "checkpoints" / "step_000004.pt").exists()
    assert (rd / "train_log.jsonl").read_text(encoding="utf-8").count("\n") == 4
    ckpt = torch.load(rd / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 4


def test_evaluate_export_on_smoke_checkpoint(tmp_path):
    out = tmp_path / "runs"
    run_train(dataset_path=DATASET, out_root=out, run_name="smoke_b", preset="smoke",
              train_cfg=TrainConfig(steps=1, batch_size=2, max_seq_len_override=256))
    model, tok, ckpt = load_checkpoint(out / "smoke_b" / "checkpoints" / "latest.pt")
    assert model.cfg.max_seq_len == 256 and ckpt["step"] == 1
    rep = evaluate_export(checkpoint=out / "smoke_b" / "checkpoints" / "latest.pt", dataset_path=DATASET,
                          max_new_tokens=4)
    assert rep["val"]["n"] == 5 and rep["test"]["n"] == 4
    for part in ("val", "test"):
        m = rep[part]["metrics"]
        assert 0.0 <= m["exact_match"] <= 1.0 and 0.0 <= m["non_empty_rate"] <= 1.0
        assert m["n"] == len(rep[part]["items"])
    assert "不作泛化能力结论" in rep["note"]
    assert normalize("  CONTRADICTS \n") == "contradicts"


def test_registry_gate_promote_rollback_and_events(tmp_path):
    db = Database(tmp_path / "reg.db")
    db.init_schema()
    assert db.schema_version() == SCHEMA_VERSION
    reg = ModelRegistry(db)
    policy = {"min_val_exact_match": 0.2, "min_test_exact_match": 0.2,
              "min_val_non_empty_rate": 1.0, "min_test_non_empty_rate": 1.0}
    ok, fails = evaluate_gate({"val_exact_match": 0.0, "test_exact_match": 0.0,
                               "val_non_empty_rate": 0.0, "test_non_empty_rate": 0.0}, policy)
    assert not ok and len(fails) == 4
    ok2, _ = evaluate_gate({"val_exact_match": 0.4, "test_exact_match": 0.5,
                            "val_non_empty_rate": 1.0, "test_non_empty_rate": 1.0}, policy)
    assert ok2

    reg.register(model_id="m_a", name="smoke A", role="STUDENT", path="/tmp/a.pt", base_model="none")
    with pytest.raises(ValueError):
        reg.register(model_id="m_a", name="dup", role="STUDENT")
    with pytest.raises(ValueError):
        reg.register(model_id="m_bad", name="bad", role="UNKNOWN")
    # 未评估不能晋级
    with pytest.raises(ValueError):
        reg.promote("m_a")
    # 评估指标差 → 门禁拒绝；regression 未通过也不允许
    ev_holdout_bad = reg.record_evaluation("m_a", "m41_holdout",
        {"val_exact_match": 0.0, "test_exact_match": 0.0, "val_non_empty_rate": 0.2, "test_non_empty_rate": 0.0})
    assert ev_holdout_bad["passed"] is False and len(ev_holdout_bad["reasons"]) == 4
    with pytest.raises(ValueError):
        reg.promote("m_a")
    good_holdout = {"val_exact_match": 0.4, "test_exact_match": 0.5,
                    "val_non_empty_rate": 1.0, "test_non_empty_rate": 1.0}
    assert reg.record_evaluation("m_a", "m41_holdout", good_holdout)["passed"] is True
    with pytest.raises(ValueError):
        reg.promote("m_a")  # 还缺 regression
    assert reg.record_evaluation("m_a", "m41_regression", {"passed": False})["passed"] is False
    with pytest.raises(ValueError):
        reg.promote("m_a")
    # 新的 passed regression 覆盖旧的失败（取最新）
    assert reg.record_evaluation("m_a", "m41_regression", {"passed": True})["passed"] is True
    a = reg.promote("m_a", note="first")
    assert a["status"] == "ACTIVE"

    reg.register(model_id="m_b", name="smoke B", role="STUDENT", path="/tmp/b.pt")
    reg.record_evaluation("m_b", "m41_holdout", good_holdout)
    reg.record_evaluation("m_b", "m41_regression", {"passed": True})
    b = reg.promote("m_b", note="better")
    assert b["status"] == "ACTIVE" and reg.get("m_a")["status"] == "ROLLED_BACK"
    assert len(reg.list_models(role="STUDENT", status="ACTIVE")) == 1

    # 回滚到 A：B 降级，A 恢复 ACTIVE
    a2 = reg.rollback("m_a", note="regression found")
    assert a2["status"] == "ACTIVE" and reg.get("m_b")["status"] == "ROLLED_BACK"
    with pytest.raises(ValueError):
        reg.rollback("m_a")  # 已 ACTIVE
    with pytest.raises(KeyError):
        reg.rollback("nope")

    # 审计事件
    ev_a = [e["event_type"] for e in reg.events("m_a")]
    assert ev_a == ["REGISTERED", "EVALUATED", "EVALUATED", "EVALUATED", "EVALUATED", "PROMOTED", "ROLLED_BACK", "ROLLED_BACK_TO"]
    # 训练 job 记录
    job = reg.record_job(job_id="job_1", model_version_id="m_a", config={"steps": 1}, status="SUCCEEDED",
                         metrics={"loss": 1.0})
    assert job["status"] == "SUCCEEDED"


def test_registry_refuses_non_student_roles(tmp_path):
    db = Database(tmp_path / "reg2.db"); db.init_schema()
    reg = ModelRegistry(db)
    reg.register(model_id="base_0", name="base", role="BASE")
    with pytest.raises(ValueError):
        reg.promote("base_0")


def test_m41_cli_train_eval_and_registry(tmp_path):
    out = tmp_path / "runs"
    cp = subprocess.run([sys.executable, "scripts/m41_train.py", "--out-root", str(out), "--run-name", "cli_run",
                         "--steps", "1", "--batch-size", "2", "--max-seq-len", "256"],
                        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert cp.returncode == 0, cp.stderr
    info = json.loads(cp.stdout)
    assert info["status"] == "completed" and info["steps_done"] == 1
    ckpt = out / "cli_run" / "checkpoints" / "latest.pt"
    ep = tmp_path / "eval.json"
    cp2 = subprocess.run([sys.executable, "scripts/m41_eval.py", "--checkpoint", str(ckpt),
                          "--out", str(ep), "--max-new-tokens", "4"],
                         cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert cp2.returncode == 0, cp2.stderr
    rep = json.loads(ep.read_text(encoding="utf-8"))
    assert rep["val"]["n"] == 5 and rep["test"]["n"] == 4

    db = tmp_path / "cli_reg.db"
    # 先用 registry 初始化 db
    Database(db).init_schema()
    def reg_cli(*args):
        return subprocess.run([sys.executable, "scripts/m41_registry.py", "--db", str(db), *args],
                              cwd=ROOT, capture_output=True, text=True, timeout=60)
    cp3 = reg_cli("register", "--model-id", "m_cli", "--name", "cli", "--role", "STUDENT", "--path", str(ckpt))
    assert cp3.returncode == 0, cp3.stderr
    cp4 = reg_cli("record-eval", "m_cli", "--report", str(ep))
    assert cp4.returncode == 0, cp4.stderr
    out4 = json.loads(cp4.stdout)
    assert out4["passed"] is False and out4["reasons"]
    cp5 = reg_cli("promote", "m_cli")
    assert cp5.returncode == 2  # 真实 smoke 评估不过门禁，拒绝晋级
    assert "门禁未通过" in cp5.stderr
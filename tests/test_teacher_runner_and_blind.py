"""B 阶段运行留档 + 盲评包：mock OpenAI 兼容服务端测试，不依赖真实 API。"""
from __future__ import annotations

import json
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from learning.blind_eval import (ANSWER_DIMS, SAMPLE_DIMS, build_blind_package, summarize_scores,
                                 validate_scoring_sheet)
from learning.teacher_runner import run_benchmark, verify_run

ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "data" / "benchmarks" / "ontomesh-teacher-benchmark-v0.1" / "ontomesh-teacher-benchmark-v0.1.questions.json"


class _Handler(BaseHTTPRequestHandler):
    calls: list[dict] = []
    fail_first: bool = True

    def log_message(self, *args):  # 静音
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(n).decode("utf-8"))
        type(self).calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "payload": payload})
        if type(self).fail_first and len(type(self).calls) == 1:
            body = b'{"error":"temporary"}'
            self.send_response(500); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        user = payload["messages"][-1]["content"]
        resp = {"id": "mock", "model": "mock-snapshot-0001",
                "choices": [{"message": {"role": "assistant", "content": "MOCK:" + user[:8]},
                             "finish_reason": "stop"}], "usage": {"total_tokens": 10}}
        body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


@pytest.fixture()
def mock_server():
    _Handler.calls = []
    _Handler.fail_first = True
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown(); srv.server_close()


def test_run_archives_raw_readonly_and_retries(mock_server, tmp_path):
    m = run_benchmark(run_id="r1", questions_path=Q, base_url=mock_server, model="mock-model", api_key="test-key",
                      out_root=tmp_path, teacher_id="t1", max_retries=1, timeout=5)
    run_dir = tmp_path / "r1"
    assert m["status"] == "completed" and m["counts"]["items"] == 24 and m["counts"]["ok"] == 24
    assert m["counts"]["error_attempts"] == 1          # 首次 500 被逐条留档后重试成功
    assert m["runtime"]["python"] and "reproducibility_note" in m["runtime"]   # 运行环境留档
    assert m["model_declared_version"]                          # 模型声明版本字段存在
    raw = run_dir / "raw_responses.jsonl"
    assert verify_run(run_dir) == []
    # 只读归档副本存在且与 raw 一致（chmod 0444 不是不可篡改保证）
    arch = run_dir / "raw_archive" / "raw_responses.jsonl"
    assert arch.exists() and arch.read_bytes() == raw.read_bytes()
    assert stat.S_IMODE(arch.stat().st_mode) == 0o444
    first_rec = json.loads(raw.read_text(encoding="utf-8").splitlines()[1])
    assert first_rec["response_model"] == "mock-snapshot-0001" and first_rec["finish_reason"] == "stop"
    assert stat.S_IMODE(raw.stat().st_mode) == 0o444   # 原始输出只读留档
    assert stat.S_IMODE((run_dir / "run_manifest.json").stat().st_mode) == 0o444
    lines = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 25 and lines[0]["status"] == "error" and lines[0]["http_status"] == 500
    # 请求条件固定：同样的 messages 原样取自冻结题面、温度 0、无答案泄漏、key 只在 header
    assert _Handler.calls[0]["path"] == "/v1/chat/completions"
    assert _Handler.calls[0]["auth"] == "Bearer test-key"
    assert all(c["payload"]["temperature"] == 0.0 and c["payload"]["max_tokens"] == 1024 for c in _Handler.calls)
    assert "expected_answer" not in raw.read_text(encoding="utf-8")
    assert "test-key" not in (run_dir / "run_manifest.json").read_text(encoding="utf-8")
    assert "test-key" not in raw.read_text(encoding="utf-8")   # 原始响应里不含 key
    # 不可覆盖
    with pytest.raises(FileExistsError):
        run_benchmark(run_id="r1", questions_path=Q, base_url=mock_server, model="mock-model", api_key="test-key",
                      out_root=tmp_path, teacher_id="t1", max_retries=0, timeout=5)
    # 篡改 raw 会被 verify 发现（即使归档副本还在）
    raw.chmod(0o644); raw.write_text(raw.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert any("sha256" in p for p in verify_run(run_dir))
    # 归档副本本身被改同样被发现
    raw.write_bytes(arch.read_bytes())
    assert verify_run(run_dir) == []
    arch.chmod(0o644); arch.write_text("tampered", encoding="utf-8")
    assert any("归档" in p or "sha256" in p for p in verify_run(run_dir))


def test_tampered_questions_rejected(mock_server, tmp_path):
    import shutil
    bdir = Q.parent
    fake = tmp_path / "bm"; shutil.copytree(bdir, fake)
    qp = fake / Q.name
    qp.write_text(qp.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError):
        run_benchmark(run_id="bad", questions_path=qp, base_url=mock_server, model="m", api_key="k",
                      out_root=tmp_path / "runs", max_retries=0, timeout=5)
    assert not (tmp_path / "runs" / "bad").exists()


def test_blind_package_hides_identity_and_scores_two_sets(mock_server, tmp_path):
    for rid, tid in (("r1", "teacher-alpha"), ("r2", "teacher-beta")):
        run_benchmark(run_id=rid, questions_path=Q, base_url=mock_server, model="mock-" + rid, api_key="k",
                      out_root=tmp_path / "runs", teacher_id=tid, max_retries=2, timeout=5)
    pkg = tmp_path / "pkg"
    res = build_blind_package([tmp_path / "runs" / "r1", tmp_path / "runs" / "r2"], Q, pkg, seed=7)
    assert res["items"] == 48 and res["missing"] == []
    bundle = json.loads((pkg / "blind_bundle.json").read_text(encoding="utf-8"))
    text = (pkg / "blind_bundle.json").read_text(encoding="utf-8")
    assert "teacher-alpha" not in text and "teacher-beta" not in text and "r1" not in text and "r2" not in text
    assert len({e["blind_id"] for e in bundle["items"]}) == 48
    assert stat.S_IMODE((pkg / "blind_map.PRIVATE.json").stat().st_mode) == 0o600
    sheet = json.loads((pkg / "scoring_sheet.json").read_text(encoding="utf-8"))
    assert len(validate_scoring_sheet(sheet, bundle)) == 48 * (len(ANSWER_DIMS) + len(SAMPLE_DIMS))
    assert all(e.get("source_group_id") not in (None, "unknown") for e in bundle["items"])
    # 完整打分：两套分分别记录；B3=0 的题必须记 failure_reason 并判不可用
    bad_bid = bundle["items"][0]["blind_id"]
    for bid, sc in sheet["items"].items():
        for d in ANSWER_DIMS:
            sc["answer_capability"][d] = 2
        for d in SAMPLE_DIMS:
            sc["sample_quality"][d] = 2 if bid != bad_bid else 0
    sheet["items"][bad_bid]["cannot_use_as_training_sample"] = True
    sheet["items"][bad_bid]["failure_reason"] = ["FABRICATED_EVIDENCE"]
    sheet["items"][bad_bid]["identity_leak_suspected"] = True
    assert validate_scoring_sheet(sheet, bundle) == []
    # 失败模式被统计
    sheet["items"][bad_bid]["failure_reason"] = ["FABRICATED_EVIDENCE", "SCOPE_OVER_GENERALIZATION"]
    blind_map = json.loads((pkg / "blind_map.PRIVATE.json").read_text(encoding="utf-8"))
    rep = summarize_scores(sheet, bundle, blind_map)
    assert set(rep["by_teacher"]) == {"teacher-alpha", "teacher-beta"}
    assert sum(len(a["b3_zero"]) for a in rep["by_teacher"].values()) == 1
    for agg in rep["by_teacher"].values():
        assert agg["items"] == 24
        assert set(agg["answer_mean_out_of_2"]) == set(ANSWER_DIMS)
        assert "total" not in agg and "overall" not in agg     # 不合成总分
        assert agg["group_macro_mean_out_of_2"]["groups"] == 13
        assert set(agg["group_macro_mean_out_of_2"]["answer_capability"]) == set(ANSWER_DIMS)
        assert agg["within_group_consistency"]["groups_multi_item"] > 0
        assert set(agg["per_type"]) == {"relation_id", "fact_qa", "hypothesis_judge", "experiment_analysis", "correction"}
        assert len(agg["per_group"]) == 13
    assert sum(agg["failure_reason_counts"].get("FABRICATED_EVIDENCE", 0) for agg in rep["by_teacher"].values()) == 1
    assert sum(agg["failure_reason_counts"].get("SCOPE_OVER_GENERALIZATION", 0) for agg in rep["by_teacher"].values()) == 1
    assert sum(agg["identity_leak_suspected"] for agg in rep["by_teacher"].values()) == 1

    with pytest.raises(FileExistsError):
        build_blind_package([tmp_path / "runs" / "r1"], Q, pkg, seed=7)
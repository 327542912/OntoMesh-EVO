"""B 阶段本地部署准备验收测试：LocalTeacherAdapter + teacher_runner 集成（无 GPU/无权重/无 API Key）。"""
import http.server
import json
import os
import socket
import threading
import time
from pathlib import Path

import pytest

from learning.teacher_adapter import LocalTeacherAdapter, TeacherAdapter, _check_local_url
from learning.teacher_runner import load_frozen_questions, run_benchmark

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data" / "benchmarks" / "ontomesh-teacher-benchmark-v0.1" / "ontomesh-teacher-benchmark-v0.1.questions.json"


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        mode = getattr(self.server, "mode", "ok")
        if mode == "sleep":
            time.sleep(0.8)
        if mode == "error":
            payload = {"error": "boom"}
            raw = json.dumps(payload).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        reply = {"id": "chatcmpl-local-test", "model": "deepseek-r1-distill-qwen-7b-local",
                 "choices": [{"index": 0, "finish_reason": "stop",
                              "message": {"role": "assistant", "content": '{"claims": []}'}}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        raw = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):
        return


@pytest.fixture
def mock_server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.mode = "ok"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _adapter_for(srv, **kw):
    return LocalTeacherAdapter(model_path="/models/DeepSeek-R1-Distill-Qwen-7B", revision="abc1234",
                               backend="vllm", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                               served_model_name="deepseek-r1-distill-qwen-7b-local", **kw)


def test_adapter_is_teacher_adapter_subclass(mock_server):
    a = _adapter_for(mock_server)
    assert isinstance(a, TeacherAdapter)
    assert a.adapter_id == "local_teacher"


def test_adapter_rejects_public_url():
    for bad in ("https://api.deepseek.com/v1", "http://api.deepseek.com/v1", "https://8.8.8.8/v1", "ftp://127.0.0.1/v1"):
        with pytest.raises(ValueError):
            LocalTeacherAdapter(model_path="/m", base_url=bad)
    with pytest.raises(ValueError):
        _check_local_url("http://10.0.0.5:8000/v1", allow_private_network=False)


def test_adapter_allows_private_network_only_when_explicit():
    a = LocalTeacherAdapter(model_path="/m", base_url="http://10.0.0.5:8000/v1", allow_private_network=True)
    assert a.identity()["allow_private_network"] is True


def test_adapter_requires_model_path():
    with pytest.raises(ValueError):
        LocalTeacherAdapter(model_path="", base_url="http://127.0.0.1:8000/v1")


def test_identity_records_model_path_revision_backend(mock_server):
    a = _adapter_for(mock_server)
    ident = a.identity()
    assert ident["model_path"] == "/models/DeepSeek-R1-Distill-Qwen-7B"
    assert ident["revision"] == "abc1234"
    assert ident["backend"] == "vllm"
    assert ident["api_key_required"] is False
    assert "api_key" not in json.dumps(ident).lower().replace("api_key_required", "")


def test_adapter_call_success_metadata(mock_server):
    a = _adapter_for(mock_server)
    res = a.call([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=16, top_p=0.95, seed=7, timeout=5)
    assert res["http_status"] == 200 and res["error"] is None
    assert res["parsed"]["model"] == "deepseek-r1-distill-qwen-7b-local"
    assert res["parsed"]["choices"][0]["finish_reason"] == "stop"
    assert res["latency_ms"] >= 0
    assert "raw_body" in res and "chatcmpl-local-test" in res["raw_body"]


def test_adapter_http_error_recorded_not_raised(mock_server):
    mock_server.mode = "error"
    res = _adapter_for(mock_server).call([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=16, timeout=5)
    assert res["http_status"] == 500 and res["error"] and "HTTPError 500" in res["error"]
    assert res["parsed"]["error"] == "boom"


def test_adapter_timeout_recorded_not_raised(mock_server):
    mock_server.mode = "sleep"
    t0 = time.perf_counter()
    res = _adapter_for(mock_server).call([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=16, timeout=0.15)
    assert time.perf_counter() - t0 < 0.7
    assert res["http_status"] is None and res["raw_body"] == ""
    assert res["error"] and ("timed out" in res["error"].lower() or "timeout" in res["error"].lower())


def test_adapter_connection_refused_recorded_not_raised():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    a = LocalTeacherAdapter(model_path="/m", base_url=f"http://127.0.0.1:{port}/v1")
    res = a.call([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=8, timeout=2)
    assert res["http_status"] is None and res["error"]


def test_adapter_does_not_read_api_key_env(monkeypatch, mock_server):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-should-never-be-used")
    seen = {}
    orig = _Handler.do_POST

    def spy(self):
        seen["auth"] = self.headers.get("Authorization")
        return orig(self)

    monkeypatch.setattr(_Handler, "do_POST", spy)
    _adapter_for(mock_server).call([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=8, timeout=5)
    assert seen["auth"] == "Bearer local-no-key"
    assert "sk-should-never-be-used" not in seen["auth"]


def test_runner_dry_run_with_adapter_no_side_effects(mock_server, tmp_path):
    a = _adapter_for(mock_server)
    before = sorted(p.name for p in tmp_path.iterdir())
    out = run_benchmark(run_id="dry-001", questions_path=QUESTIONS, out_root=tmp_path, adapter=a, dry_run=True)
    assert out["dry_run"] is True and out["network_called"] is False and out["weights_downloaded"] is False
    assert out["adapter"]["revision"] == "abc1234" and out["adapter"]["backend"] == "vllm"
    assert out["manifest_preview"]["api_key_source"].startswith("none")
    assert out["manifest_preview"]["adapter"]["model_path"] == "/models/DeepSeek-R1-Distill-Qwen-7B"
    assert sorted(p.name for p in tmp_path.iterdir()) == before  # 不创建运行目录、不写任何文件


def test_runner_with_adapter_end_to_end(mock_server, tmp_path):
    q, bm = load_frozen_questions(QUESTIONS)
    a = _adapter_for(mock_server)
    res = run_benchmark(run_id="local-e2e-001", questions_path=QUESTIONS, out_root=tmp_path, adapter=a,
                        teacher_id="local:DeepSeek-R1-Distill-Qwen-7B@abc1234", max_retries=1)
    rd = tmp_path / "local-e2e-001"
    m = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "completed" and m["finalized"] is True
    assert m["adapter"]["revision"] == "abc1234" and m["adapter"]["backend"] == "vllm"
    assert m["adapter"]["model_path"] == "/models/DeepSeek-R1-Distill-Qwen-7B"
    assert m["api_key_source"].startswith("none")
    assert m["model"] == "deepseek-r1-distill-qwen-7b-local"
    assert m["model_declared_version"] == "abc1234"
    assert m["teacher_id"] == "local:DeepSeek-R1-Distill-Qwen-7B@abc1234"
    lines = [json.loads(x) for x in (rd / "raw_responses.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == len(q["items"]) == 24
    assert all(r["status"] == "ok" for r in lines)
    assert all(r["response_model"] == "deepseek-r1-distill-qwen-7b-local" for r in lines)
    assert all(r["finish_reason"] == "stop" for r in lines)
    # 基准文件未被改动
    import hashlib
    assert m["questions"]["sha256"] == hashlib.sha256(QUESTIONS.read_bytes()).hexdigest()


def test_runner_with_adapter_failed_calls_archived(mock_server, tmp_path):
    mock_server.mode = "error"
    a = _adapter_for(mock_server)
    run_benchmark(run_id="local-e2e-err", questions_path=QUESTIONS, out_root=tmp_path, adapter=a,
                  max_retries=0, timeout=5)
    lines = [json.loads(x) for x in (tmp_path / "local-e2e-err" / "raw_responses.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == 24
    assert all(r["status"] == "error" and r["http_status"] == 500 and r["error"] for r in lines)
    m = json.loads((tmp_path / "local-e2e-err" / "run_manifest.json").read_text(encoding="utf-8"))
    assert m["status"] == "completed" and m["counts"]["ok"] == 0 and m["counts"]["error_attempts"] == 24


def test_runner_existing_dir_still_refused_with_adapter(mock_server, tmp_path):
    (tmp_path / "dup").mkdir()
    with pytest.raises(FileExistsError):
        run_benchmark(run_id="dup", questions_path=QUESTIONS, out_root=tmp_path, adapter=_adapter_for(mock_server))


def test_runner_requires_fields_without_adapter(tmp_path):
    with pytest.raises(ValueError):
        run_benchmark(run_id="x", questions_path=QUESTIONS, out_root=tmp_path, model="m")
"""M8.6 本地服务安全壳：只回环、Bearer 认证、字段/大小限制、未准入启动拒绝。"""
from __future__ import annotations
import http.client, json, socket
from types import SimpleNamespace
import pytest
from deployment.local_service import LocalAPIServer, LocalServiceError


class FakeRuntime:
    def __init__(self):
        self.calls = []
    def chat(self, query, *, session_id=None, request_key=None):
        self.calls.append((query, session_id, request_key))
        return SimpleNamespace(answer="ok:" + query, status="ANSWERABLE", session_id=session_id or "sess_x",
                               turn_persisted=True, model_id="fixed", refusal_reason="")


def _req(port, method, path, body=None, token=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    headers = {}
    if token: headers["Authorization"] = "Bearer " + token
    data = None
    if body is not None:
        data = json.dumps(body).encode(); headers["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=headers)
    r = c.getresponse(); raw = r.read(); c.close()
    return r.status, json.loads(raw)


def test_local_service_requires_loopback_and_strong_token():
    rt = FakeRuntime()
    with pytest.raises(LocalServiceError, match="回环"):
        LocalAPIServer(rt, token="x"*32, host="0.0.0.0")
    with pytest.raises(LocalServiceError, match="token"):
        LocalAPIServer(rt, token="short", host="127.0.0.1")


def test_local_service_auth_and_field_limits():
    rt = FakeRuntime(); token = "t" * 40
    srv = LocalAPIServer(rt, token=token, host="127.0.0.1", port=0)
    host, port = srv.start_background()
    try:
        assert _req(port, "GET", "/health")[0] == 200
        st, body = _req(port, "POST", "/v1/chat", {"query": "你好"})
        assert st == 401 and body["error"] == "UNAUTHORIZED"
        st, body = _req(port, "POST", "/v1/chat", {"query": "你好", "model": "step32"}, token=token)
        assert st == 400 and body["error"] == "FIELD_FORBIDDEN"
        st, body = _req(port, "POST", "/v1/chat", {"query": "你好", "session_id": "s1", "request_key": "req_12345678"}, token=token)
        assert st == 200 and body["answer"] == "ok:你好" and body["turn_persisted"] is True
        assert rt.calls == [("你好", "s1", "req_12345678")]
        st, body = _req(port, "POST", "/v1/chat", {"query": "x"*8001}, token=token)
        assert st == 400 and body["error"] == "INVALID_QUERY"
    finally:
        srv.shutdown()

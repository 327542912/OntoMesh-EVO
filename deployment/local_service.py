"""M8.6 本地单用户服务壳：仅回环监听、Bearer 认证、请求大小/字段限制、无模型只 503。

不替代 M8.2 准入：只有 DeploymentRuntime 成功 start() 后才能注入；默认绑定 127.0.0.1。
"""
from __future__ import annotations

import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_BODY = 64 * 1024
MAX_QUERY_CHARS = 8000
MAX_SESSION_CHARS = 128


class LocalServiceError(RuntimeError):
    pass


def _loopback(host: str) -> bool:
    return host in ("127.0.0.1", "::1", "localhost")


class LocalAPIServer:
    def __init__(self, runtime: Any, *, token: str, host: str = "127.0.0.1", port: int = 8765):
        if not _loopback(host):
            raise LocalServiceError("本地服务只允许绑定回环地址（禁止对外暴露）")
        if not isinstance(token, str) or len(token) < 32:
            raise LocalServiceError("API token 必须至少 32 字符")
        if runtime is None:
            raise LocalServiceError("缺少已启动的 DeploymentRuntime")
        self.runtime = runtime
        self.token = token
        self.host = host
        self.port = port
        self._httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    def _make_handler(self):
        runtime = self.runtime
        token = self.token

        class Handler(BaseHTTPRequestHandler):
            server_version = "OntoMeshLocal/1"
            sys_version = ""

            def log_message(self, fmt, *args):  # 不把 token/正文写入访问日志
                return

            def _send(self, code: int, obj: dict[str, Any]):
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(raw)

            def _authorized(self) -> bool:
                auth = self.headers.get("Authorization", "")
                if not auth.startswith("Bearer "):
                    return False
                return hmac.compare_digest(auth[7:].strip(), token)

            def do_GET(self):
                if self.path == "/health":
                    self._send(200, {"status": "ok", "service": "ontomesh-local", "model_ready": True})
                    return
                self._send(404, {"error": "NOT_FOUND"})

            def do_POST(self):
                if self.path != "/v1/chat":
                    self._send(404, {"error": "NOT_FOUND"}); return
                if not self._authorized():
                    self._send(401, {"error": "UNAUTHORIZED"}); return
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send(400, {"error": "INVALID_CONTENT_LENGTH"}); return
                if n < 0 or n > MAX_BODY:
                    self._send(413, {"error": "PAYLOAD_TOO_LARGE"}); return
                try:
                    body = json.loads(self.rfile.read(n).decode("utf-8"))
                except Exception:
                    self._send(400, {"error": "INVALID_JSON"}); return
                if not isinstance(body, dict):
                    self._send(400, {"error": "INVALID_BODY"}); return
                # 禁止客户端指定 model / adapter / owner，避免绕过固定基线与身份边界
                for forbidden in ("model", "model_id", "adapter", "adapter_id", "owner_id"):
                    if forbidden in body:
                        self._send(400, {"error": "FIELD_FORBIDDEN", "field": forbidden}); return
                query = body.get("query")
                if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
                    self._send(400, {"error": "INVALID_QUERY"}); return
                session_id = body.get("session_id")
                if session_id is not None and (not isinstance(session_id, str) or len(session_id) > MAX_SESSION_CHARS):
                    self._send(400, {"error": "INVALID_SESSION_ID"}); return
                request_key = body.get("request_key")
                if request_key is not None and (not isinstance(request_key, str) or len(request_key) > 128):
                    self._send(400, {"error": "INVALID_REQUEST_KEY"}); return
                try:
                    res = runtime.chat(query, session_id=session_id, request_key=request_key)
                except Exception:
                    self._send(500, {"error": "RUNTIME_ERROR"})
                    return
                self._send(200, {
                    "answer": getattr(res, "answer", getattr(res, "text", "")),
                    "decision": str(getattr(res, "status", "")),
                    "session_id": getattr(res, "session_id", session_id),
                    "turn_persisted": bool(getattr(res, "turn_persisted", False)),
                    "model_id": getattr(res, "model_id", ""),
                    "refusal_reason": getattr(res, "refusal_reason", ""),
                })

        return Handler

    @property
    def address(self) -> tuple[str, int]:
        h, p = self._httpd.server_address[:2]
        return str(h), int(p)

    def start_background(self) -> tuple[str, int]:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.address

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

"""D3-B 契约测试：AssistantRuntime 历史注入与失败不持久化（B4/B5/B6）。"""
from __future__ import annotations

import inspect

import pytest

from tests.d3_b_helpers import (
    attr, contract_api, count_rows, create_session, init_v10_db, make_answer,
    new_store, session_id,
)


class FakeReadPort:
    def __init__(self, api, decision=None):
        self.api = api
        self.decision = decision
        self.calls = []

    def lookup(self, request):
        self.calls.append(request)
        decision = self.decision or self.api.AnswerDecision.ANSWERABLE
        return _make_query_result(self.api, request.query, decision)


class FakeAdapter:
    adapter_id = "adapter-a"
    model_id = "evo-fake"
    role = "STUDENT"
    is_remote = False
    _loaded = True

    def __init__(self, api, fail=False):
        self.api = api
        self.fail = fail
        self.calls = []

    @property
    def is_loaded(self):
        return self._loaded

    def load(self): self._loaded = True
    def unload(self): self._loaded = False

    def generate(self, messages, max_new_tokens=256, temperature=0.7, **kwargs):
        self.calls.append([dict(m) for m in messages])
        if self.fail:
            raise RuntimeError("model generate failed")
        return self.api.GenerationResult(text="模型回答", model_id=self.model_id, latency_ms=1.0, meta={})


def _make_query_result(api, query, decision):
    from cognitive.memory_port import MemoryQueryResult
    return MemoryQueryResult(query=query, decision=decision, reason="test", evidence_complete=True)


def make_runtime(api, path, sid, adapter, port, read_only=False):
    store, db = new_store(api, path)
    sig = inspect.signature(api.AssistantRuntime.__init__)
    kwargs = {}
    if "session_store" in sig.parameters:
        kwargs["session_store"] = store
    if "session_id" in sig.parameters:
        kwargs["session_id"] = sid
    if "read_port" in sig.parameters:
        kwargs["read_port"] = port
    if "read_only" in sig.parameters:
        kwargs["read_only"] = read_only
    if not {"session_store", "session_id"} <= set(kwargs):
        pytest.fail("D3-B runtime contract requires AssistantRuntime(session_store=..., session_id=...)")
    return api.AssistantRuntime(adapter=adapter, **kwargs), store


def _setup(tmp_path):
    api = contract_api()
    path = init_v10_db(tmp_path)
    store, _ = new_store(api, path)
    sid = session_id(create_session(store))
    port = FakeReadPort(api)
    adapter = FakeAdapter(api)
    runtime, store = make_runtime(api, path, sid, adapter, port)
    return api, path, runtime, store, sid, adapter, port


def test_b4_model_failure_does_not_persist(tmp_path):
    api, path, runtime, store, sid, adapter, port = _setup(tmp_path)
    adapter.fail = True
    before = count_rows(path)
    try:
        runtime.answer("会失败的问题", request_key="req-rt-fail01")
    except Exception:
        pass
    assert count_rows(path)["assistant_turns"] == before["assistant_turns"]
    assert count_rows(path)["knowledge_events"] == before["knowledge_events"]
    assert store.get_session(sid, "user:alice").last_turn_index == 0


def test_b5_runtime_injects_history_as_completed_pairs_only(tmp_path):
    api, path, runtime, store, sid, adapter, port = _setup(tmp_path)
    r1 = runtime.answer("第一问", request_key="req-rt-0001")
    assert attr(r1, "turn_persisted") is True
    assert len(adapter.calls) == 1
    non_system0 = [m for m in adapter.calls[0] if m["role"] != "system"]
    assert len(non_system0) == 1 and "第一问" in non_system0[0]["content"]
    r2 = runtime.answer("第二问", request_key="req-rt-0002")
    assert attr(r2, "turn_persisted") is True
    assert len(adapter.calls) == 2
    msgs = adapter.calls[1]
    contents = [(m["role"], m["content"]) for m in msgs]
    assert any("第一问" in c for _, c in contents)
    assert any("模型回答" in c for _, c in contents)
    # 第二问只作为当前问题，不应出现在历史段
    non_system = [m for m in msgs if m["role"] != "system"]
    assert non_system[-1]["role"] == "user" and "第二问" in non_system[-1]["content"]
    assert sum("第一问" in m["content"] for m in non_system) == 1
    assert store.get_session(sid, "user:alice").last_turn_index == 2


def test_b6_refusal_does_not_call_model_and_not_persisted(tmp_path):
    api = contract_api()
    path = init_v10_db(tmp_path)
    store, _ = new_store(api, path)
    sid = session_id(create_session(store))
    port = FakeReadPort(api, decision=api.AnswerDecision.NOT_FOUND)
    adapter = FakeAdapter(api)
    runtime, store = make_runtime(api, path, sid, adapter, port)
    before = count_rows(path)
    result = runtime.answer("没有依据的问题", request_key="req-rt-nf0001")
    assert len(adapter.calls) == 0
    assert getattr(result, "turn_persisted", False) is True
    assert count_rows(path)["assistant_turns"] == before["assistant_turns"] + 1


def test_b7_readonly_refusal_no_write(tmp_path):
    api = contract_api()
    path = init_v10_db(tmp_path)
    store, _ = new_store(api, path)
    sid = session_id(create_session(store))
    port = FakeReadPort(api, decision=api.AnswerDecision.NOT_FOUND)
    adapter = FakeAdapter(api)
    runtime, _ = make_runtime(api, path, sid, adapter, port, read_only=True)
    before = count_rows(path)
    runtime.answer("只读问题", request_key="req-rt-ro0001")
    assert count_rows(path) == before
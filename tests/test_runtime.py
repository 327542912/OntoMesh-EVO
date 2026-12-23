import time

import pytest

from assistant.runtime import AssistantRuntime, tokenize
from assistant.tools import PermissionRequired, ToolRisk
from cognitive.memory_port import AnswerDecision
from model.adapter import EchoAdapter, HuggingFaceAdapter, LlamaCppAdapter, OntoMeshAdapter, make_adapter


def test_echo_adapter_roundtrip():
    a = make_adapter("echo")
    assert not a.is_loaded
    a.load()
    assert a.is_loaded and a.describe()["role"] == "STUB"
    r = a.generate([{"role": "system", "content": "s"}, {"role": "user", "content": "你好"}])
    assert r.text == "[echo:echo-stub] 你好" and r.latency_ms >= 0
    a.unload()
    assert not a.is_loaded


def test_registry_and_errors():
    with pytest.raises(ValueError):
        make_adapter("unknown")
    with pytest.raises(ValueError):
        make_adapter("hf", "")
    hf = HuggingFaceAdapter("/no/such/model")
    with pytest.raises(RuntimeError):
        hf.generate([{"role": "user", "content": "x"}])   # 未 load
    with pytest.raises(NotImplementedError):
        OntoMeshAdapter("ckpt").load()                     # M5 才实现
    assert LlamaCppAdapter("x.gguf").describe()["adapter_id"] == "llamacpp"


def test_retrieve_only_admitted_nodes(mem, ev):
    a = mem.nodes.create_node(node_type="FACT", title="苹果是蔷薇科水果", content="苹果属于水果",
                              confidence=0.9, evidence_ids=[ev.id])
    b = mem.nodes.create_node(node_type="FACT", title="苹果公司发布新品", content="苹果公司发布了新手机",
                              confidence=0.3, evidence_ids=[ev.id])          # 低置信 → CANDIDATE
    c = mem.nodes.create_node(node_type="FACT", title="苹果已废弃条目", content="苹果旧说法",
                              confidence=0.9, evidence_ids=[ev.id])
    mem.nodes.deprecate(c.id, "过时")
    rt = AssistantRuntime(mem, EchoAdapter())
    result = rt.retrieve("苹果 水果")
    assert result.decision == AnswerDecision.ANSWERABLE
    assert [h.node_id for h in result.hits] == [a.id]   # CANDIDATE / DEPRECATED 不进当前事实
    assert result.hits[0].score > 0


def test_tokenize_chinese_bigrams_and_ascii():
    toks = tokenize("OntoMesh 的 v14-A val 5.9543 是什么")
    assert {"ontomesh", "val", "5.9543", "v14-a", "v14"} <= toks
    assert "么是" not in toks and "什么" not in toks   # 停用双字组不参与检索


def test_answer_builds_context_and_logs(mem, ev):
    n = mem.nodes.create_node(node_type="EXPERIMENT", title="v11 结果", content="v11 bits/char 5.851",
                              confidence=0.9, evidence_ids=[ev.id])
    rt = AssistantRuntime(mem, EchoAdapter())
    res = rt.answer("v11 的 bits 是多少")
    assert "v11" in res.text
    assert res.decision == AnswerDecision.ANSWERABLE and res.status == "ANSWERABLE"
    assert res.answer == res.text and res.refusal_reason == ""
    assert [h.node_id for h in res.used_hits] == [n.id]
    assert res.versions[n.id] == 1
    assert [e.evidence_id for e in res.citations] == [ev.id]
    assert [h.node.id for h in res.used_nodes] == [n.id]
    sys_msg = res.messages[0]["content"]
    user_msg = res.messages[-1]["content"]
    # 系统指令与记忆分离：system 不含检索内容，记忆作为数据块放进 user 轮
    assert n.id not in sys_msg and "5.851" not in sys_msg
    assert "<memory_data>" in user_msg and n.id in user_msg and "5.851" in user_msg
    assert user_msg.endswith("用户问题：v11 的 bits 是多少")
    assert res.messages[-1]["role"] == "user"
    # 第二轮带上历史
    rt.answer("再说一次")
    assert len(rt.history) == 4 and any(m["role"] == "assistant" for m in rt.build_messages("v11")[0])
    assert any(e.event_type == "ASSISTANT_ANSWER" for e in mem.repo.list_events())


def test_tool_permission_gate(mem, ev):
    n = mem.nodes.create_node(node_type="FACT", title="临时事实", content="内容", confidence=0.9, evidence_ids=[ev.id])
    rt = AssistantRuntime(mem, EchoAdapter())
    assert rt.tools.invoke("search_memory", query="临时")[0]["id"] == n.id
    with pytest.raises(PermissionRequired):
        rt.tools.invoke("deprecate_node", node_id=n.id, reason="测试")
    assert mem.repo.get_node(n.id).status == "VALIDATED"
    tok = rt.tools.issue_approval("deprecate_node", node_id=n.id, reason="测试")
    with pytest.raises(PermissionRequired):     # 换参数 → 令牌失效
        rt.tools.invoke("deprecate_node", approval_token=tok, node_id=n.id, reason="换个理由")
    rt.tools.invoke("deprecate_node", approval_token=tok, node_id=n.id, reason="测试")
    assert mem.repo.get_node(n.id).status == "DEPRECATED"
    assert rt.tools.audit_log[-1]["tool"] == "deprecate_node"
    with pytest.raises(KeyError):
        rt.tools.invoke("rm_rf")


def test_propose_fact_creates_pending_proposal_only(mem):
    rt = AssistantRuntime(mem, EchoAdapter())
    before_nodes = len(mem.repo.find_nodes())
    bad = rt.propose_fact("无来源事实", "模型自己编的", [])
    assert bad["status"] == "PROPOSED" and bad["persisted"] is True
    assert bad["applied"] is False and bad["node_id"] is None
    assert bad["validation"]["passed"] is False
    assert mem.repo.get_proposal(bad["proposal_id"])["status"] == "PENDING"
    ev_id = rt.record_user_statement("我偏好用深色主题")
    good = rt.propose_fact("用户偏好", "偏好深色主题", [ev_id], confidence=0.8, node_type="PREFERENCE")
    assert good["status"] == "PROPOSED" and good["persisted"] is True
    assert good["applied"] is False and good["node_status"] is None
    assert good["validation"]["passed"] is True
    assert mem.repo.get_proposal(good["proposal_id"])["status"] == "PENDING"
    assert len(mem.repo.find_nodes()) == before_nodes
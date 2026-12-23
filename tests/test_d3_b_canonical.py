"""D3-B 契约测试：canonical_json_v1 固定向量与跨模块哈希一致性（B-R3）。"""
from __future__ import annotations

import hashlib

import pytest

from tests.d3_b_helpers import contract_api, make_identity, request_hash

VECTORS = {
    "V1": (
        {"b": 1, "a": "中文", "nested": {"z": True, "y": None}, "arr": [3, 2, 1]},
        "7b2261223a22e4b8ade69687222c22617272223a5b332c322c315d2c2262223a312c226e6573746564223a7b2279223a6e756c6c2c227a223a747275657d7d",
        "cfa24369c9dd61838c338a12d35357302df31980ec8b2bad337f532ce95de222",
    ),
    "V2": (
        {"text": "A/B\n\t\u0000😀", "empty": ""},
        "7b22656d707479223a22222c2274657874223a22412f425c6e5c745c7530303030f09f9880227d",
        "dea12071c2be4e2204cdeca4eb5094d413260bc0ac24e83c29b4f0b24f5ff2ac",
    ),
    "V3": (
        {"projection_version": "history-projection/1", "turns": []},
        "7b2270726f6a656374696f6e5f76657273696f6e223a22686973746f72792d70726f6a656374696f6e2f31222c227475726e73223a5b5d7d",
        "69f1565b30685403acd09b4a791ecc1fd34535913298dada6ec0ff6fe7b31cfc",
    ),
    "V4": (
        {
            "projection_version": "history-projection/1",
            "turns": [
                {"turn_id": "turn_000000000001", "turn_index": 1, "content_hash": "sha256:" + "1" * 64},
                {"turn_id": "turn_000000000002", "turn_index": 2, "content_hash": "sha256:" + "2" * 64},
            ],
        },
        "7b2270726f6a656374696f6e5f76657273696f6e223a22686973746f72792d70726f6a656374696f6e2f31222c227475726e73223a5b7b22636f6e74656e745f68617368223a227368613235363a31313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131313131222c227475726e5f6964223a227475726e5f303030303030303030303031222c227475726e5f696e646578223a317d2c7b22636f6e74656e745f68617368223a227368613235363a32323232323232323232323232323232323232323232323232323232323232323232323232323232323232323232323232323232323232323232323232323232222c227475726e5f6964223a227475726e5f303030303030303030303032222c227475726e5f696e646578223a327d5d7d",
        "30f519307df2b981621b737263564e11fdbbb1e3043ae5a877187d15d4daf817",
    ),
}

V7_INPUT = {
    "hash_version": "turn-request/2", "session_id": "sess_001", "owner_id": "user:alice",
    "query": "请回答", "readonly": False, "history_turns": 2,
    "runtime_contract_version": "b-runtime/1", "decision_policy_version": "answer-decision/1",
    "model_id": "evo-0.5b", "model_revision": "rev-001", "adapter_id": "adapter-a",
    "generation_config_version": "gen-v1", "system_prompt_version": "sys-v1",
    "retrieval_policy_version": "ret-v1",
    "history_projection_hash": "sha256:30f519307df2b981621b737263564e11fdbbb1e3043ae5a877187d15d4daf817",
}
V7_HEX = "7b22616461707465725f6964223a22616461707465722d61222c226465636973696f6e5f706f6c6963795f76657273696f6e223a22616e737765722d6465636973696f6e2f31222c2267656e65726174696f6e5f636f6e6669675f76657273696f6e223a2267656e2d7631222c22686173685f76657273696f6e223a227475726e2d726571756573742f32222c22686973746f72795f70726f6a656374696f6e5f68617368223a227368613235363a33306635313933303764663262393831363231623733373236333536346531316664626262316533303433616535613837373138376431356434646166383137222c22686973746f72795f7475726e73223a322c226d6f64656c5f6964223a2265766f2d302e3562222c226d6f64656c5f7265766973696f6e223a227265762d303031222c226f776e65725f6964223a22757365723a616c696365222c227175657279223a22e8afb7e59b9ee7ad94222c22726561646f6e6c79223a66616c73652c2272657472696576616c5f706f6c6963795f76657273696f6e223a227265742d7631222c2272756e74696d655f636f6e74726163745f76657273696f6e223a22622d72756e74696d652f31222c2273657373696f6e5f6964223a22736573735f303031222c2273797374656d5f70726f6d70745f76657273696f6e223a227379732d7631227d"
V7_SHA = "c40ce6f860c5696b922ac53e69f3e3e84df80c3724e90a829004b03ec4fdf9cf"

V8_INPUT = {
    "hash_version": "turn-content/1", "session_id": "sess_001", "owner_id": "user:alice",
    "turn_id": "turn_000000000001", "turn_index": 1, "request_key": "req-0001",
    "request_hash": "sha256:" + V7_SHA, "user_text": "请回答",
    "assistant_text": "答案：A/B 中文 😀", "decision": "ANSWERABLE", "refusal_reason": "",
    "model_id": "evo-0.5b", "adapter_id": "adapter-a", "readonly": False,
    "used_node_ids": ["n1", "n2"], "evidence_ids": ["e1"], "conflict_ids": [],
    "version_map": {"n1": 1, "n2": 2}, "created_at": "2026-12-23T12:00:00.123000Z",
}
V8_HEX = "7b22616461707465725f6964223a22616461707465722d61222c22617373697374616e745f74657874223a22e7ad94e6a188efbc9a412f4220e4b8ade6968720f09f9880222c22636f6e666c6963745f696473223a5b5d2c22637265617465645f6174223a22323032362d31322d32335431323a30303a30302e3132333030305a222c226465636973696f6e223a22414e5357455241424c45222c2265766964656e63655f696473223a5b226531225d2c22686173685f76657273696f6e223a227475726e2d636f6e74656e742f31222c226d6f64656c5f6964223a2265766f2d302e3562222c226f776e65725f6964223a22757365723a616c696365222c22726561646f6e6c79223a66616c73652c227265667573616c5f726561736f6e223a22222c22726571756573745f68617368223a227368613235363a63343063653666383630633536393662393232616335336536396633653365383464663830633337323465393061383239303034623033656334666466396366222c22726571756573745f6b6579223a227265712d30303031222c2273657373696f6e5f6964223a22736573735f303031222c227475726e5f6964223a227475726e5f303030303030303030303031222c227475726e5f696e646578223a312c22757365645f6e6f64655f696473223a5b226e31222c226e32225d2c22757365725f74657874223a22e8afb7e59b9ee7ad94222c2276657273696f6e5f6d6170223a7b226e31223a312c226e32223a327d7d"
V8_SHA = "d77fbe7eee8ed7ac6544ec05730988c0eb01cf689ef7bdfe0ad75b8027fad603"


@pytest.mark.parametrize("vid", sorted(VECTORS))
def test_canonical_fixed_vectors(vid):
    api = contract_api()
    value, expected_hex, expected_sha = VECTORS[vid]
    raw = api.canonical.canonical_json_v1(value)
    assert raw == bytes.fromhex(expected_hex)
    assert hashlib.sha256(raw).hexdigest() == expected_sha


def test_canonical_v7_v8_fixed_vectors():
    api = contract_api()
    raw7 = api.canonical.canonical_json_v1(V7_INPUT)
    assert raw7 == bytes.fromhex(V7_HEX)
    assert hashlib.sha256(raw7).hexdigest() == V7_SHA
    raw8 = api.canonical.canonical_json_v1(V8_INPUT)
    assert raw8 == bytes.fromhex(V8_HEX)
    assert hashlib.sha256(raw8).hexdigest() == V8_SHA


def test_canonical_rejects_duplicate_keys_floats_surrogates_and_non_string_keys():
    api = contract_api()
    parse = api.canonical.parse_json_strict_v1
    bad_texts = [
        '{"a":1,"a":2}',
        '{"n":1.0}', '{"n":-0.0}', '{"n":1e2}',
        '{"n":NaN}', '{"n":Infinity}',
        '{"a":1} trailing',
    ]
    for text in bad_texts:
        with pytest.raises(Exception):
            parse(text)
    for value in ({1: "a"}, {"a": object()}, {"n": float("nan")}, {"n": float("inf")}, {"s": "\ud800"}):
        with pytest.raises(Exception):
            api.canonical.canonical_json_v1(value)


def test_utc_timestamp_normalization_contract():
    api = contract_api()
    normalizer = getattr(api.canonical, "normalize_utc_timestamp", None) or getattr(api.session_request, "normalize_utc_timestamp", None)
    assert normalizer is not None, "contract requires UTC timestamp normalizer"
    assert normalizer("2026-12-23T20:00:00.123+08:00") == "2026-12-23T12:00:00.123000Z"
    for bad in ("2026-12-23T12:00:00", "2026-12-23T12:00:60Z", "2026-02-30T12:00:00Z"):
        with pytest.raises(Exception):
            normalizer(bad)


def test_cross_module_hash_consistency():
    api = contract_api()
    sr = api.session_request
    turns = [
        {"turn_id": "turn_000000000001", "turn_index": 1, "content_hash": "sha256:" + "1" * 64},
        {"turn_id": "turn_000000000002", "turn_index": 2, "content_hash": "sha256:" + "2" * 64},
    ]
    project_fn = getattr(sr, "compute_history_projection_hash", None) or getattr(sr, "history_projection_hash", None)
    assert project_fn is not None
    assert project_fn(turns) == "sha256:30f519307df2b981621b737263564e11fdbbb1e3043ae5a877187d15d4daf817"
    identity = make_identity(api, session_id="sess_001", turns=tuple(turns))
    assert request_hash(api, identity) == "sha256:" + V7_SHA
    hash_fn = getattr(sr, "compute_turn_content_hash", None)
    assert hash_fn is not None
    assert hash_fn(V8_INPUT) == "sha256:" + V8_SHA
    mutated = dict(V8_INPUT, assistant_text="另一回答")
    assert hash_fn(mutated) != "sha256:" + V8_SHA
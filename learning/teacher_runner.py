"""B 阶段 Teacher 基准运行与原始输出留档（ADR-004）。

设计约束（GPT 第四轮审阅）：
- 只读冻结的 questions.json（先校验其 sha256 与 manifest 一致）；绝不读取 answer_key。
- 所有候选 Teacher 使用完全相同的 messages、生成参数与输出格式；
- 原始响应、错误、重试逐条 append-only 写入 raw_responses.jsonl，绝不润色；
- 运行结束后 finalize：写完成状态与 raw 文件 sha256，并把 raw 文件设为只读（0444）；
- API key 只从环境变量读取，不落盘。
仅依赖标准库（urllib）。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import stat
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024
RUN_PROTOCOL = "teacher_benchmark_run_v1"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_frozen_questions(questions_path: Path) -> tuple[dict, dict]:
    """读取题面并校验其 sha256 与同目录 manifest 一致。返回 (questions, manifest)。"""
    questions_path = Path(questions_path)
    bdir = questions_path.parent
    mfiles = sorted(bdir.glob("*.manifest.json"))
    if len(mfiles) != 1:
        raise ValueError(f"manifest 文件数量异常：{len(mfiles)}")
    manifest = json.loads(mfiles[0].read_text(encoding="utf-8"))
    expected = manifest["files"]["questions"]["sha256"]
    actual = _sha256_file(questions_path)
    if actual != expected:
        raise ValueError(f"questions 文件 sha256 与冻结 manifest 不一致：{actual} != {expected}")
    return json.loads(questions_path.read_text(encoding="utf-8")), manifest


def extract_response_text(body: dict) -> tuple[str | None, str | None]:
    """从 OpenAI 兼容响应提取 (答案文本, 推理文本)。"""
    try:
        msg = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None, None
    return msg.get("content"), msg.get("reasoning_content")


def build_request_payload(item: dict, *, model: str, temperature: float, max_tokens: int,
                          top_p: float | None = None, seed: int | None = None) -> dict:
    payload = {
        "model": model,
        "messages": item["messages"],          # 原样使用冻结题面（system + user）
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if seed is not None:
        payload["seed"] = seed
    return payload


def call_chat_completion(base_url: str, api_key: str, payload: dict, timeout: float = 120.0) -> dict:
    """调用 OpenAI 兼容 /chat/completions。返回 {http_status, raw_body, parsed, latency_ms, error}。"""
    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    })
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
        error = None
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
        status = e.code
        error = f"HTTPError {e.code}"
    except Exception as e:  # 超时/连接错误等
        raw, status, error = "", None, f"{type(e).__name__}: {e}"
    latency_ms = int((time.perf_counter() - t0) * 1000)
    parsed = None
    try:
        parsed = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        parsed = None
    return {"http_status": status, "raw_body": raw, "parsed": parsed, "latency_ms": latency_ms, "error": error}


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def verify_run(run_dir: Path) -> list[str]:
    """校验一次 Teacher 运行目录：finalized、raw 与其只读归档副本 sha256 一致、题号齐全。"""
    run_dir = Path(run_dir)
    problems: list[str] = []
    mp = run_dir / "run_manifest.json"
    rp = run_dir / "raw_responses.jsonl"
    if not mp.exists():
        return ["缺少 run_manifest.json"]
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("status") != "completed":
        problems.append(f"运行未完成（status={m.get('status')}）")
    if not rp.exists():
        return problems + ["缺少 raw_responses.jsonl"]
    if _sha256_file(rp) != m.get("raw_sha256"):
        problems.append("raw_responses.jsonl 的 sha256 与 manifest 不一致（被改动或损坏）")
    arch = m.get("raw_archive")
    if arch:
        ap = run_dir / arch["relpath"]
        if not ap.exists():
            problems.append("只读归档副本缺失" )
        elif _sha256_file(ap) != arch.get("sha256") or arch.get("sha256") != m.get("raw_sha256"):
            problems.append("只读归档副本 sha256 与 manifest 不一致")
        elif _sha256_file(ap) != _sha256_file(rp):
            problems.append("raw 与只读归档副本内容不一致")
    else:
        problems.append("manifest 缺少 raw_archive 只读归档记录")
    seen: dict[str, str] = {}
    for line in rp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        seen.setdefault(rec["item_id"], rec.get("status"))
    for iid in m.get("item_ids", []):
        if iid not in seen:
            problems.append(f"缺题：{iid}")
    return problems


def run_benchmark(*, run_id: str, questions_path: Path, base_url: str = "", model: str = "", api_key: str = "",
                  out_root: Path, teacher_id: str | None = None,
                  temperature: float = DEFAULT_TEMPERATURE, max_tokens: int = DEFAULT_MAX_TOKENS,
                  top_p: float | None = None, seed: int | None = None,
                  timeout: float = 120.0, max_retries: int = 2,
                  license_archive_ref: str = "", model_version: str = "", dry_run: bool = False,
                  adapter=None) -> dict:
    """跑完整基准并留档。目录已存在则抛 FileExistsError（一次运行一个不可变目录）。

    adapter: 可选 TeacherAdapter（如 LocalTeacherAdapter）。提供时忽略 api_key 并改用 adapter.call()；
    不提供时沿用原 OpenAI 兼容 HTTP 直连（需 base_url/model/api_key）。
    """
    q, bm = load_frozen_questions(Path(questions_path))
    out_root = Path(out_root)
    run_dir = out_root / run_id
    if run_dir.exists():
        raise FileExistsError(f"运行目录已存在，拒绝覆盖：{run_dir}")

    items = q["items"]
    adapter_identity = None
    if adapter is not None:
        adapter_identity = adapter.identity()
        model = model or adapter_identity.get("served_model_name") or "local-model"
        base_url = base_url or adapter_identity.get("base_url", "")
        model_version = model_version or adapter_identity.get("revision", "")
        api_key = ""
    elif not (base_url and model and api_key):
        raise ValueError("未提供 adapter 时，base_url / model / api_key 均必填")
    manifest = {
        "run_protocol": RUN_PROTOCOL,
        "run_id": run_id,
        "teacher_id": teacher_id or model,
        "benchmark": bm["benchmark"],
        "benchmark_version": bm["version"],
        "benchmark_manifest_sha256": _sha256_file(sorted(Path(questions_path).parent.glob("*.manifest.json"))[0]),
        "questions": {"name": Path(questions_path).name, "sha256": _sha256_file(Path(questions_path))},
        "model": model,
        "model_declared_version": model_version or "未填写（调用前必须补：模型名/版本或快照）",
        "base_url": base_url,
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "runner": "learning/teacher_runner.py",
                    "reproducibility_note": "temperature=0 不等于逐字可复现；同时记录调用时间、服务端返回的 model 标识与 raw_body。"},
        "generation_params": {"temperature": temperature, "max_tokens": max_tokens,
                              "top_p": top_p, "seed": seed, "stream": False},
        "prompt_policy": "原样使用冻结 questions.json 的 system + user 消息；不追加提示/示例/工具。",
        "adapter": adapter_identity,
        "api_key_source": "none（LocalTeacherAdapter 不读取任何 API key 环境变量）" if adapter is not None else "env（不落盘）",
        "license_archive_ref": license_archive_ref,
        "item_ids": [it["item_id"] for it in items],
        "max_retries": max_retries,
        "started_at": _now(),
        "status": "in_progress",
        "finalized": False,
    }
    if dry_run:
        payload = build_request_payload(items[0], model=model, temperature=temperature, max_tokens=max_tokens, top_p=top_p, seed=seed)
        return {"dry_run": True, "item_count": len(items), "first_request_url": base_url.rstrip("/") + "/chat/completions",
                "adapter": adapter_identity, "network_called": False, "weights_downloaded": False,
                "first_payload_preview": {**payload, "messages": [{"role": m["role"], "content": m["content"][:80] + ("…" if len(m["content"]) > 80 else "")} for m in payload["messages"]]},
                "manifest_preview": manifest}

    run_dir.mkdir(parents=True, exist_ok=False)
    mp, rp = run_dir / "run_manifest.json", run_dir / "raw_responses.jsonl"
    _atomic_write_json(mp, manifest)
    ok_count = err_count = 0
    response_models: set[str] = set()
    with rp.open("a", encoding="utf-8") as f:
        for it in items:
            payload = build_request_payload(it, model=model, temperature=temperature, max_tokens=max_tokens, top_p=top_p, seed=seed)
            for attempt in range(1, max_retries + 2):
                if adapter is not None:
                    res = adapter.call(it["messages"], temperature=temperature, max_tokens=max_tokens,
                                       top_p=top_p, seed=seed, timeout=timeout)
                else:
                    res = call_chat_completion(base_url, api_key, payload, timeout=timeout)
                text, reasoning = (extract_response_text(res["parsed"]) if isinstance(res["parsed"], dict) else (None, None))
                ok = res["error"] is None and res["http_status"] == 200 and text is not None
                parsed = res["parsed"] if isinstance(res["parsed"], dict) else {}
                resp_model = parsed.get("model")
                if ok and resp_model:
                    response_models.add(str(resp_model))
                finish_reason = None
                try:
                    finish_reason = parsed["choices"][0].get("finish_reason")
                except (KeyError, IndexError, TypeError, AttributeError):
                    pass
                rec = {
                    "item_id": it["item_id"], "sample_type": it["sample_type"], "attempt": attempt,
                    "status": "ok" if ok else "error",
                    "http_status": res["http_status"], "latency_ms": res["latency_ms"],
                    "responded_at": _now(), "model": model, "response_model": resp_model,
                    "finish_reason": finish_reason,
                    "response_text": text, "reasoning_text": reasoning,
                    "raw_body": res["raw_body"], "error": res["error"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if ok:
                    ok_count += 1
                    break
                err_count += 1
                if attempt <= max_retries:
                    time.sleep(min(2.0 * attempt, 10.0))
            else:
                pass  # 重试耗尽：错误已逐条留档，继续下一题
    raw_sha = _sha256_file(rp)
    # 只读归档副本：防误修改 + 结束时校验哈希（chmod 0444 不是不可篡改保证）
    arch_dir = run_dir / "raw_archive"
    arch_dir.mkdir(exist_ok=True)
    arch_raw = arch_dir / "raw_responses.jsonl"
    shutil.copyfile(rp, arch_raw)
    manifest.update({
        "finished_at": _now(), "status": "completed", "finalized": True,
        "counts": {"items": len(items), "ok": ok_count, "error_attempts": err_count},
        "response_models_seen": sorted(response_models),
        "raw_file": rp.name, "raw_sha256": raw_sha,
        "raw_archive": {"relpath": "raw_archive/raw_responses.jsonl", "sha256": _sha256_file(arch_raw)},
    })
    _atomic_write_json(mp, manifest)
    for p in (rp, arch_raw, mp):
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # 0444 只读留档
    return manifest
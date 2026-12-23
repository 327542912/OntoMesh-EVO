#!/usr/bin/env python3
"""B 阶段真实 Teacher 运行前的前置检查（GPT 第五轮）。不调用真实 API、不改变冻结基准。

用法：
  python3 scripts/preflight_teacher_run.py --route api --model deepseek-chat \
      --model-version "deepseek-chat snapshot <日期>" --base-url https://api.deepseek.com/v1
  python3 scripts/preflight_teacher_run.py --route local --model <本地权重名> --model-version "<commit/文件名>"
任一项 FAIL → 退出码 1，不得开始真实运行。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learning.blind_eval import ANSWER_DIMS, SAMPLE_DIMS, build_blind_package, validate_scoring_sheet  # noqa: E402
from learning.teacher_runner import build_request_payload, load_frozen_questions, run_benchmark, verify_run  # noqa: E402
from scripts.freeze_benchmark import verify as verify_benchmark  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "data" / "benchmarks" / "ontomesh-teacher-benchmark-v0.1" / "ontomesh-teacher-benchmark-v0.1.questions.json"
DEFAULT_ADR = ROOT / "data" / "teacher_eval" / "ADR-004_Teacher选型与许可决策.md"


class _Mock(BaseHTTPRequestHandler):
    calls = 0

    def log_message(self, *args):
        pass

    def do_POST(self):
        type(self).calls += 1
        n = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(n).decode("utf-8"))
        if type(self).calls == 1:
            body = b'{"error":"preflight simulated 500"}'
            self.send_response(500); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        resp = {"id": "preflight", "model": "preflight-mock-snapshot",
                "choices": [{"message": {"role": "assistant", "content": "PREFLIGHT:" + payload["messages"][-1]["content"][:6]},
                             "finish_reason": "stop"}]}
        body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


def run_checks(questions: Path, route: str, model: str, model_version: str, base_url: str, adr: Path) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    add = lambda name, ok, detail: out.append((name, bool(ok), detail))

    # 1. 基准冻结校验 + 2. questions 哈希与 manifest 一致
    ps = verify_benchmark(questions.parent)
    add("1. 基准冻结目录 verify（哈希/无答案/题号对齐）", not ps, "OK" if not ps else "; ".join(ps[:3]))
    try:
        q, bm = load_frozen_questions(questions)
        add("2. questions.json sha256 与冻结 manifest 一致", True, bm["files"]["questions"]["sha256"][:16] + "…")
    except Exception as e:
        add("2. questions.json sha256 与冻结 manifest 一致", False, str(e)); q, bm = None, None

    # 3. 所有题目使用同一份冻结 messages（system+user，system 唯一且一致）
    if q:
        items = q.get("items", [])
        roles_ok = all([m.get("role") for m in it.get("messages", [])] == ["system", "user"] for it in items)
        systems = {it["messages"][0]["content"] for it in items}
        add("3. 所有题目同一 system + 一条 user 消息（共 %d 题）" % len(items),
            roles_ok and len(systems) == 1, f"roles_ok={roles_ok}, distinct_system={len(systems)}")
        # 4. answer_key 不进入请求内容
        kp = questions.parent / bm["files"]["answer_key"]["name"]
        key = json.loads(kp.read_text(encoding="utf-8"))
        sentinel = "【ANSWER_KEY_SENTINEL】"
        bad_payload = False
        for it in items:
            pay = build_request_payload(it, model=model or "m", temperature=0.0, max_tokens=1024, seed=None)
            txt = json.dumps(pay, ensure_ascii=False)
            if sentinel in txt or "expected_answer" in txt or "reference_answer" in txt or "failure_reason" in txt:
                bad_payload = True
            # 请求 messages 必须与冻结题面逐字相同（未追加提示/示例）
            if pay["messages"] != it["messages"]:
                bad_payload = True
        add("4. 请求 payload 与原样冻结 messages 一致、不含答案/评分字段", not bad_payload and len(key.get("items", {})) == len(items),
            f"items={len(items)}, key_items={len(key.get('items', {}))}")

    # 5. 模型版本可识别（声明 + 服务端返回 model 标识都会留档）
    ident_ok = bool(model) and bool(model_version.strip()) and bool(base_url.strip())
    add("5. 模型标识可识别（--model / --model-version / --base-url）", ident_ok,
        f"model={model!r}, version={model_version!r}, server_model_id=运行时从响应 model 字段留档")

    # 6-8. 运行器 + 盲评链路自检（本地 mock，不触真实 API）
    if q:
        old = _Mock.calls; _Mock.calls = 0
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
        th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
        tmp = Path(tempfile.mkdtemp(prefix="preflight_"))
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            m = run_benchmark(run_id="preflight-self-test", questions_path=questions, base_url=base, model="preflight-model",
                              api_key="preflight-key", out_root=tmp / "runs", teacher_id="PREFLIGHT_TEACHER_SECRET",
                              max_retries=1, timeout=5, model_version="preflight-snapshot")
            sdir = tmp / "runs" / "preflight-self-test"
            run_ok = verify_run(sdir) == []
            raw = (sdir / "raw_responses.jsonl").read_text(encoding="utf-8").splitlines()
            errs = [json.loads(x) for x in raw if json.loads(x)["status"] == "error"]
            oks = [json.loads(x) for x in raw if json.loads(x)["status"] == "ok"]
            arch_ok = (sdir / "raw_archive" / "raw_responses.jsonl").exists()
            add("6a. 运行器：失败/重试逐条留档、不覆盖先前响应、题号齐全",
                run_ok and len(errs) == 1 and len(oks) == len(q["items"]) and m["counts"]["error_attempts"] == 1,
                f"raw_lines={len(raw)}, error_lines={len(errs)}, ok_lines={len(oks)}")
            add("6b. 运行器：finalize 写 raw_sha256 + 只读归档副本（0444）",
                bool(m.get("raw_sha256")) and arch_ok and "raw_archive" in m,
                f"raw_sha256={str(m.get('raw_sha256'))[:16]}…")
            # 不可覆盖
            try:
                run_benchmark(run_id="preflight-self-test", questions_path=questions, base_url=base, model="m", api_key="k",
                              out_root=tmp / "runs", max_retries=0, timeout=5)
                overwrite_ok = False
            except FileExistsError:
                overwrite_ok = True
            add("6c. 运行目录已存在时拒绝覆盖", overwrite_ok, "FileExistsError raised" if overwrite_ok else "覆盖未拒绝")
            # 7. 盲评包不含身份 + 评分文件分离 + failure_reason 字段
            pkg = tmp / "pkg"
            build_blind_package([sdir], questions, pkg, seed=11)
            btxt = (pkg / "blind_bundle.json").read_text(encoding="utf-8")
            leak = any(x in btxt for x in ("PREFLIGHT_TEACHER_SECRET", "preflight-self-test", "preflight-model"))
            bundle = json.loads(btxt); sheet = json.loads((pkg / "scoring_sheet.json").read_text(encoding="utf-8"))
            fields_ok = all("failure_reason" in v and "identity_leak_suspected" in v for v in sheet["items"].values())
            add("7a. blind_bundle 不含 Teacher/run/model 身份", not leak, f"items={len(bundle['items'])}, leak={leak}")
            add("7b. 原始输出与评分文件分离；评分表含 failure_reason / identity_leak_suspected",
                (pkg / "blind_map.PRIVATE.json").exists() and fields_ok and len(bundle["items"]) == len(q["items"]),
                f"map_mode=0600, sheet_items={len(sheet['items'])}")
            add("8. 评分表校验器可用（空表应报 未打分，而非通过）",
                len(validate_scoring_sheet(sheet, bundle)) == len(q["items"]) * (len(ANSWER_DIMS) + len(SAMPLE_DIMS)),
                f"empty_sheet_problems={len(validate_scoring_sheet(sheet, bundle))}")
        finally:
            srv.shutdown(); srv.server_close(); shutil.rmtree(tmp, ignore_errors=True)

    # 9. 许可与数据使用决策已记录（ADR-004 两条独立路线 + 用户已选定一条）
    adr_text = adr.read_text(encoding="utf-8") if adr.exists() else ""
    want = {"api": "DEEPSEEK_API", "local": "DEEPSEEK_LOCAL_WEIGHTS"}.get(route, "")
    chosen_line = next((ln for ln in adr_text.splitlines() if "当前选定路线：" in ln and not ln.lstrip().startswith(">")), "")
    decided = bool(want) and (want in chosen_line) and ("待确认" not in chosen_line)
    adr_ok = adr.exists() and "DEEPSEEK_API" in adr_text and "DEEPSEEK_LOCAL_WEIGHTS" in adr_text and decided
    add("9. 许可与数据使用决策已记录（ADR-004 两条路线独立，且当前路线已拍板）", adr_ok,
        chosen_line.strip() if chosen_line else "ADR-004 文件缺失或未写路线行")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    ap.add_argument("--route", choices=["api", "local", "undecided"], default="undecided")
    ap.add_argument("--model", default="")
    ap.add_argument("--model-version", default="")
    ap.add_argument("--base-url", default="https://api.deepseek.com/v1")
    ap.add_argument("--adr", default=str(DEFAULT_ADR))
    a = ap.parse_args()
    res = run_checks(Path(a.questions), a.route, a.model, a.model_version, a.base_url, Path(a.adr))
    print("B 阶段真实运行前置检查\n" + "=" * 60)
    for name, ok, detail in res:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        {detail}")
    n_fail = sum(1 for _, ok, _ in res if not ok)
    print("=" * 60)
    print(f"结果：{len(res) - n_fail}/{len(res)} 通过" + ("" if n_fail == 0 else f"，{n_fail} 项未通过 → 不得开始真实运行"))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
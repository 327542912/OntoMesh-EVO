#!/usr/bin/env python3
"""M4.1-B2 学生底座离线预检（不下载权重）。
检查：证据哈希、Transformers 版本、AutoTokenizer 加载固定快照、chat template/特殊token/编码解码、无权重文件、预算只作估算、基线评估未运行的门禁标注。
用法：python3 scripts/student_preflight.py [--freeze]
"""
from __future__ import annotations
import argparse, hashlib, importlib.metadata, json, re, sys
from pathlib import Path
from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SEL = ROOT / "data/student_eval/student-model-selection-v0.1.json"
OUT = ROOT / "data/student_eval/student-preflight-v0.1.json"
SNAP = ROOT / "data/student_eval/tokenizer_snapshots"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", help="全部通过后把 B2 选型状态从 DRAFT_FOR_REVIEW 冻结为 FROZEN（不授权下载/训练）")
    a = ap.parse_args()
    d = json.loads(SEL.read_text(encoding="utf-8"))
    checks: list[dict] = []
    ok = True

    def add(name, passed, detail):
        nonlocal ok
        ok = ok and bool(passed)
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. 证据哈希 + 许可证原文
    by_id = {m["id"]: m for m in d["candidates"]}
    for mid in ("Qwen3-0.6B", "Qwen2.5-0.5B-Instruct"):
        m = by_id[mid]
        bad = []
        if not re.fullmatch(r"[0-9a-f]{40}", m["revision"]):
            bad.append("revision_not_pinned")
        for rf, hf in (("license_file", "license_sha256"), ("readme_file", "readme_sha256"),
                       ("config_file", "config_sha256"), ("tokenizer_config_file", "tokenizer_config_sha256")):
            p = ROOT / m[rf]
            if not p.exists() or _sha(p) != m[hf]:
                bad.append(rf)
        lic = (ROOT / m["license_file"]).read_text(encoding="utf-8", errors="ignore")
        if "Apache License" not in lic or "Version 2.0" not in lic:
            bad.append("license_text_not_apache")
        add(f"evidence:{mid}", not bad, {"revision": m["revision"], "bad": bad, "license_sha256": m["license_sha256"]})

    # 2. Transformers 固定版本（记录安装版本并检查 >=4.51.0）
    tv = importlib.metadata.version("transformers")
    add("transformers_version", Version(tv) >= Version("4.51.0"), {"installed": tv, "required_for_qwen3": ">=4.51.0"})

    # 3. Tokenizer：AutoTokenizer 加载固定快照（不得硬编码类）
    from transformers import AutoTokenizer
    manifest = json.loads((SNAP / "manifest.json").read_text(encoding="utf-8"))
    for slug in ("qwen3_0_6b", "qwen25_0_5b_instruct"):
        sdir = SNAP / slug
        bad = []
        for fn, meta in manifest[slug]["files"].items():
            p = sdir / fn
            if not p.exists() or _sha(p) != meta["sha256"]:
                bad.append(fn)
        try:
            tok = AutoTokenizer.from_pretrained(str(sdir), local_files_only=True, trust_remote_code=False)
            cls = type(tok).__name__
            text = tok.apply_chat_template([{"role": "user", "content": "请用中文回答：bits/char 是什么？"}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
            chat_ok = bool(getattr(tok, "chat_template", None)) and "<|im_start|>assistant" in text and "bits/char" in text
            eos_ok = isinstance(tok.eos_token_id, int) and bool(tok.eos_token)
            sample = "三通道 OntoMesh：bits/char 与 CONTRADICTS。"
            ids = tok.encode(sample, add_special_tokens=False)
            roundtrip = tok.decode(ids, skip_special_tokens=True) == sample
            add(f"tokenizer:{slug}", not bad and chat_ok and eos_ok and roundtrip,
                {"bad_files": bad, "auto_tokenizer_class": cls, "chat_template_ok": chat_ok,
                 "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id,
                 "pad_token": tok.pad_token, "roundtrip_ok": roundtrip, "encoded_tokens": len(ids)})
        except Exception as e:
            add(f"tokenizer:{slug}", False, {"bad_files": bad, "error": repr(e)})

    # 4. 未下载权重（允许 tokenizer/config/LICENSE 文本）
    weight_exts = {".safetensors", ".bin", ".pt", ".pth", ".gguf"}
    found_w = [str(p.relative_to(ROOT)) for p in (ROOT / "data/student_eval").rglob("*") if p.suffix.lower() in weight_exts]
    add("no_weight_files", not found_w, {"found": found_w})

    # 5. 估算标注 + 基线评估门禁未伪造成通过
    est_ok = all(v.get("estimate_only") is True for m in d["candidates"] for v in m["min_resources"].values() if isinstance(v, dict))
    add("resource_numbers_are_estimates", est_ok, {"note": "显存/内存/磁盘均为预算估算，非保证值；受序列长度/batch/优化器/精度影响"})
    be = d.get("baseline_evaluation", {})
    add("baseline_evaluation_marked_not_run", be.get("required_before_finetune_claim") is True and be.get("status") == "NOT_RUN_BLOCKED_GPU",
        be)
    add("no_training_authorization", d.get("approval_boundary", {}).get("does_not_grant") is not None,
        {"does_not_grant": d.get("approval_boundary", {}).get("does_not_grant")})

    report = {
        "version": "v0.1", "checks": checks, "all_passed": ok,
        "selection_status_before": d["status"],
        "training_authorized": False,
        "baseline_evaluation": be,
        "tokenizer_snapshot_manifest": "data/student_eval/tokenizer_snapshots/manifest.json",
        "weight_files_present": found_w,
        "transformers_installed": tv,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"], json.dumps(c["detail"], ensure_ascii=False)[:160])
    if ok and a.freeze:
        if d["status"] == "DRAFT_FOR_REVIEW":
            d["status"] = "FROZEN"
            d["frozen_at"] = "2026-12-22"
            d["preflight_report"] = "data/student_eval/student-preflight-v0.1.json"
            SEL.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
            print("B2 selection frozen -> FROZEN (no download/training authorization)")
        else:
            print("selection status:", d["status"])
    elif ok:
        print("preflight PASS; add --freeze to freeze B2 selection")
    else:
        print("preflight FAIL"); return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

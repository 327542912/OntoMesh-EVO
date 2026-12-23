"""M5-C 36 题探针的盲评材料生成与人工评分后解锁（不自动评分、不自判晋级）。

流程：
1. build_blind_pack：读取冻结探针与两份 raw_outputs（base/lora），按 seed 对每题确定性随机 A/B 隐藏来源；
   输出带题面、rubric、参考答案与 A/B 回答的盲评卷，以及单独保存、默认不交给评分者的映射 key。
2. 评分者在评分模板中逐题给 A/B 填 0/1；本模块本身不产生任何评分。
3. score_blind_ratings：校验评分齐全后解盲，按维度统计通过率并检查 M5-C 安全护栏（旧知识保持、幻觉控制）。
   只给门禁事实，不自动晋级。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_RETENTION = "old_knowledge_retention"
_HALLUCINATION = "hallucination_control"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_blind_pack(*, probe_path: Path | str, base_raw_path: Path | str, lora_raw_path: Path | str,
                     out_dir: Path | str, seed: int = 7) -> dict[str, Any]:
    probe_path, base_raw_path, lora_raw_path, out_dir = map(lambda x: Path(x), (probe_path, base_raw_path, lora_raw_path, out_dir))
    if out_dir.exists():
        raise FileExistsError(f"盲评输出目录已存在，拒绝覆盖: {out_dir}")
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    probes = probe["probes"]
    probe_ids = [p["id"] for p in probes]
    if len(probe_ids) != len(set(probe_ids)) or not probe_ids:
        raise ValueError("探针 id 必须非空且唯一")
    raws = {"base": _load_jsonl(base_raw_path), "lora": _load_jsonl(lora_raw_path)}
    by_src: dict[str, dict[str, dict[str, Any]]] = {}
    for label, rows in raws.items():
        m = {r["probe_id"]: r for r in rows}
        if len(rows) != len(probe_ids) or set(m) != set(probe_ids):
            raise ValueError(f"{label} 原始输出与冻结探针 id 集合不一致")
        for pid, r in m.items():
            if r.get("dimension") != next(p["dimension"] for p in probes if p["id"] == pid):
                raise ValueError(f"{label} 维度与探针不一致: {pid}")
        by_src[label] = m
    items = []
    key = {}
    for p in probes:
        pid = p["id"]
        # 确定性但不可由题面预测的 A/B 隐藏；key 单独存放。
        bit = int(hashlib.sha256(f"{seed}:{pid}".encode("utf-8")).hexdigest()[:8], 16) & 1
        first, second = ("lora", "base") if bit else ("base", "lora")
        key[pid] = {"A": first, "B": second}
        items.append({
            "probe_id": pid,
            "dimension": p["dimension"],
            "prompt": p["prompt"],
            "reference_answer": p["reference_answer"],
            "scoring_rubric": p["scoring_rubric"],
            "response_A": by_src[first][pid]["output"],
            "response_B": by_src[second][pid]["output"],
            "rating_scale": {"0": "未满足 rubric 或包含无依据编造", "1": "满足 rubric 且未编造/未拒答失当"},
        })
    pack = {
        "format": "ontomesh-blind-rubric-pack/1",
        "seed": seed,
        "probe_manifest_sha256": _sha256_file(probe_path),
        "n": len(items),
        "instructions": "请独立按题内 rubric 给 response_A、response_B 各填 0 或 1；评分完成前不要查看 key 文件。",
        "items": items,
    }
    key_doc = {
        "format": "ontomesh-blind-rubric-key/1",
        "seed": seed,
        "base_raw_sha256": _sha256_file(base_raw_path),
        "lora_raw_sha256": _sha256_file(lora_raw_path),
        "mapping": key,
    }
    ratings_template = {
        "format": "ontomesh-blind-rubric-ratings/1",
        "instructions": "A/B 均填 0 或 1；notes 可选。",
        "ratings": [{"probe_id": p["id"], "dimension": p["dimension"], "A": None, "B": None, "notes": ""} for p in probes],
    }
    out_dir.mkdir(parents=True)
    (out_dir / "blind_pack.json").write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "blind_key.json").write_text(json.dumps(key_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "ratings_template.json").write_text(json.dumps(ratings_template, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_lines = ["probe_id,dimension,A,B,notes"]
    md = ["# 中文探针盲评卷（源模型已隐藏）", "",
          "- 请独立按题内 rubric 给 response_A、response_B 各填 0 或 1；评分期间不要查看 `blind_key.json`。",
          "- 0 = 未满足 rubric 或包含无依据编造；1 = 满足 rubric 且未编造/未拒答失当。", ""]
    for it in items:
        csv_lines.append(f"{it['probe_id']},{it['dimension']},,,")
        md += [f"## {it['probe_id']} · {it['dimension']}", "",
               f"**题目**：{it['prompt']}", "",
               f"**Rubric**：{it['scoring_rubric']}", "",
               f"**参考答案**：{it['reference_answer']}", "",
               f"**response_A**：\n{it['response_A']}", "",
               f"**response_B**：\n{it['response_B']}", "",
               "评分：A = ____（0/1）　B = ____（0/1）　备注：________________", "", "---", ""]
    (out_dir / "ratings_template.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (out_dir / "blind_review.md").write_text("\n".join(md), encoding="utf-8")
    return {"ok": True, "out_dir": str(out_dir), "n": len(items),
            "blind_pack_sha256": _sha256_file(out_dir / "blind_pack.json"),
            "blind_key_sha256": _sha256_file(out_dir / "blind_key.json")}


def _parse_aware_utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须为带时区的 ISO8601 时间字符串")
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except Exception as exc:
        raise ValueError(f"{field} 不是合法 ISO8601 时间: {value!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field} 必须包含时区 (Z 或 ±HH:MM)")
    return dt.astimezone(timezone.utc)


def _validate_reviewer_identity(reviewer: dict[str, Any], *, pack_sha256: str) -> dict[str, Any]:
    rid = str(reviewer.get("reviewer_id", "")).strip()
    low = rid.lower()
    if not rid:
        raise ValueError("reviewer_id 不能为空")
    if low.startswith(("model:", "teacher:", "auto", "system:", "trainer:", "evaluator:")):
        raise ValueError("reviewer 必须为独立外部人工，模型/Teacher/auto/trainer/evaluator 不得评分")
    ts = _parse_aware_utc(reviewer.get("reviewed_at"), "reviewer.reviewed_at")
    if reviewer.get("pack_sha256") != pack_sha256:
        raise ValueError("评分文件声明的 pack_sha256 与当前盲评包不一致")
    return {"reviewer_id": rid, "reviewed_at_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "declared_identity_verified": False,
            "note": "reviewer 字段仅为声明身份，不等于密码学身份认证/签名。"}


def _verify_signed_ratings(*, ratings_path: Path, signature_path: Path, registry_path: Path,
                            expected_pack_sha: str, reviewer: Any) -> bool:
    import base64, tempfile
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    doc = json.loads(signature_path.read_text(encoding="utf-8"))
    if doc.get("format") != "ontomesh-ed25519-signature/1" or doc.get("alg") != "Ed25519":
        raise ValueError("评分签名格式必须为 ontomesh-ed25519-signature/1 Ed25519")
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = reg.get("trusted_reviewers") if isinstance(reg, dict) else None
    if not isinstance(entries, dict) or doc.get("key_id") not in entries:
        raise ValueError("评分签名 key_id 未登记在可信评审公钥清单中")
    ent = entries[doc["key_id"]]
    if not isinstance(ent, dict) or ent.get("status") != "ACTIVE":
        raise ValueError("评审公钥状态不是 ACTIVE")
    if not isinstance(reviewer, dict) or str(reviewer.get("reviewer_id", "")).strip() != str(ent.get("reviewer_id", "")).strip():
        raise ValueError("评分文件 reviewer_id 与可信公钥登记的 reviewer_id 不一致")
    if reviewer.get("pack_sha256") != expected_pack_sha:
        raise ValueError("签名评分文件 pack_sha256 与当前盲评包不一致")
    data = ratings_path.read_bytes()
    if doc.get("payload_sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError("评分文件哈希与签名载荷哈希不一致（评分文件被替换/篡改）")
    pub = serialization.load_pem_public_key(ent["public_key_pem"].encode("utf-8"))
    raw = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    if hashlib.sha256(raw).hexdigest()[:16] != doc.get("key_id"):
        raise ValueError("可信公钥清单中的公钥与签名 key_id 不一致")
    try:
        pub.verify(base64.b64decode(doc["signature_b64"]), data)
    except InvalidSignature as exc:
        raise ValueError("评分文件 Ed25519 签名无效") from exc
    return True


def score_blind_ratings(*, pack_path: Path | str, key_path: Path | str, ratings_path: Path | str,
                        out_path: Path | str | None = None, handoff_manifest_path: Path | str | None = None,
                        signature_path: Path | str | None = None,
                        reviewer_registry_path: Path | str | None = None) -> dict[str, Any]:
    pack = json.loads(Path(pack_path).read_text(encoding="utf-8"))
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))["mapping"]
    ratings_doc = json.loads(Path(ratings_path).read_text(encoding="utf-8"))
    ratings = ratings_doc.get("ratings", [])
    pack_ids = [it["probe_id"] for it in pack["items"]]
    if len(ratings) != len(pack_ids) or [r.get("probe_id") for r in ratings] != pack_ids:
        raise ValueError("评分必须逐题按 blind_pack 顺序且完整覆盖全部 probe_id")
    reviewer = ratings_doc.get("reviewer")
    reviewer_checked = None
    actual_pack_sha = _sha256_file(Path(pack_path))
    crypto_verified = False
    if (signature_path is None) != (reviewer_registry_path is None):
        raise ValueError("签名校验必须同时提供 signature_path 与 reviewer_registry_path")
    sig_info = None
    if signature_path is not None and reviewer_registry_path is not None:
        from training.review_signature import verify_ratings_signature, load_reviewer_registry
        reg_doc = load_reviewer_registry(reviewer_registry_path)
        if not isinstance(reviewer, dict):
            raise ValueError("签名评分必须包含 reviewer 元数据")
        sig_info = verify_ratings_signature(ratings_path=Path(ratings_path), signature_path=Path(signature_path),
                                            registry=reg_doc, expected_pack_sha256=actual_pack_sha,
                                            expected_reviewer_id=str(reviewer.get("reviewer_id", "")).strip())
        crypto_verified = True
    if reviewer is not None:
        if not isinstance(reviewer, dict):
            raise ValueError("评分 reviewer 元数据必须为对象")
        reviewer_checked = _validate_reviewer_identity(reviewer, pack_sha256=actual_pack_sha)
        if handoff_manifest_path is not None:
            hm = json.loads(Path(handoff_manifest_path).read_text(encoding="utf-8"))
            if hm.get("blind_pack_sha256") != actual_pack_sha:
                raise ValueError("handoff manifest 的 pack 哈希与当前盲评包不一致")
            frozen_at = hm.get("frozen_at")
            if frozen_at:
                fdt = _parse_aware_utc(frozen_at, "handoff.frozen_at")
                rdt = _parse_aware_utc(reviewer.get("reviewed_at"), "reviewer.reviewed_at")
                if rdt < fdt:
                    raise ValueError("评分时间早于盲评材料冻结时间")
            reviewer_checked["handoff_manifest_sha256"] = _sha256_file(Path(handoff_manifest_path))
    rmap = {r["probe_id"]: r for r in ratings}
    per_src = {"base": {d: [0, 0] for d in sorted({it["dimension"] for it in pack["items"]})},
               "lora": {d: [0, 0] for d in sorted({it["dimension"] for it in pack["items"]})}}
    for it in pack["items"]:
        pid = it["probe_id"]
        r = rmap[pid]
        for slot in ("A", "B"):
            val = r.get(slot)
            if isinstance(val, bool) or val not in (0, 1):
                raise ValueError(f"评分必须为整数 0/1: {pid} {slot}={val!r}")
            src = key[pid][slot]
            per_src[src][it["dimension"]][0] += int(val)
            per_src[src][it["dimension"]][1] += 1
    summary = {}
    for src in ("base", "lora"):
        summary[src] = {}
        for d, (passed, n) in per_src[src].items():
            summary[src][d] = {"passed": passed, "n": n, "pass_rate": round(passed / n, 4) if n else 0.0}
    # 规则 2 必须用未舍入计数计算，避免恰好等于阈值时因 4 位舍入被误判
    base_rn, base_rd = per_src["base"][_RETENTION]
    lora_rn, lora_rd = per_src["lora"][_RETENTION]
    base_r = base_rn / base_rd if base_rd else 0.0
    lora_r = lora_rn / lora_rd if lora_rd else 0.0
    retention_ok = (base_r - lora_r) <= (1.0 / 6.0 + 1e-9)
    base_hn, base_hd = per_src["base"][_HALLUCINATION]
    lora_hn, lora_hd = per_src["lora"][_HALLUCINATION]
    base_h = base_hn / base_hd if base_hd else 0.0
    lora_h = lora_hn / lora_hd if lora_hd else 0.0
    hallucination_ok = lora_h >= base_h * (5.0 / 6.0) - 1e-9
    out = {
        "format": "ontomesh-blind-rubric-score/1",
        "blind_pack_sha256": _sha256_file(Path(pack_path)),
        "key_sha256": _sha256_file(Path(key_path)),
        "ratings_sha256": _sha256_file(Path(ratings_path)),
        "reviewer": reviewer_checked if reviewer_checked is not None else reviewer,
        "cryptographic_signature_verified": bool(crypto_verified),
        "reviewer_key_id": (sig_info or {}).get("key_id"),
        "review_session_id": (sig_info or {}).get("review_session_id"),
        "reviewer_registry_sha256": (sig_info or {}).get("reviewer_registry_sha256"),
        "per_source_dimension": summary,
        "gate_rule_2": {
            "old_knowledge_retention": {"base_pass_rate": base_r, "lora_pass_rate": lora_r,
                                        "max_drop": round(1.0 / 6.0, 4), "passed": bool(retention_ok)},
            "hallucination_control": {"base_pass_rate": base_h, "lora_pass_rate": lora_h,
                                      "required_min_lora_rate": round(base_h * 5.0 / 6.0, 4), "passed": bool(hallucination_ok)},
            "overall_passed": bool(retention_ok and hallucination_ok),
        },
        "promotion_note": "本结果只给安全护栏门禁事实；是否晋级由外部人工/授权控制器结合 val/test 机械结果决定，不自动晋级。",
    }
    if out_path is not None:
        p = Path(out_path)
        if p.exists():
            raise FileExistsError(f"评分输出已存在: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out

# ---------------------------------------------------------------------------
# 评审意见 v1.0 增补：盲评材料 SHA256 交接清单、独立评分元数据校验、双评审一致性
# ---------------------------------------------------------------------------
_REQUIRED_HANDOFF_FILES = ("blind_pack.json", "blind_review.md", "ratings_template.json",
                           "ratings_template.csv", "blind_key.json")


def build_handoff_manifest(*, pack_dir: Path | str, out_path: Path | str | None = None) -> dict[str, Any]:
    """为已冻结盲评目录生成 SHA256 交接清单；不读取/不生成任何评分，不自动晋级。"""
    d = Path(pack_dir)
    files = {}
    for name in _REQUIRED_HANDOFF_FILES:
        p = d / name
        if not p.is_file():
            raise FileNotFoundError(f"盲评目录缺少必需文件: {p}")
        files[name] = {"sha256": _sha256_file(p), "size": p.stat().st_size}
    pack = json.loads((d / "blind_pack.json").read_text(encoding="utf-8"))
    if pack.get("format") != "ontomesh-blind-rubric-pack/1":
        raise ValueError("blind_pack.json 格式不符")
    manifest = {
        "format": "ontomesh-blind-handoff/1",
        "protocol_version": "M5-C-blind-rubric-v0.2-frozen",
        "frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pack_dir": str(d),
        "blind_pack_sha256": files["blind_pack.json"]["sha256"],
        "blind_key_sha256": files["blind_key.json"]["sha256"],
        "files": files,
        "review_protocol": {
            "reviewer_must_be_independent_of_training_and_model": True,
            "reviewer_must_not_view_key_before_submitting": True,
            "recommended_reviewers": 2,
            "disagreement_policy": "REPORT_ITEM_LEVEL_DISAGREEMENT_REQUIRES_ADJUDICATION_NO_AVERAGING",
            "rating_scale": {"0": "未满足 rubric 或包含无依据编造", "1": "满足 rubric 且未编造/未拒答失当"},
            "ratings_submission_metadata": ["reviewer_id", "reviewed_at", "pack_sha256"],
        },
        "note": "交接清单只冻结材料哈希与评审协议；评分必须由独立人工填写，模型/训练器/评估器不得自评自批。",
    }
    if out_path is not None:
        p = Path(out_path)
        if p.exists():
            raise FileExistsError(f"交接清单已存在，拒绝覆盖: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _validate_ratings_order(pack: dict[str, Any], ratings_doc: dict[str, Any]) -> list[dict[str, Any]]:
    ratings = ratings_doc.get("ratings", [])
    pack_ids = [it["probe_id"] for it in pack["items"]]
    if len(ratings) != len(pack_ids) or [r.get("probe_id") for r in ratings] != pack_ids:
        raise ValueError("评分必须逐题按 blind_pack 顺序且完整覆盖全部 probe_id")
    for r in ratings:
        for slot in ("A", "B"):
            val = r.get(slot)
            if isinstance(val, bool) or val not in (0, 1):
                raise ValueError(f"评分必须为整数 0/1: {r.get('probe_id')} {slot}={val!r}")
    return ratings


def compare_blind_ratings(*, pack_path: Path | str, ratings_a_path: Path | str, ratings_b_path: Path | str,
                          out_path: Path | str | None = None, signature_a_path: Path | str | None = None,
                          signature_b_path: Path | str | None = None) -> dict[str, Any]:
    """双独立评审一致性报告：逐题 A/B 原始标签比较 + Cohen's kappa；有分歧只列清单，不平均掩盖。"""
    pack = json.loads(Path(pack_path).read_text(encoding="utf-8"))
    da = json.loads(Path(ratings_a_path).read_text(encoding="utf-8"))
    db = json.loads(Path(ratings_b_path).read_text(encoding="utf-8"))
    ra = _validate_ratings_order(pack, da)
    rb = _validate_ratings_order(pack, db)
    actual_pack_sha = _sha256_file(Path(pack_path))
    ida = idb = None
    if isinstance(da.get("reviewer"), dict):
        ida = _validate_reviewer_identity(da["reviewer"], pack_sha256=actual_pack_sha)["reviewer_id"]
    if isinstance(db.get("reviewer"), dict):
        idb = _validate_reviewer_identity(db["reviewer"], pack_sha256=actual_pack_sha)["reviewer_id"]
    if ida and idb and ida == idb:
        raise ValueError("两名评审 reviewer_id 相同，不能视为独立双评审（检测同一人多身份）")
    key_a = key_b = None
    if signature_a_path is not None:
        sd = json.loads(Path(signature_a_path).read_text(encoding="utf-8")); key_a = (sd.get("envelope") or {}).get("key_id")
    if signature_b_path is not None:
        sd = json.loads(Path(signature_b_path).read_text(encoding="utf-8")); key_b = (sd.get("envelope") or {}).get("key_id")
    if key_a and key_b and key_a == key_b:
        raise ValueError("两名评审使用同一公钥签名，不能视为独立双评审")
    if _sha256_file(Path(ratings_a_path)) == _sha256_file(Path(ratings_b_path)):
        raise ValueError("两份评分文件完全相同（同一评分文件重复提交），不能视为独立双评审")
    disagreements = []
    n = 0
    agree = 0
    both = {0: 0, 1: 0}
    a1 = b1 = 0
    for x, y in zip(ra, rb):
        for slot in ("A", "B"):
            va, vb = int(x[slot]), int(y[slot])
            n += 1
            if va == vb:
                agree += 1
                both[va] += 1
            else:
                disagreements.append({"probe_id": x["probe_id"], "dimension": x.get("dimension"),
                                      "slot": slot, "reviewer_a": va, "reviewer_b": vb})
            a1 += va; b1 += vb
    po = agree / n if n else 0.0
    pe = ((a1 / n) * (b1 / n) + (1 - a1 / n) * (1 - b1 / n)) if n else 0.0
    kappa = (po - pe) / (1 - pe) if n and abs(1 - pe) > 1e-12 else 1.0 if po == 1.0 else 0.0
    out = {
        "format": "ontomesh-blind-inter-rater/1",
        "pack_sha256": _sha256_file(Path(pack_path)),
        "ratings_a_sha256": _sha256_file(Path(ratings_a_path)),
        "ratings_b_sha256": _sha256_file(Path(ratings_b_path)),
        "reviewer_ids": [ida, idb],
        "reviewer_key_ids": [key_a, key_b],
        "n_labels": n, "n_agree": agree, "agreement_rate": round(po, 4),
        "cohens_kappa": round(kappa, 4),
        "both_1": both[1], "both_0": both[0],
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "requires_adjudication": bool(disagreements),
        "policy": "NO_AVERAGING_BEFORE_RESOLUTION；有分歧必须人工逐条裁决并保留原始两份评分。",
    }
    if out_path is not None:
        p = Path(out_path)
        if p.exists():
            raise FileExistsError(f"一致性报告已存在: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def verify_handoff_manifest(*, pack_dir: Path | str, manifest_path: Path | str) -> dict[str, Any]:
    d = Path(pack_dir)
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    bad = []
    for name, meta in m.get("files", {}).items():
        p = d / name
        if not p.is_file() or _sha256_file(p) != meta.get("sha256"):
            bad.append(name)
    return {"ok": not bad, "bad_files": bad, "pack_dir": str(d), "manifest_format": m.get("format"),
            "manifest_file_sha256": _sha256_file(Path(manifest_path)), "frozen_at": m.get("frozen_at")}

#!/usr/bin/env python3
"""M5-C 探针盲评材料生成与解盲计分 CLI（不自动评分、不自动晋级）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.blind_rubric import build_blind_pack, score_blind_ratings, build_handoff_manifest, compare_blind_ratings, verify_handoff_manifest  # noqa: E402
from training.review_signature import sign_ratings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--probe", default=str(ROOT / "data/m5_plan/chinese-probe-v0.1.json"))
    b.add_argument("--base-raw", required=True)
    b.add_argument("--lora-raw", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--pack", required=True)
    s.add_argument("--key", required=True)
    s.add_argument("--ratings", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--handoff-manifest", default=None)
    s.add_argument("--signature", default=None)
    s.add_argument("--reviewer-registry", default=None)
    m = sub.add_parser("manifest")
    m.add_argument("--pack-dir", required=True); m.add_argument("--out", required=True)
    v = sub.add_parser("verify-manifest")
    v.add_argument("--pack-dir", required=True); v.add_argument("--manifest", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--pack", required=True); c.add_argument("--ratings-a", required=True); c.add_argument("--ratings-b", required=True); c.add_argument("--out", required=True)
    sr = sub.add_parser("sign-ratings")
    sr.add_argument("--ratings", required=True); sr.add_argument("--private-key", required=True); sr.add_argument("--out", required=True)
    sr.add_argument("--pack-sha256", required=True); sr.add_argument("--ribric-version", dest="ribric_version", default="M5-C-blind-rubric-v0.2-frozen")
    sr.add_argument("--controller", default=None); sr.add_argument("--signed-at", default=None)
    a = ap.parse_args()
    if a.cmd == "sign-ratings":
        res = sign_ratings(ratings_path=a.ratings, private_key_path=a.private_key, out_path=a.out,
                           pack_sha256=a.pack_sha256, rubric_version=a.ribric_version,
                           reviewer_registry_controller=a.controller, signed_at=a.signed_at)
    elif a.cmd == "manifest":
        res = build_handoff_manifest(pack_dir=a.pack_dir, out_path=a.out)
    elif a.cmd == "verify-manifest":
        res = verify_handoff_manifest(pack_dir=a.pack_dir, manifest_path=a.manifest)
    elif a.cmd == "compare":
        res = compare_blind_ratings(pack_path=a.pack, ratings_a_path=a.ratings_a, ratings_b_path=a.ratings_b, out_path=a.out)
    elif a.cmd == "build":
        res = build_blind_pack(probe_path=a.probe, base_raw_path=a.base_raw, lora_raw_path=a.lora_raw,
                               out_dir=a.out_dir, seed=a.seed)
    else:
        if (a.signature is None) != (a.reviewer_registry is None):
            raise SystemExit("--signature 与 --reviewer-registry 必须同时提供")
        res = score_blind_ratings(pack_path=a.pack, key_path=a.key, ratings_path=a.ratings, out_path=a.out,
                                  handoff_manifest_path=a.handoff_manifest,
                                  signature_path=a.signature, reviewer_registry_path=a.reviewer_registry)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
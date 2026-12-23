#!/usr/bin/env python3
"""门禁审计账本工具：状态/锚定/锚定核验/分离签名（不自动审批、不修改真实研究库）。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from training.gate_audit import (verify_gate_ledger, verify_against_anchor, write_ledger_anchor,
                                 _read_events, derive_gate_state)
from training.trust_signature import sign_file, verify_file_signature

DEFAULT_LEDGER = str(ROOT / "data/m6_cycles/v0.1/cyc_0df5fc9435ab2529/gate_audit_ledger.jsonl")
DEFAULT_ANCHOR = str(ROOT / "data/m6_anchors/cyc_0df5fc9435ab2529/head_0.json")

def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "verify-anchor"):
        x = sub.add_parser(name); x.add_argument("--ledger", default=DEFAULT_LEDGER); x.add_argument("--anchor", default=DEFAULT_ANCHOR)
    a = sub.add_parser("anchor"); a.add_argument("--ledger", default=DEFAULT_LEDGER); a.add_argument("--out", required=True); a.add_argument("--timestamp", default=None)
    s = sub.add_parser("sign-file"); s.add_argument("--payload", required=True); s.add_argument("--private-key", required=True); s.add_argument("--out", required=True); s.add_argument("--signer", default=None)
    v = sub.add_parser("verify-signature"); v.add_argument("--payload", required=True); v.add_argument("--signature", required=True); v.add_argument("--public-key", required=True)
    args = ap.parse_args()
    if args.cmd == "status":
        out = {"ledger": verify_gate_ledger(args.ledger), "derived_state": derive_gate_state(_read_events(Path(args.ledger))), "events": len(_read_events(Path(args.ledger)))}
        if Path(args.anchor).exists(): out["anchor"] = verify_against_anchor(args.ledger, args.anchor)
    elif args.cmd == "verify-anchor":
        out = verify_against_anchor(args.ledger, args.anchor)
    elif args.cmd == "anchor":
        out = write_ledger_anchor(args.ledger, args.out, timestamp=args.timestamp)
    elif args.cmd == "sign-file":
        out = sign_file(payload_path=args.payload, private_key_path=args.private_key, out_path=args.out, signer=args.signer)
    else:
        out = verify_file_signature(payload_path=args.payload, signature_path=args.signature, public_key_path=args.public_key)
    print(json.dumps(out, ensure_ascii=False, indent=2)); return 0

if __name__ == "__main__":
    raise SystemExit(main())

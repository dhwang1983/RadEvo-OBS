"""Audit evidence cards with the LLM (stage 3 of the framework; see radevo/audit.py).

`scripts/decipher.py --audit` runs this stage in the same pass as the first two. This script audits cards that
were written earlier with `scripts/decipher.py --cards`.

Usage:
  export LLM_API_KEY=...  LLM_MODEL=...  [LLM_API_BASE=https://api.openai.com/v1]
  python scripts/audit.py --cards cards.json --output audit.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radevo.audit import audit_cards, summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", required=True, help="evidence cards written by scripts/decipher.py --cards")
    ap.add_argument("--output", required=True)
    ap.add_argument("--top", type=int, default=10, help="candidates shown to the auditor")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    out = audit_cards(json.load(open(args.cards, encoding="utf-8")), args.top, args.temperature, args.concurrency)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.output, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[audit] {summary(out['results'])} -> {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Minimal usage example for RadEvo-OBS (standard library only).

    python tools/quickstart.py 牢          # look a character up in all three layers
    python tools/quickstart.py --rank 宀 牛 # rank the knowledge base against a radical set (CMS, Eq. 3)
"""
import argparse
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(rel):
    p = ROOT / rel
    if rel.endswith(".jsonl.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    return json.load(open(p, encoding="utf-8"))


def lookup(ch):
    chars = {c["char"]: c for c in load("structure/characters.json")}
    radicals = {r["radical"]: r for r in load("semantics/radicals.json")}
    atlas = {a["radical"]: a for a in load("evolution/atlas.json")}
    align = {a["char"]: a for a in load("evolution/alignments.json")}
    c = chars.get(ch)
    if c is None:
        print(f"{ch} is not among the 1,781 annotated characters.")
        return
    print(f"{c['char']}  ({c['codepoint']}, HUST-OBC id {c['id']})")
    print(f"  radicals : {' '.join(c['radicals'])}    layout: {c['layout']} ({c['layout_type']})    IDS: {c['ids']}")
    for p in c["placement"] or []:
        print(f"    {p['radical']}  @ {p['position']:<4} {p['orientation']}")
    print("  semantics:")
    for r in dict.fromkeys(c["radicals"]):
        s = radicals[r]
        print(f"    {r} [{s['id']}]  {s['gloss']}")
        print(f"        role: {s['role']}")
    a = align.get(ch)
    if a:
        print(f"  evolution: modern {a['modern_ids']}   persisted: {' '.join(a['persisted']) or '-'}"
              f"   changed: {' '.join(a['changed']) or '-'} -> {' '.join(a['emerged']) or '-'}")
    for r in dict.fromkeys(c["radicals"]):
        d = ", ".join(f"{x['modern']}×{x['count']}" for x in atlas[r]["descendants"][:5])
        print(f"    {r}: persistence {atlas[r]['persistence_rate']:.0%}; descendants: {d or '-'}")


def rank(query, k=10, tier=None):
    """Composition Matching Score with a hard radical set: CMS = 2|Q∩R_e| / (|Q| + |R_e|)."""
    q = set(query)
    scored = []
    for e in load("knowledge_base/kb_unified.jsonl.gz"):
        if tier and e["tier"] != tier:
            continue
        r = set(e["radicals"] if e["tier"] == "oracle" else e["oracle_sequence"])
        if r:
            scored.append((2 * len(q & r) / (len(q) + len(r)), e["tier"] == "oracle", e["char"], e["tier"]))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    for s, _, ch, t in scored[:k]:
        print(f"  {s:.3f}  {ch}  ({t} tier)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="+", help="a character, or radicals when --rank is given")
    ap.add_argument("--rank", action="store_true", help="treat the arguments as a radical set and rank the knowledge base")
    ap.add_argument("--tier", choices=["oracle", "modern"], help="restrict ranking to one tier")
    ap.add_argument("-k", type=int, default=10)
    a = ap.parse_args()
    if a.rank:
        rank(a.items, a.k, a.tier)
    else:
        for ch in a.items:
            lookup(ch)

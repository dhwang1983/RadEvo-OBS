#!/usr/bin/env python3
"""Integrity check for RadEvo-OBS (standard library only).

    python tools/validate.py            # verify checksums, cross-layer consistency, print statistics

Exit status is non-zero if any check fails.
"""
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
errors = []


def check(cond, msg):
    if not cond:
        errors.append(msg)


def load(rel):
    p = ROOT / rel
    if rel.endswith(".jsonl.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    if rel.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.load(open(p, encoding="utf-8"))


def main():
    # 1. checksums
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        p = ROOT / rel
        check(p.exists(), f"missing file: {rel}")
        if p.exists():
            check(hashlib.sha256(p.read_bytes()).hexdigest() == digest, f"checksum mismatch: {rel}")

    chars = load("structure/characters.json")
    radicals = load("semantics/radicals.json")
    groups = load("structure/variant_groups.json")
    atlas = load("evolution/atlas.json")
    atlas_tr = load("evolution/atlas_train_only_seed42.json")
    align = load("evolution/alignments.json")
    inverse = load("evolution/atlas_inverse.json")
    split = load("splits/zero_shot_seed42.json")
    kb = load("knowledge_base/kb_unified.jsonl.gz")
    index = load("knowledge_base/radical_index.json.gz")

    # 2. structure layer
    vocab = {r["radical"] for r in radicals}
    ids = [c["id"] for c in chars]
    check(len(chars) == 1781 and len(set(ids)) == 1781, "structure: expected 1,781 unique character ids")
    check(len({c["char"] for c in chars}) == 1781, "structure: duplicated characters")
    used = Counter()
    for c in chars:
        check(c["radicals"], f"{c['id']}: empty radical sequence")
        check(set(c["radicals"]) <= vocab, f"{c['id']}: radical outside the 346-radical vocabulary")
        check(c["radical_counts"] == dict(Counter(c["radicals"])), f"{c['id']}: radical_counts mismatch")
        extra = set(c.get("optional", [])) | {x for v in c.get("substitutable", {}).values() for x in v}
        check(extra <= vocab, f"{c['id']}: alternate radical outside the vocabulary")
        used.update(set(c["radicals"]) | extra)
        check(Counter(p["radical"] for p in c["placement"] if not p.get("optional")) == Counter(c["radicals"]),
              f"{c['id']}: placement does not cover the radical sequence")
        check(all(p["radical"] in c.get("optional", []) for p in c["placement"] if p.get("optional")),
              f"{c['id']}: optional placement without an optional radical")
    check(set(used) == vocab, "structure/semantics: vocabulary mismatch")

    # 3. semantic layer
    check(len(radicals) == 346, "semantics: expected 346 radicals")
    for r in radicals:
        check(all(r[k] for k in ("gloss", "role", "visual_form")), f"{r['id']}: empty semantic field")
        check((ROOT / r["image"]).exists(), f"{r['id']}: missing image {r['image']}")
        check(r["n_characters"] == used[r["radical"]], f"{r['id']}: n_characters mismatch")

    # 4. variant groups and split
    by_char = {c["char"]: c for c in chars}
    n_classes = len(chars) - sum(len(g["members"]) - 1 for g in groups["groups"])
    check(n_classes == groups["n_classes"] == 1588, "variant groups: expected 1,588 classes")
    train = {t["char"] for t in split["train"]}
    test = {t["char"] for t in split["test"]}
    check(len(train) == 1425 and len(test) == 356 and not (train & test), "split: expected 1,425 / 356 disjoint classes")
    check(train | test == set(by_char), "split: does not cover the 1,781 characters")
    for g in groups["groups"]:
        side = {m["char"] in test for m in g["members"]}
        check(len(side) == 1, f"variant group {g['group']} is split across train and test")
    train_freq = Counter(r for c in chars if c["char"] in train for r in set(c["radicals"]))
    check(all(train_freq[r] >= 3 for c in chars if c["char"] in test for r in c["radicals"]),
          "split: a test-class radical occurs in fewer than 3 training classes")

    # 5. evolution layer
    check({a["radical"] for a in atlas} == vocab and {a["radical"] for a in atlas_tr} <= vocab, "atlas: radical set")
    total, kept = Counter(), Counter()
    for a in align:
        for r in a["oracle_radicals"]:
            total[r] += 1
        for r in a["persisted"]:
            kept[r] += 1
    for a in atlas:
        r = a["radical"]
        check(a["n_characters"] == total[r], f"atlas {r}: n_characters != alignments")
        check(abs(a["persistence_rate"] - round(kept[r] / total[r], 3)) < 1e-9, f"atlas {r}: persistence_rate")
    check(all(x["ancestor"] is None or x["ancestor"] in vocab for x in inverse), "inverse atlas: unknown ancestor")

    # 6. knowledge base
    tiers = Counter(e["tier"] for e in kb)
    check(tiers["oracle"] == 1781, "kb: oracle tier size")
    check(len({e["char"] for e in kb}) == len(kb), "kb: duplicated entries")
    for e in kb:
        if e["tier"] == "oracle":
            check(e["radicals"] == by_char[e["char"]]["radicals"], f"kb {e['char']}: differs from structure layer")
        else:
            check(set(e["oracle_sequence"]) <= vocab, f"kb {e['char']}: oracle_sequence outside vocabulary")
    check(set(index) <= vocab, "kb: radical index keys")

    if errors:
        print(f"FAILED ({len(errors)} problems)")
        for m in errors[:40]:
            print("  -", m)
        sys.exit(1)

    lay = Counter(c["layout_type"] for c in chars)
    syn = sum(1 for e in kb if e["tier"] == "modern" and e["synthesizable"])
    print("RadEvo-OBS: all checks passed\n")
    rows = [
        ("characters (structure layer)", len(chars)),
        ("  classes after merging variant writings", n_classes),
        ("  radical instances", sum(len(c["radicals"]) for c in chars)),
        ("  characters with repeated radicals", sum(1 for c in chars if len(set(c["radicals"])) < len(c["radicals"]))),
        ("  radical instances with a placement", sum(1 for c in chars for p in c["placement"] if not p.get("optional"))),
        ("  characters with an IDS sequence", sum(1 for c in chars if c["ids"])),
        ("radicals (semantic layer)", len(radicals)),
        ("aligned characters (evolution layer)", len(align)),
        ("  inverse-atlas entries", len(inverse)),
        ("knowledge base: oracle tier", tiers["oracle"]),
        ("knowledge base: modern tier", tiers["modern"]),
        ("  modern entries fully synthesizable", syn),
        ("zero-shot split: train / test classes", f"{len(train)} / {len(test)}"),
    ]
    for k, v in rows:
        print(f"{k:<46}{v:>10}")
    print("\nlayout types:", ", ".join(f"{k} {v}" for k, v in lay.most_common()))


if __name__ == "__main__":
    main()

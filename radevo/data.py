"""Access to the RadEvo-OBS dataset, the candidate lists built from it, and the benchmark images.

Everything is read from `dataset/` and assembled in memory; nothing is written to disk.

Candidate lists (`knowledge_base`):
  candidates="oracle"   the 1,781 characters with recorded oracle forms, each carrying its expert radical sequence
  candidates="full"     the oracle tier plus every other character of the IDS dictionary, reached through Atlas⁻¹
  strict=True           the oracle annotations of the test classes are withheld: a test class is represented only
                        by its modern decomposition, traced back with the atlas rebuilt from training classes

Annotation revision: the placement notes of 34 characters were reconciled with their final radical sequences
after the experiments of the paper. `paper_annotations=True` uses the notes as they stood for those experiments
(dataset/structure/placement_notes_paper.json); the default is the current revision.
"""
import gzip
import json
import os
from collections import defaultdict
from functools import lru_cache

from radevo import DATASET, EVOBC, HUST_OBC
from radevo.atlas import AtlasInverse, back_translations, resolved_leaves

IMAGE_EXT = (".png", ".jpg", ".jpeg")


def _json(rel):
    path = DATASET / rel
    if rel.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.load(open(path, encoding="utf-8"))


# ------------------------------------------------------------------ the three layers ----
@lru_cache(maxsize=None)
def characters(paper_annotations=False):
    """Structure layer: the 1,781 annotated characters."""
    chars = _json("structure/characters.json")
    if paper_annotations:
        notes = _json("structure/placement_notes_paper.json")
        chars = [dict(c, placement_note=notes[c["id"]]) if c["id"] in notes else c for c in chars]
    return chars


@lru_cache(maxsize=None)
def radicals():
    """Semantic layer: the 346 radicals, ordered by frequency."""
    return _json("semantics/radicals.json")


def vocabulary():
    return [r["radical"] for r in radicals()]


def radical_images():
    """{radical: path of its exemplar glyph}."""
    return {r["radical"]: str(DATASET / r["image"]) for r in radicals()}


def radical_descriptions():
    """{radical: text describing its origin, role and shape}; encoded once by the frozen text encoder."""
    return {r["radical"]: (r["gloss"], r["role"], r["visual_form"]) for r in radicals()}


@lru_cache(maxsize=None)
def variant_groups():
    """{character: group id} for characters that are variant writings of one oracle form."""
    return {m["char"]: g["group"] for g in _json("structure/variant_groups.json")["groups"] for m in g["members"]}


def atlas(train_only=False):
    """Evolution layer in the form Atlas⁻¹ consumes; `train_only` selects the atlas rebuilt without test classes."""
    name = "evolution/atlas_train_only_seed42.json" if train_only else "evolution/atlas.json"
    return {a["radical"]: {"n_chars": a["n_characters"],
                           "descendants_clean": [[d["modern"], d["count"]] for d in a["descendants"]],
                           "descendants_all": [[d["modern"], d["count"]] for d in a["descendants_all"]]}
            for a in _json(name)}


@lru_cache(maxsize=None)
def _kb_lines():
    with gzip.open(DATASET / "knowledge_base" / "kb_unified.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@lru_cache(maxsize=None)
def modern_ids():
    """{character: {"ids", "components"}}: the modern decomposition of every character of the IDS dictionary."""
    out = {}
    for e in _kb_lines():
        if e["tier"] == "modern":
            out[e["char"]] = {"ids": e["ids"], "components": e["components"]}
        elif e.get("modern_components"):
            out[e["char"]] = {"ids": e["modern_ids"], "components": e["modern_components"]}
    return out


# ------------------------------------------------------------------ split and images ----
@lru_cache(maxsize=None)
def split():
    """Zero-shot split: {"seen": {char: record}, "unseen": {char: record}} with 1,425 / 356 classes.
    A record holds the HUST-OBC folder (`image_dir`) and, for training classes, the validation images."""
    sp = _json("splits/zero_shot_seed42.json")
    seen = {t["char"]: {"id": t["id"], "image_dir": t["image_dir"], "n_images": t["n_images"],
                        "val_images": t["val_images"]} for t in sp["train"]}
    unseen = {t["char"]: {"id": t["id"], "image_dir": t["image_dir"], "n_images": t["n_images"]} for t in sp["test"]}
    return {"seen": seen, "unseen": unseen}


def images(dataset="hust"):
    """{character: [image paths]} for every class of the split, from HUST-OBC or EVOBC."""
    sp, out = split(), {}
    if dataset == "hust":
        for part in ("seen", "unseen"):
            for ch, rec in sp[part].items():
                folder = HUST_OBC / rec["image_dir"]
                out[ch] = ([str(folder / f) for f in sorted(os.listdir(folder)) if f.lower().endswith(IMAGE_EXT)]
                           if folder.is_dir() else [])
    elif dataset == "evobc":
        index = {e["char"]: e["images"] for e in _json("splits/evobc_index.json.gz")}
        for part in ("seen", "unseen"):
            for ch in sp[part]:
                out[ch] = [str(EVOBC / rel) for rel in sorted(index.get(ch, []))]
    else:
        raise KeyError(f"unknown dataset {dataset!r}; expected 'hust' or 'evobc'")
    return out


def undeciphered_examples():
    """Paths of the 30 undeciphered HUST-OBC glyphs used as case studies in the paper. They are not part of this
    repository: the files named in splits/undeciphered_30.json are looked up in the HUST-OBC folder."""
    names, found = set(_json("splits/undeciphered_30.json")["files"]), {}
    for folder, _, files in os.walk(HUST_OBC.parent):
        for f in files:
            if f in names:
                found.setdefault(f, os.path.join(folder, f))
    return [found[n] for n in sorted(found)]


# ------------------------------------------------------------------ candidate lists ----
def _oracle_entry(c):
    extra = [x for alts in c.get("substitutable", {}).values() for x in alts] + c.get("optional", [])
    return {"char": c["char"], "id": c["id"], "tier": "oracle", "components": c["radicals"] + extra,
            "layout": c["layout"], "positions_note": c["placement_note"]}


def knowledge_base(candidates="oracle", strict=False, paper_annotations=False):
    """Returns (entries, radical_index, inverse).

    entries        [{"char", "tier", "components", ...}] with `components` in the space of oracle radicals
    radical_index  {radical: [characters containing it]}
    inverse        Atlas⁻¹ for the atlas in use, or None when every entry has an expert record
    """
    held_out = set(split()["unseen"]) if strict else set()
    entries = [_oracle_entry(c) for c in characters(paper_annotations) if c["char"] not in held_out]
    inverse = None
    if strict or candidates == "full":
        inverse = AtlasInverse(atlas(train_only=strict), set(vocabulary()), modern_ids())
    if strict:
        for ch in split()["unseen"]:
            translations = back_translations(inverse, ch, modern_ids(), alternatives=True)
            if translations:                       # a class no radical reaches stays out of the list
                entries.append({"char": ch, "tier": "held-out", "ids": modern_ids()[ch]["ids"],
                                "components": list(translations[0][0]),
                                "alternatives": [list(seq) for seq, _ in translations[1:]]})
    if candidates == "full":
        for e in _kb_lines():
            if e["tier"] != "modern":
                continue
            sequence = e["oracle_sequence"] if not strict else \
                [o for _, o, _ in resolved_leaves([inverse.map_component(m) for m in e["components"]]) if o]
            if sequence:
                entries.append({"char": e["char"], "tier": "modern", "ids": e["ids"], "components": list(sequence)})
    index = defaultdict(set)
    for e in entries:
        for r in set(e["components"]).union(*[set(a) for a in e.get("alternatives", [])]):
            index[r].add(e["char"])
    return entries, {r: sorted(chars) for r, chars in index.items()}, inverse

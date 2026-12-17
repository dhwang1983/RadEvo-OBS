"""radevo.atlas — the radical-evolution atlas read backward (Atlas⁻¹, paper Eq. 4).

The atlas records, for every oracle radical, the modern components that replaced it. Read backward it traces
a modern component m to its oracle ancestor:
    identity   m is itself one of the 346 oracle radicals (up to traditional/simplified normalisation)
    majority   the ancestor with the highest alignment count among unambiguous alignments
    expand     m has no ancestor of its own but decomposes further: its sub-components are traced instead
    none       no ancestor is known; the synthesizer falls back to the modern shape of m
A component with several admissible ancestors yields several back-translations (`record_alternatives`);
each is synthesized and scored, and the best one is kept.
"""
import itertools
import re
from collections import defaultdict

ENTITY = re.compile(r"^&[A-Za-z0-9+-]+;$")


# Simplified / variant spellings used in the radical vocabulary <-> the traditional forms of the IDS dictionary.
TRAD_NORM = {"黄": "黃", "贝": "貝", "鱼": "魚", "马": "馬", "鸟": "鳥", "龙": "龍",
             "车": "車", "门": "門", "韦": "韋", "长": "長", "丝": "糸", "龟": "龜",
             "万": "萬", "与": "與", "专": "專", "东": "東", "见": "見", "页": "頁"}


def norm_variants(m):
    out = {m}
    if m in TRAD_NORM:
        out.add(TRAD_NORM[m])
    for s, t in TRAD_NORM.items():
        if t == m:
            out.add(s)
    return out


class AtlasInverse:
    """Atlas⁻¹: modern component -> oracle ancestor(s)."""

    def __init__(self, atlas, vocab, modern_full):
        self.atlas = atlas
        self.vocab = vocab
        self.modern_full = modern_full
        rev = defaultdict(list)
        for P, a in atlas.items():
            for m, c in a.get("descendants_clean", []):
                rev[m].append((P, int(c)))
        self.rev = {m: sorted(v, key=lambda x: (-x[1], -atlas[x[0]]["n_chars"], x[0]))
                    for m, v in rev.items()}
        self.ambiguous = {m for m, v in self.rev.items()
                          if len([1 for _, c in v if c >= 2]) >= 2}
        # One-to-many candidates are ranked on all alignments, including ambiguous ones, whose counts are less
        # sparse (辶 -> 止 20 / 彳 16; 阝 -> 阜 11).
        rev_all = defaultdict(list)
        for P, a in atlas.items():
            for m, c in a.get("descendants_all", []):
                rev_all[m].append((P, int(c)))
        self.rev_all = {m: sorted(v, key=lambda x: (-x[1], -atlas[x[0]]["n_chars"], x[0]))
                        for m, v in rev_all.items()}

    # ---------- one-to-many back-translation ----------
    def leaf_alternatives(self, m, k=3, merge_pairs=True):
        """Candidate ancestor sequences of a leaf m, as [(sequence, support, rule)], the primary one first:
        the identity, the k best-supported ancestors over all alignments, and a merged pair when two ancestors
        are both strong (the second has support >= 3 and at least half of the first, e.g. 辶 -> [止, 彳])."""
        alts, seen = [], set()
        prim = self.map_leaf(m)
        if prim["oracle"]:
            alts.append(([prim["oracle"]], prim["support"], prim["rule"])); seen.add((prim["oracle"],))
        for v in norm_variants(m):
            if v in self.vocab and (v,) not in seen:
                alts.append(([v], None, "identity")); seen.add((v,))
        anc = self.rev_all.get(m, [])
        for P, c in anc[:k]:
            if (P,) not in seen:
                alts.append(([P], c, "majority_all")); seen.add((P,))
        if merge_pairs and len(anc) >= 2 and anc[1][1] >= 3 and anc[1][1] >= 0.5 * anc[0][1]:
            pair = (anc[0][0], anc[1][0])
            if pair not in seen:
                alts.append(([anc[0][0], anc[1][0]], anc[1][1], "merge")); seen.add(pair)
        return alts

    def leaf_options(self, m, depth=0, k=3):
        """Candidate mapping records of a leaf m (same shape as the output of map_component, plus `oracle_seq`)."""
        alts = self.leaf_alternatives(m, k=k)
        out = [{"modern": m, "oracle_seq": seq, "oracle": seq[0] if len(seq) == 1 else None,
                "rule": rule, "support": sup} for seq, sup, rule in alts]
        # A compound leaf may also be expanded one level, even if the atlas holds a weak alignment for it.
        if depth < 1 and not ENTITY.match(m):
            sub = self.modern_full.get(m, {})
            subc = sub.get("components") or []
            if len(subc) > 1 and subc != [m]:
                child_opts = [self.leaf_options(s, depth + 1, k=k) for s in subc]
                for choice in itertools.islice(itertools.product(*child_opts), 8):
                    out.append({"modern": m, "oracle": None, "oracle_seq": None, "rule": "expand",
                                "support": None, "ids": sub.get("ids", ""), "children": list(choice)})
        if out:
            return out
        return [{"modern": m, "oracle_seq": [], "oracle": None, "rule": "none", "support": None}]


    def map_leaf(self, m):
        """→ dict(modern=m, oracle=P|None, rule, support, ambiguous)"""
        for v in norm_variants(m):
            if v in self.vocab:
                return {"modern": m, "oracle": v, "rule": "identity", "support": None,
                        "ambiguous": False}
        if m in self.rev:
            P, c = self.rev[m][0]
            return {"modern": m, "oracle": P, "rule": "majority", "support": c,
                    "ambiguous": m in self.ambiguous,
                    "alternatives": [[q, n] for q, n in self.rev[m][1:4]]}
        return {"modern": m, "oracle": None, "rule": "none", "support": None, "ambiguous": False}

    def map_component(self, m, depth=0):
        """Primary back-translation of a component, expanding it one level if it has no ancestor of its own."""
        rec = self.map_leaf(m)
        if rec["oracle"] is not None or depth >= 1 or ENTITY.match(m):
            return rec
        sub = self.modern_full.get(m, {})
        subc = sub.get("components") or []
        if len(subc) > 1 and subc != [m]:
            rec = {"modern": m, "oracle": None, "rule": "expand", "support": None,
                   "ambiguous": False, "ids": sub.get("ids", ""),
                   "children": [self.map_component(s, depth + 1) for s in subc]}
        return rec


def flatten_seq(mapping):
    """Mapping records -> flat sequence of oracle radicals."""
    out = []
    for rec in mapping:
        if rec["rule"] == "expand":
            out.extend(flatten_seq(rec["children"]))
        else:
            out.extend(rec.get("oracle_seq") or ([rec["oracle"]] if rec.get("oracle") else []))
    return out


def record_alternatives(inv, comps, k_leaf=3, k_total=12, char=None):
    """Back-translations of a character with modern leaves `comps`, ordered by the summed rank of the per-leaf
    choices and de-duplicated by radical multiset. If the character itself is one of the 346 radicals, the
    atomic reading [char] comes first (用, 兔, 冃 are single radicals in oracle bone script)."""
    out, seen = [], set()
    if char:
        for v in norm_variants(char):
            if v in inv.vocab and (v,) not in seen:
                out.append({"rank": 0, "oracle_sequence": [v],
                            "mapping": [{"modern": char, "oracle": v, "oracle_seq": [v], "rule": "atomic", "support": None}]})
                seen.add((v,))
                break
    opts = [inv.leaf_options(m, k=k_leaf) for m in comps]
    if not opts or any(not o for o in opts):
        return out
    combos = []
    for choice in itertools.islice(itertools.product(*[list(enumerate(o)) for o in opts]), 4096):
        rank = sum(i for i, _ in choice)
        combos.append((rank, [rec for _, rec in choice]))
    combos.sort(key=lambda x: x[0])
    for rank, mapping in combos:
        seq = flatten_seq(mapping)
        key = tuple(sorted(seq))
        if not seq or key in seen:
            continue
        seen.add(key)
        out.append({"rank": rank, "oracle_sequence": seq, "mapping": mapping})
        if len(out) >= k_total:
            break
    return out


def resolved_leaves(mapping):
    """Resolved leaves of a mapping: [(modern component, oracle ancestor or None, rule)]."""
    out = []
    for rec in mapping:
        if rec["rule"] == "expand":
            out.extend(resolved_leaves(rec["children"]))
        else:
            out.append((rec["modern"], rec["oracle"], rec["rule"]))
    return out


def build_families(atlas):
    fam = {}
    for P, a in atlas.items():
        d = set(norm_variants(P))
        for m, _n in a.get("descendants_clean", []):
            d.add(m)
        fam[P] = d
    return fam


def back_translations(inverse, char, modern_ids, alternatives=False, k_leaf=3, k_total=12):
    """Atlas⁻¹ applied to a modern character: its admissible back-translations, the primary one first.

    Returns [(oracle radical sequence, leaf mapping)]. The leaf mapping is aligned with the leaves of the
    character's IDS and tells the synthesizer which oracle form to draw for each leaf. The primary
    back-translation is dropped when it resolves no leaf at all. With `alternatives`, every further admissible
    back-translation (a leaf with several possible ancestors) is appended.
    """
    comps = (modern_ids.get(char) or {}).get("components") or []
    primary = [inverse.map_component(m) for m in comps]
    sequence = [o for _, o, _ in resolved_leaves(primary) if o]
    out = [(sequence, primary)] if sequence else []
    if alternatives:
        key = tuple(sorted(sequence))
        out += [(a["oracle_sequence"], a["mapping"])
                for a in record_alternatives(inverse, comps, k_leaf, k_total, char=char)
                if tuple(sorted(a["oracle_sequence"])) != key]
    return out

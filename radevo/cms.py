"""Composition Matching Score (Eq. 3) and candidate ranking.

For a soft radical set p̄ and a knowledge-base entry e with radical set R_e,

    CMS(p̄, e) = 2 ⟨p̄, χ_e⟩ / (‖p̄‖₁ + |R_e|)

the harmonic mean of the explanation ratio ⟨p̄, χ_e⟩ / ‖p̄‖₁ and the coverage ratio ⟨p̄, χ_e⟩ / |R_e|.
Oracle-tier and modern-tier entries are scored with the same formula, both in the space of oracle radicals.
"""
from collections import Counter

SHORTLIST = 500      # entries kept per query; the top of this list is re-ranked by glyph verification
MIN_PROB = 0.02      # radicals below this posterior are ignored
RECALL_PROB = 0.05   # an entry is scored if it contains a radical above this posterior


def cms(posterior, radicals):
    """posterior: {radical: probability}; radicals: the radical set of an entry."""
    rset = radicals if isinstance(radicals, (set, frozenset)) else set(radicals)
    if not rset:
        return 0.0
    coverage = sum([posterior.get(r, 0.0) for r in rset]) / len(rset)
    total = sum(posterior.values())
    matched = 0.0
    for r, p in posterior.items():
        if r in rset:
            matched += p
    explanation = matched / total if total > 0 else 0.0
    return 2 * coverage * explanation / (coverage + explanation) if (coverage + explanation) > 0 else 0.0


def make_ranker(entries, radical_index):
    """Returns rank(probs, radical_names, k) -> [(character, CMS)], best first (ties broken by code point).

    An entry reached through Atlas⁻¹ may have several admissible back-translations; its score is the best one.
    """
    radicals_of = {e["char"]: Counter(e.get("components") or []) for e in entries}
    alternatives = {e["char"]: [set(a) for a in e["alternatives"]] for e in entries if e.get("alternatives")}

    def rank(probs, radical_names, k=SHORTLIST):
        posterior = {radical_names[j]: float(probs[j]) for j in range(len(radical_names)) if probs[j] > MIN_PROB}
        if not posterior:
            return []
        candidates = set()
        for r, p in posterior.items():
            if p >= RECALL_PROB:
                candidates.update(radical_index.get(r, []))
        rows = []
        for ch in candidates:
            rs = radicals_of.get(ch)
            if not rs:
                continue
            s = cms(posterior, rs)
            for alt in alternatives.get(ch, ()):
                s = max(s, cms(posterior, alt))
            rows.append((s, ch))
        rows.sort(key=lambda r: (-r[0], r[1]))
        return [(ch, s) for s, ch in rows[:k]]

    return rank

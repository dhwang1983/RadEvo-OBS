"""Fusion of CMS and synthesized-glyph similarity (Eq. 6).

    s_final(x, c) = (1 - β) · s̃_CMS(c) + β · s̃_glyph(x, c)

s̃ is min–max normalisation within the CMS shortlist. Only the top `POOL` candidates are re-ranked; the rest keep
their CMS order. A candidate whose glyph cannot be synthesized gets a glyph score of zero.
"""
import numpy as np

POOL = 100
BETA = 0.8


def fused_scores(cms_scores, glyph_scores, beta=BETA):
    c = np.asarray(cms_scores, dtype=np.float64)
    g = np.array([np.nan if v is None else float(v) for v in glyph_scores], dtype=np.float64)
    cn = (c - c.min()) / (np.ptp(c) + 1e-9)
    if np.isnan(g).all():
        gn = np.zeros(len(g))
    else:
        lo, hi = np.nanmin(g), np.nanmax(g)
        gn = np.where(np.isnan(g), 0.0, (g - lo) / (hi - lo + 1e-9))
    return (1 - beta) * cn + beta * gn


def rerank(candidates, cms_scores, glyph_scores, beta=BETA, pool=POOL):
    """candidates: characters in CMS order; scores aligned with them (at least the first `pool`)."""
    head, tail = list(candidates[:pool]), list(candidates[pool:])
    if not head:
        return []
    order = np.argsort(-fused_scores(cms_scores[:pool], glyph_scores[:pool], beta))
    return [head[i] for i in order] + tail

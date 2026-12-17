"""Synthesized-glyph verification (Eq. 5).

    s_glyph(x, c) = cos( ψ(x), ψ(φ̂(c)) )

The verifier ψ embeds the query glyph x and the glyph φ̂(c) synthesized for a candidate c. Synthesis runs at
inference time, after CMS ranking, and only for candidates that enter a shortlist. Because it is
deterministic, the embedding of a candidate is computed once and reused across queries.
"""
from radevo.models import embed_images


class GlyphVerifier:
    def __init__(self, psi, synthesizer, processor, device, batch_size=32, chunk=512):
        self.psi, self.synthesizer, self.processor, self.device = psi, synthesizer, processor, device
        self.batch_size, self.chunk = batch_size, chunk
        self._glyphs = {}          # candidate -> [k, d] embeddings of its synthesized glyph(s)

    def embed_queries(self, images):
        """Query glyphs (paths or PIL images) -> [N, d] embeddings."""
        return embed_images(self.psi, images, self.processor, self.device, self.batch_size)

    def prepare(self, entries):
        """Synthesize and embed the glyphs of shortlisted candidates not seen before; returns how many glyphs."""
        todo = [e for e in entries if e["char"] not in self._glyphs]
        n = 0
        for i in range(0, len(todo), self.chunk):
            glyphs, owner = [], []
            for e in todo[i:i + self.chunk]:
                g = self.synthesizer.synthesize(e)
                glyphs += g
                owner.append((e["char"], len(g)))
            emb = embed_images(self.psi, glyphs, self.processor, self.device, self.batch_size)
            at = 0
            for ch, k in owner:
                self._glyphs[ch] = emb[at:at + k]
                at += k
            n += len(glyphs)
        return n

    def similarity(self, query, char):
        """Cosine similarity between a unit-norm query embedding and the synthesized glyph of a candidate
        (the best one if it has several); None if no glyph could be synthesized."""
        g = self._glyphs.get(char)
        if g is None or not len(g):
            return None
        return max(float(query @ v) for v in g)

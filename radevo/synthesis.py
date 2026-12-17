"""Candidate-specific glyph synthesis (Eq. 4).

    φ̂(c) = Compose(L_c, { I_{Atlas⁻¹(r)} : r ∈ R_c })

For a shortlisted candidate c the synthesizer instantiates the oracle form of each of its radicals and places
them according to the layout of c: the glyph the character would have if it existed in oracle bone script.

  oracle tier     the entry carries expert radicals, layout and positions. Radicals go to the slots given by the
                  annotated positions, falling back to the IDS operator and then to the radical count.
  other entries   the entry carries a modern IDS only (a modern-tier entry, or a test class whose oracle
                  annotation is withheld). Each leaf is traced to its oracle ancestor through Atlas⁻¹ and the
                  ancestors are placed along the IDS tree; a leaf without an ancestor is drawn in its modern
                  shape. If a leaf has several admissible ancestors, one glyph is synthesized per
                  back-translation and the verifier keeps the best-scoring one.

Synthesis is deterministic and runs at inference time, for shortlisted candidates only.
"""
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from radevo.atlas import back_translations

SIZE = 384
ENTITY = re.compile(r"&[A-Za-z0-9+-]+;")          # entity token of the IDS dictionary, e.g. &CDP-8B5E;

# ------------------------------------------------------------------ expert layout ----
# Annotated position -> normalised slot (left, top, right, bottom) on the canvas.
POS_BOX = {
    "左":   (0.03, 0.10, 0.50, 0.90), "右":   (0.50, 0.10, 0.97, 0.90),
    "上":   (0.10, 0.03, 0.90, 0.50), "下":   (0.10, 0.50, 0.90, 0.97),
    "中":   (0.22, 0.22, 0.78, 0.78), "内":   (0.30, 0.32, 0.70, 0.72),
    "外":   (0.03, 0.03, 0.97, 0.97),
    "左上": (0.03, 0.03, 0.50, 0.50), "右上": (0.50, 0.03, 0.97, 0.50),
    "左下": (0.03, 0.50, 0.50, 0.97), "右下": (0.50, 0.50, 0.97, 0.97),
}
L, R = POS_BOX["左"], POS_BOX["右"]
T, B = POS_BOX["上"], POS_BOX["下"]
CENTER = (0.12, 0.12, 0.88, 0.88)
OUTER, INNER = POS_BOX["外"], POS_BOX["内"]


def parse_pos_tags(note, comps):
    """Position tags of the radicals, matched greedily in order against the note '彡:左/…; 人:右/…'."""
    pairs = []
    for item in (note or "").split(";"):
        item = item.strip()
        if ":" not in item:
            continue
        c, rest = item.split(":", 1)
        tag = rest.split("/", 1)[0].strip()
        pairs.append((c.strip(), tag))
    tags, used = [], [False] * len(pairs)
    for c in comps:
        hit = None
        for i, (pc, tag) in enumerate(pairs):
            if not used[i] and pc == c:
                hit, used[i] = tag, True
                break
        tags.append(hit)
    return tags


def slot_boxes(comps, layout, note):
    n = len(comps)
    if n == 1:
        return [CENTER]
    tags = parse_pos_tags(note, comps)
    boxes = [POS_BOX.get((t or "")[:2]) or POS_BOX.get((t or "")[:1]) for t in tags]
    if all(b is not None for b in boxes) and len({id(b) for b in boxes}) == n:
        return boxes
    op = (layout or "").strip()[:1]
    if op == "⿰" and n == 2:
        return [L, R]
    if op == "⿱" and n == 2:
        return [T, B]
    if op == "⿲" and n == 3:
        return [(0.02, 0.10, 0.35, 0.90), (0.35, 0.10, 0.65, 0.90), (0.65, 0.10, 0.98, 0.90)]
    if op == "⿳" and n == 3:
        return [(0.10, 0.02, 0.90, 0.35), (0.10, 0.35, 0.90, 0.65), (0.10, 0.65, 0.90, 0.98)]
    if op in "⿴⿵⿶⿷⿸⿹⿺⿻" and n == 2:
        return [OUTER, INNER]
    if n == 2:
        return [L, R]
    if n == 3:
        if comps[0] == comps[1] == comps[2]:            # three identical radicals: one above two
            return [(0.28, 0.03, 0.72, 0.48), (0.03, 0.50, 0.48, 0.95), (0.52, 0.50, 0.97, 0.95)]
        return [L, (0.50, 0.03, 0.97, 0.50), (0.50, 0.50, 0.97, 0.97)]
    if n == 4:
        return [(0.03, 0.03, 0.50, 0.50), (0.50, 0.03, 0.97, 0.50),
                (0.03, 0.50, 0.50, 0.97), (0.50, 0.50, 0.97, 0.97)]
    w = 1.0 / n
    return [(0.02 + i * w, 0.15, min(0.98, (i + 1) * w), 0.85) for i in range(n)]


def compose(comps, boxes, rad_imgs):
    canvas = np.full((SIZE, SIZE), 255, dtype=np.uint8)
    for c, box in zip(comps, boxes):
        img = Image.open(rad_imgs[c]).convert("L")
        img = ImageOps.autocontrast(img)
        l, t, r, b = [int(v * SIZE) for v in box]
        bw, bh = r - l, b - t
        s = min(bw / img.width, bh / img.height)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))),
                         Image.BILINEAR)
        ox = l + (bw - img.width) // 2
        oy = t + (bh - img.height) // 2
        a = np.asarray(img)
        region = canvas[oy:oy + img.height, ox:ox + img.width]
        canvas[oy:oy + img.height, ox:ox + img.width] = np.minimum(region, a)
    return Image.fromarray(canvas)


# ------------------------------------------------------------------ IDS tree ----
IDC2 = set("⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻")
IDC3 = set("⿲⿳")
CIRCLED = re.compile(r"[①-⓿❶-➓]")
FONT_CANDIDATES = ["/System/Library/Fonts/Supplemental/Songti.ttc", "/System/Library/Fonts/Songti.ttc",
                   "/System/Library/Fonts/STHeiti Medium.ttc",
                   "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                   "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]


def tokenize(ids):
    s = CIRCLED.sub("", ids or "")
    toks, i = [], 0
    while i < len(s):
        m = ENTITY.match(s, i)
        if m:
            toks.append(m.group(0))
            i = m.end()
            continue
        if not s[i].isspace():
            toks.append(s[i])
        i += 1
    return toks


def parse_tree(ids):
    """Prefix IDS -> nested tree (operator, [children]) or a leaf token; a malformed IDS degrades to a flat row."""
    toks = tokenize(ids)
    pos = [0]

    def rec():
        if pos[0] >= len(toks):
            return None
        t = toks[pos[0]]
        pos[0] += 1
        if t in IDC2 or t in IDC3:
            n = 3 if t in IDC3 else 2
            ch = [rec() for _ in range(n)]
            return (t, [c for c in ch if c is not None])
        return t
    tree = rec()
    if pos[0] != len(toks):          # trailing tokens: flatten
        return ("⿰" if len(toks) <= 2 else "⿲", [x for x in toks if x not in IDC2 and x not in IDC3])
    return tree


def child_boxes(op, box, n):
    l, t, r, b = box
    w, h = r - l, b - t
    if op == "⿰":
        return [(l, t + .08 * h, l + .5 * w, b - .08 * h), (l + .5 * w, t + .08 * h, r, b - .08 * h)]
    if op == "⿱":
        return [(l + .08 * w, t, r - .08 * w, t + .5 * h), (l + .08 * w, t + .5 * h, r - .08 * w, b)]
    if op == "⿲":
        return [(l + i * w / 3, t + .08 * h, l + (i + 1) * w / 3, b - .08 * h) for i in range(3)]
    if op == "⿳":
        return [(l + .08 * w, t + i * h / 3, r - .08 * w, t + (i + 1) * h / 3) for i in range(3)]
    inner = (l + .28 * w, t + .30 * h, r - .28 * w, b - .26 * h)
    if op == "⿴":   # full surround
        return [box, inner]
    if op == "⿵":   # surround from above
        return [box, (l + .25 * w, t + .40 * h, r - .25 * w, b - .05 * h)]
    if op == "⿶":   # surround from below
        return [box, (l + .25 * w, t + .05 * h, r - .25 * w, b - .40 * h)]
    if op == "⿷":   # surround from left
        return [box, (l + .40 * w, t + .25 * h, r - .05 * w, b - .25 * h)]
    if op == "⿸":   # surround from upper left
        return [box, (l + .35 * w, t + .40 * h, r - .05 * w, b - .05 * h)]
    if op == "⿹":   # surround from upper right
        return [box, (l + .05 * w, t + .40 * h, r - .35 * w, b - .05 * h)]
    if op == "⿺":   # surround from lower left
        return [box, (l + .40 * w, t + .05 * h, r - .05 * w, b - .35 * h)]
    if op == "⿻":   # overlaid
        return [box, box]
    # fallback: equal columns
    return [(l + i * w / n, t, l + (i + 1) * w / n, b) for i in range(n)]


class LeafRenderer:
    def __init__(self, rad_imgs, font_path):
        self.rad_imgs = rad_imgs
        self.font_path = font_path
        self._font_cache = {}

    def font(self, px):
        if px not in self._font_cache:
            try:
                self._font_cache[px] = ImageFont.truetype(self.font_path, px) if self.font_path else None
            except OSError:
                self._font_cache[px] = None
        return self._font_cache[px]

    def paste(self, canvas, img, box):
        l, t, r, b = [int(v * SIZE) for v in box]
        bw, bh = max(1, r - l), max(1, b - t)
        s = min(bw / img.width, bh / img.height)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.BILINEAR)
        ox, oy = l + (bw - img.width) // 2, t + (bh - img.height) // 2
        a = np.asarray(img)
        region = canvas[oy:oy + img.height, ox:ox + img.width]
        canvas[oy:oy + img.height, ox:ox + img.width] = np.minimum(region, a)

    def render_oracle(self, canvas, radical, box):
        img = ImageOps.autocontrast(Image.open(self.rad_imgs[radical]).convert("L"))
        self.paste(canvas, img, box)

    def render_modern(self, canvas, token, box):
        """A leaf without an oracle ancestor is drawn in its modern shape; entity tokens are left blank."""
        f = self.font(256)
        if f is None or ENTITY.match(token):
            return False
        im = Image.new("L", (320, 320), 255)
        ImageDraw.Draw(im).text((160, 160), token, fill=0, font=f, anchor="mm")
        bbox = ImageOps.invert(im).getbbox()
        if not bbox:
            return False
        self.paste(canvas, im.crop(bbox), box)
        return True


def render_mapping(mapping, ids, renderer, canvas, box, stats):
    """Draw a leaf mapping (aligned with the leaves of `ids`) into `box`, recursing along the IDS tree."""
    tree = parse_tree(ids)
    leaves_iter = iter(mapping)

    def rec(node, bx):
        if isinstance(node, tuple):
            op, ch = node
            for c, cb in zip(ch, child_boxes(op, bx, len(ch))):
                rec(c, cb)
            return
        rec_m = next(leaves_iter, None)
        if rec_m is None:
            return
        if rec_m["rule"] == "expand":
            render_mapping(rec_m["children"], rec_m.get("ids", ""), renderer, canvas, bx, stats)
        elif rec_m.get("oracle_seq") and len(rec_m["oracle_seq"]) >= 2 \
                and all(o in renderer.rad_imgs for o in rec_m["oracle_seq"]):
            # a leaf traced to two ancestors (辶 -> 彳 + 止): stack them inside the leaf slot
            for o, sb in zip(rec_m["oracle_seq"], child_boxes("⿱", bx, len(rec_m["oracle_seq"]))):
                renderer.render_oracle(canvas, o, sb)
                stats["oracle_leaves"] += 1
        elif rec_m.get("oracle") and rec_m["oracle"] in renderer.rad_imgs:
            renderer.render_oracle(canvas, rec_m["oracle"], bx)
            stats["oracle_leaves"] += 1
        else:
            ok = renderer.render_modern(canvas, rec_m["modern"], bx)
            stats["fallback_leaves" if ok else "blank_leaves"] += 1
    rec(tree, box)


def compose_ids(ids, mapping, renderer):
    canvas = np.full((SIZE, SIZE), 255, dtype=np.uint8)
    stats = {"oracle_leaves": 0, "fallback_leaves": 0, "blank_leaves": 0}
    render_mapping(mapping, ids,
                   renderer, canvas, (0.04, 0.04, 0.96, 0.96), stats)
    return Image.fromarray(canvas), stats


# ------------------------------------------------------------------ synthesizer ----
class GlyphSynthesizer:
    """Synthesizes the oracle glyph(s) of a knowledge-base entry.

    images       {radical: path of its exemplar image}
    inverse      Atlas⁻¹ (radevo.atlas.AtlasInverse); needed only for entries without an expert record
    modern_ids   {character: {"ids", "components"}}; needed only for those entries
    """

    def __init__(self, images, inverse=None, modern_ids=None, font=None):
        self.images, self.inverse, self.modern_ids = images, inverse, modern_ids or {}
        font = font or next((f for f in FONT_CANDIDATES if os.path.exists(f)), None)
        self.renderer = LeafRenderer(self.images, font)

    def synthesize(self, entry):
        """Returns the synthesized glyphs (PIL images) of one entry; empty if it cannot be composed."""
        if entry["tier"] == "oracle":
            radicals = entry["components"]
            if not radicals or any(r not in self.images for r in radicals):
                return []
            return [compose(radicals, slot_boxes(radicals, entry.get("layout"), entry.get("positions_note")),
                            self.images)]
        translations = back_translations(self.inverse, entry["char"], self.modern_ids,
                                         alternatives=entry["tier"] == "held-out")
        return [compose_ids(entry["ids"], mapping, self.renderer)[0] for _, mapping in translations]

"""augment.py — training-time augmentation of the Radical Discovery model.

Free-form deformation
    A coarse grid of control points receives small random offsets; the offsets are upsampled to a dense
    displacement field and the image is resampled through it. Strokes bend locally while the arrangement of
    the radicals is kept.

Pseudo-character synthesis
    Radical exemplar images are pasted into the slots of a randomised layout, which yields a pseudo-character
    with known radical labels. Radicals are drawn with inverse-frequency weights; with probability `single_p`
    the pseudo-character shows a single radical (single-radical supervision) and with probability `repeat_p`
    the same radical fills every slot of the layout. The composed image is passed through one free-form
    deformation.
"""
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from radevo import data

_EXT = (".png", ".jpg", ".jpeg")


# ----------------------------------------------------------------------------- free-form deformation
@torch.no_grad()
def ffd_batch(imgs: torch.Tensor, grid: int = 5, max_offset_frac: float = 0.08,
              generator: torch.Generator = None) -> torch.Tensor:
    """Free-form deformation of a batch of images.

    imgs             [B, C, H, W] float in [0, 1]
    grid             control points per side (grid x grid)
    max_offset_frac  largest control-point offset, as a fraction of the normalised coordinate range [-1, 1]
    Returns [B, C, H, W].
    """
    B, C, H, W = imgs.shape
    dev = imgs.device
    # Independent control-point offsets per image, [B, 2, grid, grid] in [-f, f].
    disp = (torch.rand(B, 2, grid, grid, device=dev, generator=generator) * 2 - 1) * max_offset_frac
    # Dense displacement field [B, 2, H, W]; bicubic upsampling keeps it smooth.
    disp = F.interpolate(disp, size=(H, W), mode="bicubic", align_corners=True)
    # Identity sampling grid (order: x, y).
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, H, device=dev),
        torch.linspace(-1, 1, W, device=dev),
        indexing="ij",
    )
    base = torch.stack([xs, ys], dim=0).unsqueeze(0).expand(B, -1, -1, -1)  # [B, 2, H, W]
    samp = (base + disp).permute(0, 2, 3, 1)  # [B, H, W, 2]
    out = F.grid_sample(imgs, samp, mode="bilinear", padding_mode="border", align_corners=True)
    return out.clamp(0, 1)


def pil_to_tensor(img: Image.Image, size: int = 224) -> torch.Tensor:
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # [3, H, W]


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def ffd_augment_pil(img: Image.Image, n: int = 20, size: int = 224,
                    grid: int = 5, max_offset_frac: float = 0.08,
                    seed: int = None) -> list:
    """n free-form deformations of one PIL image (resized to size x size), as PIL images."""
    t = pil_to_tensor(img, size=size).unsqueeze(0).expand(n, -1, -1, -1).contiguous()
    g = None
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
    out = ffd_batch(t, grid=grid, max_offset_frac=max_offset_frac, generator=g)
    return [tensor_to_pil(out[i]) for i in range(n)]


# ----------------------------------------------------------------------------- pseudo-character synthesis
# Layouts: one slot (x0, y0, x1, y1) per radical, in fractions of the canvas. The ideographic description
# character of each layout is given in the trailing comment.
TEMPLATES = {
    "left_right":               [(0.02, 0.06, 0.49, 0.94), (0.51, 0.06, 0.98, 0.94)],                            # ⿰
    "top_bottom":               [(0.06, 0.02, 0.94, 0.49), (0.06, 0.51, 0.94, 0.98)],                            # ⿱
    "left_middle_right":        [(0.01, 0.12, 0.33, 0.88), (0.34, 0.12, 0.66, 0.88), (0.67, 0.12, 0.99, 0.88)],  # ⿲
    "top_middle_bottom":        [(0.12, 0.01, 0.88, 0.33), (0.12, 0.34, 0.88, 0.66), (0.12, 0.67, 0.88, 0.99)],  # ⿳
    "surround_from_above":      [(0.00, 0.00, 1.00, 0.72), (0.26, 0.36, 0.74, 0.96)],                            # ⿵
    "surround_from_left":       [(0.00, 0.00, 0.72, 1.00), (0.36, 0.24, 0.96, 0.76)],                            # ⿷
    "surround_from_below":      [(0.00, 0.28, 1.00, 1.00), (0.26, 0.04, 0.74, 0.64)],                            # ⿶
    "surround_from_right":      [(0.28, 0.00, 1.00, 1.00), (0.04, 0.24, 0.64, 0.76)],                            # ⿼
    "surround_from_upper_left":  [(0.00, 0.00, 0.62, 0.62), (0.40, 0.40, 1.00, 1.00)],                           # ⿸
    "surround_from_lower_left":  [(0.00, 0.40, 0.62, 1.00), (0.40, 0.00, 1.00, 0.60)],                           # ⿺
    "surround_from_upper_right": [(0.40, 0.00, 1.00, 0.60), (0.00, 0.40, 0.62, 1.00)],                           # ⿹
    "surround_from_lower_right": [(0.40, 0.40, 1.00, 1.00), (0.00, 0.00, 0.62, 0.62)],                           # ⿽
    "full_surround":            [(0.00, 0.00, 1.00, 1.00), (0.30, 0.30, 0.70, 0.70)],                            # ⿴
    "overlaid":                 [(0.08, 0.08, 0.92, 0.92), (0.16, 0.16, 0.84, 0.84)],                            # ⿻
    "single":                   [(0.12, 0.12, 0.88, 0.88)],   # one radical; used by single-radical supervision only
}
# Sampling weights of the layouts ("single" is not sampled here). Left-right and top-bottom dominate.
WEIGHTS = {
    "left_right": 34, "top_bottom": 30, "left_middle_right": 8, "top_middle_bottom": 6,
    "surround_from_above": 4, "surround_from_left": 3, "surround_from_below": 2, "surround_from_right": 2,
    "surround_from_upper_left": 3, "surround_from_lower_left": 3, "surround_from_upper_right": 2,
    "surround_from_lower_right": 1,
    "full_surround": 1, "overlaid": 1,
}
# Layouts used when one radical is repeated in every slot, with their sampling weights.
REPEAT_TEMPLATES = ["left_right", "top_bottom", "left_middle_right", "top_middle_bottom"]
REPEAT_WEIGHTS = [3, 3, 1, 1]


def _load_glyph(path):
    """Grey-scale exemplar with dark strokes on a light background (bright-on-dark images are inverted),
    contrast-stretched so that exemplars from different sources share one dynamic range."""
    a = np.array(Image.open(path).convert("L"))
    if a.mean() < 128:
        a = 255 - a
    return ImageOps.autocontrast(Image.fromarray(a), cutoff=2)


def compose(label_paths, template, size, rng, jitter=0.05):
    """Paste the exemplars `label_paths` into the slots of `template` on a white size x size canvas.
    Every slot is jittered and its exemplar rescaled to 0.9-1.15 of the slot, so radicals may touch or
    leave their slot slightly. Returns (image, [x0, y0, x1, y1] box of every pasted radical)."""
    slots = TEMPLATES[template]
    canvas = np.full((size, size), 255, np.uint8)
    boxes = []
    for path, slot in zip(label_paths, slots):
        x0, y0, x1, y1 = slot
        x0 = min(max(x0 + (rng.random() * 2 - 1) * jitter, 0.0), 0.9)
        y0 = min(max(y0 + (rng.random() * 2 - 1) * jitter, 0.0), 0.9)
        bw = max(2, int((x1 - x0) * size)); bh = max(2, int((y1 - y0) * size))
        g = _load_glyph(path)
        rw, rh = g.size
        sc = min(bw / rw, bh / rh) * (0.9 + 0.25 * rng.random())
        nw = max(2, min(int(rw * sc), size)); nh = max(2, min(int(rh * sc), size))
        g = g.resize((nw, nh), Image.BILINEAR)
        px = max(0, min(int(x0 * size) + max(0, (bw - nw) // 2), size - nw))
        py = max(0, min(int(y0 * size) + max(0, (bh - nh) // 2), size - nh))
        ga = np.array(g)
        reg = canvas[py:py + nh, px:px + nw]
        h2, w2 = reg.shape
        canvas[py:py + nh, px:px + nw] = np.minimum(reg, ga[:h2, :w2])
        boxes.append([px, py, px + nw, py + nh])
    return Image.fromarray(canvas), boxes


class SyntheticComposer:
    """On-the-fly pseudo-character synthesis: sample(rng) -> (PIL "L" image, radical labels, boxes).

    restrict   radicals that may be used (the label space of the recognizer)
    size       side of the synthesized image
    single_p   > 0: radicals are drawn with inverse-frequency weights and, with this probability, the
               pseudo-character shows a single radical; 0: radicals are drawn uniformly
    repeat_p   with this probability one radical fills every slot of the layout (only when single_p > 0)
    """

    def __init__(self, restrict, size=224, single_p=0.0, repeat_p=0.0):
        self.sources = dict(data.radical_images())          # {radical: exemplar image}
        # Exemplars whose file is missing are dropped up front.
        stale = [l for l, p in self.sources.items() if not os.path.exists(p)]
        for l in stale:
            self.sources.pop(l)
        if stale:
            print(f"[synth][warn] dropped {len(stale)} radicals whose exemplar file is missing: {stale[:8]}")
        allowed = set(restrict)
        pool = [l for l in self.sources if l in allowed]
        self.pool = pool
        self.size = size
        self.single_p = single_p
        self.repeat_p = repeat_p
        self.tmpl = list(WEIGHTS)
        self.tmpl_w = [WEIGHTS[t] for t in self.tmpl]
        # Inverse-frequency weights 1 / sqrt(frequency): rare radicals are drawn more often.
        freq = self._load_freq()
        self.weights = [1.0 / (freq.get(l, 1) ** 0.5) for l in pool]

    def _load_freq(self):
        """Number of occurrences of each radical over the 1,781 annotated characters."""
        return Counter(r for e in data.knowledge_base("oracle")[0] for r in e["components"])

    def _wsample(self, k, rng):
        """k distinct radicals drawn with the inverse-frequency weights."""
        pool, w = list(self.pool), list(self.weights)
        out = []
        for _ in range(min(k, len(pool))):
            i = rng.choices(range(len(pool)), weights=w, k=1)[0]
            out.append(pool.pop(i))
            w.pop(i)
        return out

    def _render(self, paths, t, rng):
        img, boxes = compose(paths, t, self.size, rng)
        img = ffd_augment_pil(img, n=1, seed=rng.randint(0, 10 ** 6))[0].convert("L")
        return img, boxes

    def sample(self, rng):
        """One pseudo-character. A missing exemplar file triggers a warning and a new draw (three attempts)."""
        last = None
        for attempt in range(3):
            try:
                return self._sample_once(rng)
            except FileNotFoundError as e:
                last = e
                print(f"[synth][warn] exemplar file missing, drawing again {attempt + 1}/3: {e}", flush=True)
        raise last

    def _sample_once(self, rng):
        if self.single_p > 0:
            if rng.random() < self.single_p:           # single-radical supervision
                label = self._wsample(1, rng)[0]
                img, boxes = self._render([self.sources[label]], "single", rng)
                return img, [label], boxes
            if self.repeat_p > 0 and rng.random() < self.repeat_p:   # one radical in every slot
                t = rng.choices(REPEAT_TEMPLATES, weights=REPEAT_WEIGHTS, k=1)[0]
                n = len(TEMPLATES[t])
                label = self._wsample(1, rng)[0]
                labels = [label] * n
                img, boxes = self._render([self.sources[label]] * n, t, rng)
                return img, labels, boxes
            t = rng.choices(self.tmpl, weights=self.tmpl_w, k=1)[0]
            labels = self._wsample(min(len(TEMPLATES[t]), len(self.pool)), rng)
        else:                                          # uniform sampling of the radicals
            t = rng.choices(self.tmpl, weights=self.tmpl_w, k=1)[0]
            labels = rng.sample(self.pool, min(len(TEMPLATES[t]), len(self.pool)))
        paths = [self.sources[l] for l in labels]
        img, boxes = self._render(paths, t, rng)
        return img, labels, boxes

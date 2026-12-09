"""Coarse localisation of detected radicals.

The recognizer is never supervised for location, but the query of each radical attends to the strokes that
belong to it. The cosine between a radical's query embedding and the patch features gives a 16×16 map; its
peaks are reduced to nine-cell positions, which the auditor compares with the annotated positions of candidates.
"""
import numpy as np
import torch
import torch.nn.functional as F

CELLS = ["左上", "上", "右上", "左", "中", "右", "左下", "下", "右下"]      # the vocabulary of the placement notes
CELLS_EN = dict(zip(CELLS, ["top-left", "top", "top-right", "left", "center", "right",
                            "bottom-left", "bottom", "bottom-right"]))


def cell(cx, cy, g=16):
    col = 0 if cx < g / 3 else (2 if cx > 2 * g / 3 else 1)
    row = 0 if cy < g / 3 else (2 if cy > 2 * g / 3 else 1)
    return CELLS[row * 3 + col]


@torch.no_grad()
def attention_map(model, patches, radical):
    """patches: [N, D] L2-normalised patch features of one glyph; radical: column index. Returns [g, g]."""
    query = F.normalize(model.head.queries[radical], dim=-1)
    g = int(round(patches.shape[0] ** 0.5))
    return (patches @ query).reshape(g, g).cpu().numpy()


def _peaks(weights, g):
    """Main peak of a map, plus a second one if it is strong and distant (a radical written twice)."""
    py, px = np.unravel_index(np.argmax(weights), weights.shape)
    rest = weights.copy()
    rest[max(0, py - 3):min(g, py + 4), max(0, px - 3):min(g, px + 4)] = 0
    qy, qx = np.unravel_index(np.argmax(rest), rest.shape)
    points = [(float(px), float(py))]
    if rest[qy, qx] >= 0.45 * weights[py, px] and (qx - px) ** 2 + (qy - py) ** 2 >= 16:
        points.append((float(qx), float(qy)))
    return points


def radical_positions(model, patches_per_image, probs_per_image, radical_names, top=8):
    """Nine-cell position of the `top` most probable radicals of a query, pooled over its images.
    A radical whose peaks split into two distant clusters is reported at both cells, e.g. '左+右'."""
    g = int(round(patches_per_image[0].shape[0] ** 0.5))
    points = {}
    for patches, probs in zip(patches_per_image, probs_per_image):
        for c in np.argsort(-probs)[:top].tolist():
            m = attention_map(model, patches, c)
            w = np.clip(m - m.mean(), 0, None) ** 2
            if w.sum() >= 1e-6:
                points.setdefault(c, []).extend(_peaks(w, g))
    out = {}
    for c in np.argsort(-np.mean(probs_per_image, axis=0))[:top].tolist():
        pts = points.get(c)
        if not pts:
            continue
        arr = np.array(pts)
        if len(arr) >= 2:
            d = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
            i, j = np.unravel_index(np.argmax(d), d.shape)
            if d[i, j] >= 4.0:
                a, b = arr[i], arr[j]
                near_a = np.array([p for p in arr if np.linalg.norm(p - a) <= np.linalg.norm(p - b)])
                near_b = np.array([p for p in arr if np.linalg.norm(p - a) > np.linalg.norm(p - b)])
                if min(len(near_a), len(near_b)) >= max(2, len(arr) // 4):
                    ca, cb = cell(*near_a.mean(0), g), cell(*near_b.mean(0), g)
                    out[radical_names[c]] = ca if ca == cb else f"{ca}+{cb}"
                    continue
        out[radical_names[c]] = cell(*arr.mean(0), g)
    return out

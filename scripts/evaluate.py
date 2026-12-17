"""Zero-shot decipherment evaluation.

For every query the pipeline runs the first two stages of the framework:
  1. radical discovery     posteriors of the recognizer over the 346 radicals, optionally averaged over
                           `--views` free-form-deformed views of the glyph
  2. CMS ranking           Composition Matching Score against every entry of the candidate list (Eq. 3);
                           the best entries form the CMS shortlist
     glyph verification    each shortlisted candidate's oracle glyph is synthesized (Eq. 4), compared with the
                           query by the verifier ψ (Eq. 5) and fused, s = (1-β)·CMS + β·glyph (Eq. 6)
A prediction is correct if it falls in the variant-writing group of the ground truth.

Queries are evaluated at two granularities in the same run:
  character   the rubbings of one test character are pooled into a single query
              (radical posteriors and ψ embeddings are averaged over them)
  image       every rubbing is a query of its own

Usage:
  python scripts/evaluate.py --dataset hust
  python scripts/evaluate.py --dataset evobc
  python scripts/evaluate.py --dataset hust --candidates full       # rank the full two-tier inventory
  python scripts/evaluate.py --dataset hust --strict                # withhold test-class oracle annotations
  python scripts/evaluate.py --dataset hust --paper-annotations     # the annotation revision used in the paper
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radevo import CHECKPOINTS, EVOBC, HUST_OBC, data  # noqa: E402
from radevo.augment import ffd_batch  # noqa: E402
from radevo.cms import make_ranker  # noqa: E402
from radevo.fusion import POOL, rerank  # noqa: E402
from radevo.models import IMAGE_SIZE, load_recognizer, load_verifier, pick_device, radical_logits  # noqa: E402
from radevo.synthesis import GlyphSynthesizer  # noqa: E402
from radevo.verify import GlyphVerifier  # noqa: E402

K_LIST = (1, 5, 10, 50, 100, 500)


class Glyphs(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return {"x": transforms.functional.to_tensor(im), "i": i}


@torch.no_grad()
def radical_posteriors(model, paths, processor, device, batch_size, views=1, seed=0):
    """Stage 1. Returns [N, n_radicals] presence probabilities; with views > 1 each glyph is also passed
    through views-1 free-form deformations and the posteriors are averaged."""
    norm = transforms.Normalize(processor.image_mean, processor.image_std)
    gen = torch.Generator(device=device).manual_seed(seed) if views > 1 else None

    def presence(x):
        return torch.sigmoid(radical_logits(model, norm(x)))

    probs = None
    for batch in DataLoader(Glyphs(paths), batch_size=batch_size, num_workers=4, pin_memory=True):
        x = batch["x"].to(device, non_blocking=True)
        p = presence(x)
        for _ in range(views - 1):
            p = p + presence(ffd_batch(x, generator=gen))
        p = p / views if views > 1 else p
        if probs is None:
            probs = np.zeros((len(paths), p.size(1)), dtype=np.float32)
        probs[batch["i"].numpy()] = p.cpu().numpy()
    return probs


def rank_of(ranked, truth, groups):
    """0-based rank of the ground truth (any member of its variant group counts); None if absent."""
    g = groups.get(truth)
    for i, c in enumerate(ranked):
        if c == truth or (g is not None and groups.get(c) == g):
            return i
    return None


def class_rank_of(ranked, truth, groups):
    """Rank counted over classes: the entries of one variant group occupy a single position."""
    target, seen, pos = groups.get(truth, truth), set(), 0
    for c in ranked:
        g = groups.get(c, c)
        if g in seen:
            continue
        if g == target:
            return pos
        seen.add(g)
        pos += 1
    return None


def hit_rates(ranks):
    n = max(len(ranks), 1)
    return {f"T{k}": sum(1 for r in ranks if r is not None and r < k) / n for k in K_LIST}


def score(pools, truths, groups, verifier=None, queries=None, beta=None):
    """Hit rates over ranked pools; with a verifier the head of each pool is re-ranked first."""
    ranks, ranks_cls = [], []
    for j, (pool, truth) in enumerate(zip(pools, truths)):
        cands = [c for c, _ in pool]
        if verifier is not None and cands:
            sims = [verifier.similarity(queries[j], c) for c in cands[:POOL]]
            cands = rerank(cands, [s for _, s in pool], sims, beta)
        ranks.append(rank_of(cands, truth, groups))
        ranks_cls.append(class_rank_of(cands, truth, groups))
    return hit_rates(ranks), hit_rates(ranks_cls), ranks, ranks_cls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="hust", choices=["hust", "evobc"])
    ap.add_argument("--candidates", default="oracle", choices=["oracle", "full"],
                    help="candidate list: the 1,781 oracle-tier entries, or the full two-tier inventory")
    ap.add_argument("--strict", action="store_true",
                    help="withhold the oracle annotations of the test classes (they are reached through Atlas⁻¹ only)")
    ap.add_argument("--paper-annotations", action="store_true",
                    help="use the placement notes of 34 characters as they stood for the experiments of the paper "
                         "(they were reconciled with the radical sequences afterwards)")
    ap.add_argument("--recognizer", default=str(CHECKPOINTS / "recognizer"))
    ap.add_argument("--verifier", default=str(CHECKPOINTS / "verifier" / "best.pt"),
                    help="ψ checkpoint; pass an empty string to evaluate CMS ranking alone")
    ap.add_argument("--betas", default="0,0.8,1.0", help="fusion weights β to report (the paper uses 0.8)")
    ap.add_argument("--views", type=int, default=1, help="views per query glyph (1 = the glyph itself)")
    ap.add_argument("--ffd-seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--limit-classes", type=int, default=0, help="evaluate only the first N test classes (smoke test)")
    ap.add_argument("--device", default="auto", help="auto, cuda:N, mps or cpu")
    ap.add_argument("--output", default=None, help="write metrics and per-character ranks to this JSON file")
    args = ap.parse_args()
    device = pick_device(args.device)

    split, groups, images = data.split(), data.variant_groups(), data.images(args.dataset)
    test = list(split["unseen"])
    if args.limit_classes:
        test = sorted(test)[:args.limit_classes]
    items = [(ch, p) for ch in test for p in images.get(ch, [])]
    found = sum(Path(p).exists() for _, p in items)
    if found < max(len(items), 1):
        folder, variable = (HUST_OBC, "HUST_OBC_ROOT") if args.dataset == "hust" else (EVOBC, "EVOBC_ROOT")
        raise SystemExit(f"{found} of {len(items)} test images found under {folder}: "
                         f"set {variable} to the benchmark folder")
    chars, paths = [c for c, _ in items], [p for _, p in items]
    by_char = defaultdict(list)
    for i, ch in enumerate(chars):
        by_char[ch].append(i)
    entries, radical_index, inverse = data.knowledge_base(args.candidates, args.strict, args.paper_annotations)
    print(f"[data] {args.dataset}: {len(by_char)} test classes, {len(items)} images | candidate list: "
          f"{args.candidates}{' (strict)' if args.strict else ''}, {len(entries)} entries"
          f"{' | annotation revision of the paper' if args.paper_annotations else ''}")

    # ---- 1. radical discovery
    t0 = time.time()
    model, radical_names, processor = load_recognizer(args.recognizer, device)
    probs = radical_posteriors(model, paths, processor, device, args.batch_size, args.views, args.ffd_seed)
    print(f"[discovery] {len(paths)} images, views={args.views}, {time.time() - t0:.0f}s")

    # ---- 2. CMS ranking: one shortlist per query
    rank = make_ranker(entries, radical_index)
    pools_img = [rank(probs[i], radical_names) for i in range(len(items))]
    char_list = list(by_char)
    pools_char = [rank(probs[by_char[ch]].mean(0), radical_names) for ch in char_list]
    cms_img, cms_img_cls, _, _ = score(pools_img, chars, groups)
    cms_char, cms_char_cls, r_char, r_char_cls = score(pools_char, char_list, groups)

    # ---- glyph synthesis and verification, for shortlisted candidates only
    fusion = {k: {} for k in ("char", "char_class", "image", "image_class")}
    per_char = [{"char": ch, "n_img": len(by_char[ch]), "gt_rank": r_char[j], "gt_rank_class": r_char_cls[j],
                 "top5": [c for c, _ in pools_char[j][:5]], "fused_rank": {}, "fused_rank_class": {},
                 "pool": pools_char[j]} for j, ch in enumerate(char_list)]
    if args.verifier:
        t0 = time.time()
        synthesizer = GlyphSynthesizer(data.radical_images(), inverse, data.modern_ids() if inverse else None)
        verifier = GlyphVerifier(load_verifier(args.verifier, device), synthesizer, processor, device, args.batch_size)
        q = verifier.embed_queries(paths)
        q_img = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        q_char = []
        for ch in char_list:
            v = q[by_char[ch]].mean(0)
            q_char.append(v / (np.linalg.norm(v) + 1e-9))
        entry = {e["char"]: e for e in entries}
        shortlisted = sorted({c for pool in pools_char + pools_img for c, _ in pool[:POOL]})
        n_glyphs = verifier.prepare([entry[c] for c in shortlisted])
        print(f"[verification] {len(shortlisted)} shortlisted candidates, {n_glyphs} glyphs synthesized, "
              f"{time.time() - t0:.0f}s")
        for beta in (float(b) for b in args.betas.split(",")):
            m, mc, r, rc = score(pools_char, char_list, groups, verifier, q_char, beta)
            fusion["char"][str(beta)], fusion["char_class"][str(beta)] = m, mc
            for pc, a, b in zip(per_char, r, rc):
                pc["fused_rank"][str(beta)], pc["fused_rank_class"][str(beta)] = a, b
            m, mc, _, _ = score(pools_img, chars, groups, verifier, q_img, beta)
            fusion["image"][str(beta)], fusion["image_class"][str(beta)] = m, mc

    # ---- report
    def row(name, m):
        print(f"  {name:<22}" + " ".join(f"T{k}={m[f'T{k}']:.3f}" for k in K_LIST))

    for title, n, cms, cms_cls, key in (("character-level queries", len(char_list), cms_char, cms_char_cls, "char"),
                                        ("image-level queries", len(items), cms_img, cms_img_cls, "image")):
        print(f"\n[{title}, n={n}]")
        row("CMS", cms)
        for b, m in fusion[key].items():
            row(f"CMS + glyph (β={b})", m)
        row("CMS, by class", cms_cls)
        for b, m in fusion[key + "_class"].items():
            row(f"β={b}, by class", m)

    if args.output:
        out = {"config": vars(args), "n_image": len(items), "n_char": len(char_list),
               "image": cms_img, "char": cms_char, "image_class": cms_img_cls, "char_class": cms_char_cls,
               "glyph_fusion": fusion["char"] or None, "glyph_fusion_class": fusion["char_class"] or None,
               "glyph_fusion_image": fusion["image"] or None,
               "glyph_fusion_image_class": fusion["image_class"] or None, "per_char": per_char}
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.output, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n[saved] {args.output}")


if __name__ == "__main__":
    main()

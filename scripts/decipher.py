"""Decipher glyph images with the three stages of the framework, in one pass:

  1. radical discovery                    the recognizer predicts which radicals are present and where
  2. compositional hypothesis generation  CMS ranks the knowledge base; for the shortlist, candidate glyphs are
                                          synthesized, compared with the query by the verifier and fused
  3. interpretable decipherment (--audit) a frozen LLM audits the evidence card and returns a verdict

Every image is a query of its own; with --pool all given images are treated as rubbings of one character and
pooled into a single query. For each query the script prints the detected radicals with their coarse
positions, the best candidates and, with --audit, the verdict of the auditor.

Usage:
  python scripts/decipher.py glyph.png
  python scripts/decipher.py rubbings/ --pool --candidates full
  python scripts/decipher.py --examples --audit --report report.json     # needs LLM_API_KEY and LLM_MODEL
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radevo import CHECKPOINTS, data  # noqa: E402
from radevo.cms import make_ranker  # noqa: E402
from radevo.fusion import BETA, POOL, fused_scores  # noqa: E402
from radevo.localize import CELLS_EN, radical_positions  # noqa: E402
from radevo.models import IMAGE_SIZE, load_recognizer, load_verifier, patch_features, pick_device  # noqa: E402
from radevo.synthesis import GlyphSynthesizer  # noqa: E402
from radevo.verify import GlyphVerifier  # noqa: E402

IMAGE_EXT = (".png", ".jpg", ".jpeg")


def collect(paths):
    out = []
    for p in map(Path, paths):
        out += sorted(str(f) for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT) if p.is_dir() else [str(p)]
    return out


@torch.no_grad()
def perceive(model, processor, path, device):
    """One glyph -> (radical posteriors [n_radicals], L2-normalised patch features [N, D])."""
    norm = transforms.Normalize(processor.image_mean, processor.image_std)
    im = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    x = norm(transforms.functional.to_tensor(im)).unsqueeze(0).to(device)
    patches = patch_features(model, x)[0]
    probs = torch.sigmoid(model(x)[0])[0]
    return probs.cpu().numpy(), patches


def english(position):
    return "+".join(CELLS_EN.get(p, p) for p in position.split("+"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="glyph images or folders of glyph images")
    ap.add_argument("--examples", action="store_true",
                    help="decipher the 30 undeciphered HUST-OBC glyphs used as case studies in the paper "
                         "(dataset/splits/undeciphered_30.json), read from the HUST-OBC download")
    ap.add_argument("--pool", action="store_true", help="treat all images as rubbings of one character")
    ap.add_argument("--candidates", default="oracle", choices=["oracle", "full"],
                    help="candidate list: the 1,781 oracle-tier entries, or the full two-tier inventory")
    ap.add_argument("--beta", type=float, default=BETA, help="fusion weight of the glyph similarity")
    ap.add_argument("--top", type=int, default=10, help="candidates to print")
    ap.add_argument("--recognizer", default=str(CHECKPOINTS / "recognizer"))
    ap.add_argument("--verifier", default=str(CHECKPOINTS / "verifier" / "best.pt"))
    ap.add_argument("--audit", action="store_true", help="run the auditing stage on the evidence cards")
    ap.add_argument("--cards", default=None, help="write the evidence cards (JSON) here")
    ap.add_argument("--report", default=None, help="with --audit: write the decipherment reports (JSON) here")
    ap.add_argument("--save-glyphs", default=None, help="save the synthesized glyph of the printed candidates here")
    ap.add_argument("--device", default="auto", help="auto, cuda:N, mps or cpu")
    args = ap.parse_args()
    device = pick_device(args.device)

    paths = collect(args.images) + (data.undeciphered_examples() if args.examples else [])
    if not paths:
        ap.error("no glyph images: pass image files or folders, or --examples with HUST-OBC in place")
    queries = [("pooled", paths)] if args.pool else [(Path(p).stem, [p]) for p in paths]
    entries, radical_index, inverse = data.knowledge_base(args.candidates)
    entry = {e["char"]: e for e in entries}
    rank = make_ranker(entries, radical_index)
    model, radical_names, processor = load_recognizer(args.recognizer, device)
    synthesizer = GlyphSynthesizer(data.radical_images(), inverse, data.modern_ids() if inverse else None)
    verifier = GlyphVerifier(load_verifier(args.verifier, device), synthesizer, processor, device)

    cards = []
    for qid, imgs in queries:
        seen = [perceive(model, processor, p, device) for p in imgs]
        probs = np.mean([p for p, _ in seen], axis=0)
        positions = radical_positions(model, [f for _, f in seen], [p for p, _ in seen], radical_names)
        order = np.argsort(-probs)
        detected = [(radical_names[j], float(probs[j])) for j in order[:8] if probs[j] >= 0.30] or \
                   [(radical_names[j], float(probs[j])) for j in order[:3]]

        pool = rank(probs, radical_names, k=POOL)                      # CMS shortlist
        chars, cms_scores = [c for c, _ in pool], [s for _, s in pool]
        verifier.prepare([entry[c] for c in chars])                    # synthesize glyphs of the shortlist
        q = verifier.embed_queries(imgs).mean(0)
        q = q / (np.linalg.norm(q) + 1e-9)
        sims = [verifier.similarity(q, c) for c in chars]
        fused = fused_scores(cms_scores, sims, args.beta) if chars else np.zeros(0)
        ranked = [int(i) for i in np.argsort(-fused)]

        print(f"\n=== {qid} ({len(imgs)} image{'s' if len(imgs) > 1 else ''})")
        print("  radicals: " + "  ".join(f"{r} {p:.2f} @{english(positions.get(r, '?'))}" for r, p in detected))
        for n, i in enumerate(ranked[:args.top], 1):
            e = entry[chars[i]]
            sim = "  -  " if sims[i] is None else f"{sims[i]:.3f}"
            print(f"  {n:>2}. {chars[i]}  [{e['tier']:<6}] {' '.join(e['components']):<14} "
                  f"CMS {cms_scores[i]:.3f}  glyph {sim}  fused {fused[i]:.3f}")
        if args.save_glyphs:
            out = Path(args.save_glyphs) / qid
            out.mkdir(parents=True, exist_ok=True)
            for n, i in enumerate(ranked[:args.top], 1):
                for k, glyph in enumerate(synthesizer.synthesize(entry[chars[i]])):
                    glyph.save(out / f"{n:02d}_{format(ord(chars[i]), 'x')}{'' if not k else f'_{k}'}.png")
        cards.append({
            "id": qid, "images": imgs,
            "radicals": [{"radical": radical_names[j], "p": round(float(probs[j]), 4),
                          "position": positions.get(radical_names[j], "")} for j in order[:8]],
            "candidates": [{"char": chars[i], "tier": entry[chars[i]]["tier"],
                            "radicals": entry[chars[i]]["components"],
                            "layout": entry[chars[i]].get("layout", ""),
                            "placement": entry[chars[i]].get("positions_note", ""),
                            "ids": entry[chars[i]].get("ids", ""),
                            "cms": round(cms_scores[i], 4),
                            "glyph": None if sims[i] is None else round(sims[i], 4),
                            "score": round(float(fused[i]), 4)} for i in ranked[:20]]})
    if args.cards:
        Path(args.cards).parent.mkdir(parents=True, exist_ok=True)
        json.dump(cards, open(args.cards, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n[cards] {len(cards)} evidence cards -> {args.cards}")
    if args.audit:
        from radevo.audit import audit_cards, summary
        report = audit_cards(cards)
        print("\n=== audit")
        for r in report["results"]:
            note = r["error"] if r["verdict"] == "ERROR" else r["diagnosis"] or "no diagnosis"
            print(f"  {r['id']}: {r['verdict']:<6} leading {r['leading']}  ({note})")
        print(f"[audit] {summary(report['results'])}")
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            json.dump(report, open(args.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[report] -> {args.report}")


if __name__ == "__main__":
    main()

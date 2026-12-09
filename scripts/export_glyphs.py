"""Write synthesized candidate glyphs (Eq. 4) to disk.

The pipeline synthesizes glyphs at inference time and never reads them from disk. This script exists for
inspection and figures, and to provide clean glyph images of the training classes for scripts/train_verifier.py.

Output layout: <out>/<hex code point>/orig.png (further back-translations as <hex>-a<k>/orig.png) + index.json.

Usage:
  python scripts/export_glyphs.py --out cache/glyphs                       # the 1,781 oracle-tier entries
  python scripts/export_glyphs.py --candidates full --chars 各,撰,想 --out /tmp/glyphs
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radevo import data  # noqa: E402
from radevo.synthesis import GlyphSynthesizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", default="oracle", choices=["oracle", "full"])
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--chars", default="", help="comma-separated entries; default: every entry of the list")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    entries, _, inverse = data.knowledge_base(args.candidates, args.strict)
    want = {c for c in args.chars.split(",") if c}
    synthesizer = GlyphSynthesizer(data.radical_images(), inverse, data.modern_ids() if inverse else None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for entry in entries:
        if want and entry["char"] not in want:
            continue
        for k, glyph in enumerate(synthesizer.synthesize(entry)):
            hexcode = "-".join(format(ord(c), "x") for c in entry["char"]) + (f"-a{k}" if k else "")
            (out / hexcode).mkdir(exist_ok=True)
            glyph.save(out / hexcode / "orig.png")
            index.append({"char": entry["char"], "hexcode": hexcode, "n_images": 1, "tier": entry["tier"]})
    json.dump({"chars": index}, open(out / "index.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[glyphs] {len(index)} synthesized glyphs -> {out}")


if __name__ == "__main__":
    main()

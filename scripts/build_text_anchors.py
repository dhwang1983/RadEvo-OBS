"""Encode the semantic description of every radical once with the frozen text encoder (φ_txt in Eq. 1).

The description of a radical is its visual form followed by its role in composition, taken from the
semantic layer of RadEvo-OBS. Mentions of test-class characters are removed from the descriptions, so the
text side of the prototypes carries no test-class information. The encoder is the language model of
Qwen2.5-VL-7B; the last hidden states are mean-pooled into one 3,584-d vector per radical. The result is
part of the dataset (dataset/semantics/text_anchors.npz); this script rebuilds it.

Usage:
  python scripts/build_text_anchors.py [--text-encoder Qwen/Qwen2.5-VL-7B-Instruct]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radevo import DATASET, data  # noqa: E402


def descriptions():
    """{radical: description}, with every test-class character (and its variant writings) removed."""
    groups, members = data.variant_groups(), {}
    for ch, g in groups.items():
        members.setdefault(g, []).append(ch)
    forbidden = set(data.split()["unseen"])
    for ch in list(forbidden):
        forbidden.update(members.get(groups.get(ch), []))
    out = {}
    for radical, (_, role, visual_form) in data.radical_descriptions().items():
        text = " ".join([visual_form or "", role or ""]).strip()
        for ch in forbidden:
            if ch != radical:
                text = text.replace(ch, "")
        text = re.sub(r"\s+", " ", text).strip(" ，。、;；:：")
        out[radical] = text if len(text) >= 4 else f"甲骨文部件「{radical}」"
    return out


@torch.no_grad()
def encode(texts, name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    try:
        from transformers import AutoModelForCausalLM
        lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map={"": 0},
                                                  trust_remote_code=True).eval()
    except Exception:
        from transformers import Qwen2_5_VLForConditionalGeneration
        lm = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16,
                                                                device_map={"": 0}).eval()
    vecs = []
    for i in range(0, len(texts), 16):
        batch = tok(texts[i:i + 16], padding=True, truncation=True, max_length=64, return_tensors="pt").to(lm.device)
        hidden = lm(**batch, output_hidden_states=True).hidden_states[-1]
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        vecs.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
    return np.concatenate(vecs).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-encoder", default="Qwen/Qwen2.5-VL-7B-Instruct", help="model name or local path")
    ap.add_argument("--out", default=str(DATASET / "semantics" / "text_anchors.npz"))
    args = ap.parse_args()
    texts = descriptions()
    labels = sorted(texts)
    vecs = encode([texts[r] for r in labels], args.text_encoder)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, labels=np.array(labels), vecs=vecs)
    print(f"[text anchors] {len(labels)} radicals, dim {vecs.shape[1]} -> {args.out}")


if __name__ == "__main__":
    main()

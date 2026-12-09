"""Train the glyph verifier psi.

psi maps a glyph image to an L2-normalised 256-d embedding (DINOv2 backbone + MLP projection). It is trained
with a symmetric InfoNCE loss on pairs of samples of the same character class: one rubbing of the class and
one clean glyph image of the class from --glyphs-dir; the other pairs of the batch are the negatives. Both images
of a pair are flipped horizontally with probability --flip-p, independently of each other. Only seen classes
of the split are trained on.

Every epoch draws at most --rubbings-per-char rubbings per class. One rubbing of every seen class is held out;
after each epoch the held-out rubbings (and, for monitoring, up to 3 rubbings of every unseen class) are
matched against one glyph image per class and best.pt is the epoch with the highest R@1 of the held-out
rubbings of the seen classes.

Outputs in --output-dir: best.pt, embeddings.npz (embeddings of the per-class glyph images and of the unseen
query rubbings under best.pt), verifier_result.json.

--glyphs-dir holds clean glyph images per class (index.json + <hexcode>/*.png). The verifier of the paper was
trained with font renderings of the training classes, which cannot be redistributed; the synthesized glyphs
written by scripts/export_glyphs.py have the same layout and can be used instead.

Usage:
  python scripts/export_glyphs.py --out cache/glyphs
  python scripts/train_verifier.py --glyphs-dir cache/glyphs
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoImageProcessor, AutoModel  # noqa: E402
from radevo import CHECKPOINTS, HUST_OBC, data  # noqa: E402
from radevo.models import BACKBONE, IMAGE_SIZE, VerifierEncoder, pick_device  # noqa: E402

SIZE = IMAGE_SIZE
EXT = (".png", ".jpg", ".jpeg")


class PairDS(Dataset):
    """One item = (a rubbing of a class, a randomly chosen glyph image of the same class); the horizontal
    flip is drawn independently for the two images."""

    def __init__(self, items, glyphs_by_char, norm, flip_p=0.5):
        self.items = items                      # [(char, rubbing path)]
        self.g = glyphs_by_char                 # char -> [glyph image paths]
        self.norm = norm
        self.flip_p = flip_p

    def __len__(self):
        return len(self.items)

    def _load(self, p, flip):
        im = Image.open(p).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        t = transforms.functional.to_tensor(im)
        if flip:
            t = torch.flip(t, dims=[2])
        return self.norm(t)

    def __getitem__(self, i):
        ch, rp = self.items[i]
        gp = random.choice(self.g[ch])
        return {"r": self._load(rp, random.random() < self.flip_p),
                "g": self._load(gp, random.random() < self.flip_p)}


class ImgDS(Dataset):
    def __init__(self, paths, norm):
        self.paths = paths
        self.norm = norm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return self.norm(transforms.functional.to_tensor(im))


@torch.no_grad()
def embed_paths(model, paths, norm, device, bs=96):
    dl = DataLoader(ImgDS(paths, norm), batch_size=bs, num_workers=4)
    out = []
    for x in dl:
        out.append(model(x.to(device, non_blocking=True)).cpu())
    return torch.cat(out) if out else torch.zeros(0, 256)


def list_imgs(image_dir):
    """Sorted image paths of one HUST-OBC class directory."""
    d = os.path.join(HUST_OBC, image_dir)
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in sorted(os.listdir(d))
            if f.lower().endswith(EXT)]


def gallery_topk_hits(q_emb, q_chars, g_emb, g_chars, c2g, ks=(1, 5, 10)):
    """R@K of the queries against the glyph embeddings. The ranking is de-duplicated per character; a hit
    is the ground-truth character or a character of its variant-writing group."""
    sims = q_emb @ g_emb.T                               # [Nq, Ng]
    hits = {k: 0 for k in ks}
    order = sims.argsort(dim=1, descending=True)
    for i, ch in enumerate(q_chars):
        gset = {ch}
        gid = c2g.get(ch)
        seen_chars, ranked = set(), []
        for j in order[i].tolist():
            cj = g_chars[j]
            if cj in seen_chars:
                continue
            seen_chars.add(cj)
            ranked.append(cj)
            if len(ranked) >= max(ks):
                break
        for k in ks:
            if any(c in gset or (gid is not None and c2g.get(c) == gid)
                   for c in ranked[:k]):
                hits[k] += 1
    n = len(q_chars)
    return {f"R@{k}": hits[k] / n for k in ks}


def main():
    ap = argparse.ArgumentParser(description="Train the glyph verifier psi (symmetric InfoNCE).")
    ap.add_argument("--glyphs-dir", required=True,
                    help="folder with clean glyph images of the classes (index.json + <hexcode>/*.png)")
    ap.add_argument("--init-from", default=str(CHECKPOINTS / "recognizer" / "best.pt"),
                    help="recognizer checkpoint whose backbone weights initialise psi")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=48,
                    help="pairs per batch (the backbone sees twice as many images)")
    ap.add_argument("--rubbings-per-char", type=int, default=20,
                    help="at most this many rubbings per class are drawn in each epoch")
    ap.add_argument("--backbone-lr", type=float, default=1e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--temp", type=float, default=0.07, help="InfoNCE temperature")
    ap.add_argument("--flip-p", type=float, default=0.5, help="probability of a horizontal flip")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=str(CHECKPOINTS / "verifier"))
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = pick_device()
    n_gpu = torch.cuda.device_count()

    split = data.split()
    c2g = data.variant_groups()
    fg = json.load(open(os.path.join(args.glyphs_dir, "index.json"), encoding="utf-8"))
    glyphs_by_char = {}
    for r in fg["chars"]:
        d = os.path.join(args.glyphs_dir, r["hexcode"])
        if os.path.isdir(d):
            ps = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".png")]
            if ps:
                glyphs_by_char[r["char"]] = ps

    # ---- training pairs: seen classes that have glyph images; one rubbing per class is held out ----
    seen_chars = [ch for ch in split["seen"] if ch in glyphs_by_char]
    train_pool, val_items = {}, []
    rng = random.Random(0)
    for ch in seen_chars:
        imgs = list_imgs(split["seen"][ch]["image_dir"])
        if len(imgs) < 2:
            continue
        imgs = imgs[:]
        rng.shuffle(imgs)
        val_items.append((ch, imgs[0]))
        train_pool[ch] = imgs[1:]
    # ---- unseen queries for monitoring: up to 3 rubbings per class ----
    un_items = []
    for ch in split["unseen"]:
        imgs = list_imgs(split["unseen"][ch]["image_dir"])
        rng2 = random.Random(0)
        rng2.shuffle(imgs)
        un_items += [(ch, p) for p in imgs[:3]]
    print(f"[data] training classes {len(train_pool)} (seen, with glyph images) | "
          f"seen-val queries {len(val_items)} | unseen queries {len(un_items)} | "
          f"classes with glyph images {len(glyphs_by_char)}")

    processor = AutoImageProcessor.from_pretrained(BACKBONE)
    norm = transforms.Normalize(processor.image_mean, processor.image_std)
    backbone = AutoModel.from_pretrained(BACKBONE)
    model = VerifierEncoder(backbone)
    if args.init_from and os.path.exists(args.init_from):
        sd = torch.load(args.init_from, map_location="cpu", weights_only=False)["state_dict"]
        bb_sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        missing, unexpected = model.backbone.load_state_dict(bb_sd, strict=False)
        print(f"[init] backbone <- {args.init_from} (missing={len(missing)} unexpected={len(unexpected)})")
    else:
        print(f"[init] {args.init_from} not found: the backbone keeps the pretrained {BACKBONE} weights")
    model = model.to(device)
    runner = nn.DataParallel(model) if n_gpu > 1 else model

    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.backbone_lr},
        {"params": model.proj.parameters(), "lr": args.head_lr}],
        weight_decay=0.01)
    bs = args.batch_size
    epochs = args.epochs
    steps_per_epoch_est = sum(min(len(v), args.rubbings_per_char)
                              for v in train_pool.values()) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(steps_per_epoch_est * epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(device != "cpu"))

    # Evaluation: one glyph image per class (the first file of its folder in sorted order).
    gpaths_eval = [glyphs_by_char[c][0] for c in sorted(glyphs_by_char)]
    gchars_eval = sorted(glyphs_by_char)
    best_val, best_ep = -1.0, 0
    for ep in range(1, epochs + 1):
        # Draw this epoch's (class, rubbing) list.
        items = []
        for ch, pool in train_pool.items():
            take = rng.sample(pool, min(len(pool), args.rubbings_per_char))
            items += [(ch, p) for p in take]
        rng.shuffle(items)
        ds = PairDS(items, glyphs_by_char, norm, flip_p=args.flip_p)
        dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=6,
                        pin_memory=True, drop_last=True)
        model.train()
        tot, nb, t0 = 0.0, 0, time.time()
        for b in dl:
            x = torch.cat([b["r"], b["g"]]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device != "cpu")):
                z = runner(x)
                zr, zg = z[:len(b["r"])], z[len(b["r"]):]
                # Symmetric InfoNCE: rubbing -> glyph and glyph -> rubbing.
                logits = zr @ zg.T / args.temp
                tgt = torch.arange(len(zr), device=device)
                loss = (F.cross_entropy(logits, tgt)
                        + F.cross_entropy(logits.T, tgt)) / 2
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.item())
            nb += 1
        model.eval()
        g_emb = embed_paths(model, gpaths_eval, norm, device)
        v_emb = embed_paths(model, [p for _, p in val_items], norm, device)
        u_emb = embed_paths(model, [p for _, p in un_items], norm, device)
        vm = gallery_topk_hits(v_emb, [c for c, _ in val_items], g_emb, gchars_eval, c2g)
        um = gallery_topk_hits(u_emb, [c for c, _ in un_items], g_emb, gchars_eval, c2g)
        print(f"epoch {ep}/{epochs} loss={tot/max(nb,1):.4f} | "
              f"seen-val R@1={vm['R@1']:.3f} | unseen R@1/5/10="
              f"{um['R@1']:.3f}/{um['R@5']:.3f}/{um['R@10']:.3f} | {time.time()-t0:.0f}s",
              flush=True)
        if vm["R@1"] > best_val:                          # model selection uses the seen classes only
            best_val, best_ep = vm["R@1"], ep
            torch.save({"state_dict": model.state_dict(), "epoch": ep,
                        "seen_val_R1": best_val}, os.path.join(args.output_dir, "best.pt"))
            print(f"  [save best] seen-val R@1={best_val:.3f}")

    # ---- final: reload best.pt, export the embeddings and the unseen metrics ----
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best.pt"),
                                     map_location=device)["state_dict"])
    model.eval()
    g_emb = embed_paths(model, gpaths_eval, norm, device)
    u_emb = embed_paths(model, [p for _, p in un_items], norm, device)
    um = gallery_topk_hits(u_emb, [c for c, _ in un_items], g_emb, gchars_eval, c2g)
    print(f"[FINAL] best_ep={best_ep} unseen R@1/5/10="
          f"{um['R@1']:.3f}/{um['R@5']:.3f}/{um['R@10']:.3f}")
    np.savez(os.path.join(args.output_dir, "embeddings.npz"),
             gallery_emb=g_emb.numpy(), gallery_chars=np.array(gchars_eval),
             unseen_emb=u_emb.numpy(),
             unseen_chars=np.array([c for c, _ in un_items]),
             unseen_paths=np.array([p for _, p in un_items]))
    json.dump({"final_unseen": um, "best_ep": best_ep, "seen_val_R1": best_val,
               "args": vars(args)},
              open(os.path.join(args.output_dir, "verifier_result.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[saved] {args.output_dir}/embeddings.npz + verifier_result.json")


if __name__ == "__main__":
    main()

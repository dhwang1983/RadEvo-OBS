"""Train the Radical Discovery model (DINOv2 backbone + Query2Label head).

Protocol
  The zero-shot split (dataset/splits/zero_shot_seed42.json) divides the character classes into `seen`
  (training) and `unseen` (test). Only seen classes are trained on; one rubbing of every seen class is held
  out as seen validation image.

Training data
  * rubbings of the seen classes, deformed with free-form deformation with probability --ffd-p;
  * optionally, --extra-glyphs-per-char additional glyph images per class from --extra-glyphs-dir (clean
    renderings of the characters). They follow the class split: images of seen classes join the training
    set, images of unseen classes join the unseen monitoring set. The models of the paper were trained
    with 30 font renderings per class;
  * pseudo-character synthesis: with probability --synth-p (half of each batch by default) a training
    sample is replaced by a pseudo-character whose radical exemplars are pasted into a randomised layout.
    Radicals are drawn with inverse-frequency weights; a share --single-radical-p of the pseudo-characters
    shows a single radical, and a share --repeat-p of the others repeats one radical in every slot.

Loss
    BCE over radical presence, with per-radical positive weights
  + 0.5 * SmoothL1 on the number of radicals ([CLS] regression head)
  + lambda * prototype contrastive term (--contrast-weight, lambda = 0.2, temperature --tau):
    the projected query feature of every radical present in the image is classified among the multimodal
    prototypes a_v = MLP([phi_img(I_v); phi_txt(t_v)]). The term is decoupled from the presence classifier.

Model selection
  After every epoch the radical P/R/F1 is computed on 3 images per class of the unseen classes and of the
  seen validation images, taking as prediction the k highest-scoring radicals with k the predicted number of
  radicals. best.pt is the epoch with the highest F1 on the subset named by --select-on.

Evaluation
  The per-epoch numbers only monitor radical discovery. Decipherment accuracy is measured with
  scripts/evaluate.py.

Outputs in --output-dir: index.json (label space and architecture record read by the inference loader),
best.pt, history.json.

Usage:
  python scripts/build_text_anchors.py          # once: text embeddings of the 346 radical descriptions
  python scripts/train_recognizer.py
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torchvision import transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoModel, AutoImageProcessor  # noqa: E402
from radevo import CHECKPOINTS, ROOT, data  # noqa: E402
from radevo.augment import SyntheticComposer, ffd_batch  # noqa: E402
from radevo.models import pick_device  # noqa: E402
from radevo.recognizer import BACKBONE, IMAGE_SIZE, RadicalRecognizer  # noqa: E402

SEEN_HOLDOUT_K = 1          # rubbings per seen class held out as seen validation images
EVAL_IMAGES_PER_CLASS = 3   # images per class in the per-epoch and final evaluation
COUNT_LOSS_WEIGHT = 0.5     # weight of the radical-count regression loss


# ============================================================
# Data
# ============================================================

def load_radical_tensors(radical_map, image_processor):
    """Preprocess every exemplar image. Returns (radicals in sorted order, pixel values [N, 3, H, W])."""
    mean = image_processor.image_mean
    std = image_processor.image_std
    tfm = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    chars = sorted(radical_map.keys())
    imgs = []
    for c in chars:
        img = Image.open(radical_map[c]).convert("RGB")
        imgs.append(tfm(img))
    return chars, torch.stack(imgs)


class GlyphDataset(Dataset):
    """Glyph images of the classes of one side of the split, resized to IMAGE_SIZE x IMAGE_SIZE.

    With augment=True a sample is replaced by a pseudo-character with probability `synth_p` (needs a
    `composer`); otherwise the real image is deformed with free-form deformation with probability `ffd_p`.

    Item keys: pixel_values, label (radical presence, multi-hot), counts (occurrences of every
    radical), n_radicals (number of radicals), char,
    loc_box (patch-grid box of every pasted radical; zeros for real images), is_synth.
    """

    def __init__(self, samples, image_processor, augment=False, ffd_p=0.5,
                 composer=None, synth_p=0.0, radical_idx=None):
        self.samples = samples
        self.augment = augment
        self.ffd_p = ffd_p
        self.composer = composer
        self.synth_p = synth_p
        self.radical_idx = radical_idx
        self.norm = transforms.Normalize(image_processor.image_mean, image_processor.image_std)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Pseudo-character synthesis: replace the sample by a synthesized pseudo-character.
        if (self.augment and self.composer is not None and self.synth_p > 0
                and random.random() < self.synth_p):
            simg, labels, boxes = self.composer.sample(random)
            simg = simg.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
            t = self.norm(transforms.functional.to_tensor(simg))
            lab = np.zeros(len(self.radical_idx), dtype=np.float32)
            cnt = np.zeros(len(self.radical_idx), dtype=np.float32)
            G, ps = IMAGE_SIZE // 14, 14
            loc = np.zeros((len(self.radical_idx), 4), dtype=np.float32)
            for l, box in zip(labels, boxes):
                j = self.radical_idx.get(l)
                if j is not None:
                    lab[j] = 1.0
                    cnt[j] += 1.0
                    x0, y0, x1, y1 = box
                    loc[j] = [min(int(x0 // ps), G - 1), min(int(y0 // ps), G - 1),
                              min(int(x1 // ps) + 1, G), min(int(y1 // ps) + 1, G)]
            return {"pixel_values": t, "label": torch.from_numpy(lab),
                    "counts": torch.from_numpy(cnt),
                    "char": "<synth>", "n_radicals": torch.tensor(float(cnt.sum())),
                    "loc_box": torch.from_numpy(loc), "is_synth": torch.tensor(1.0)}
        s = self.samples[idx]
        img = Image.open(s["image"]).convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        t = transforms.functional.to_tensor(img)            # [3, H, W] in [0, 1]
        if self.augment and self.ffd_p > 0 and random.random() < self.ffd_p:
            t = ffd_batch(t.unsqueeze(0)).squeeze(0)
        t = self.norm(t)
        cnt = s.get("counts")
        if cnt is None:
            cnt = s["label"]
        return {
            "pixel_values": t,
            "label": torch.from_numpy(s["label"]),
            "counts": torch.from_numpy(np.asarray(cnt, dtype=np.float32)),
            "char": s["char"],
            "n_radicals": torch.tensor(s["n_radicals"], dtype=torch.float32),
            "loc_box": torch.zeros(len(self.radical_idx), 4),
            "is_synth": torch.tensor(0.0),
        }


def build_samples(split, radicals_of, radical_idx, seen_holdout_k=-1, extra_dir=None, extra_per_char=0,
                  dataset="hust"):
    """Expand a class-level split into image-level samples. Returns (train, seen_val, unseen).

    Seen classes: the held-out images go to seen_val, all other images to train. Unseen classes: all
    images go to unseen.

    seen_holdout_k      >= 0: the first k (sorted) of the split's `val_images` of every seen class are held
                        out; < 0: all `val_images` are held out.
    extra_dir,          additional glyph images: up to `extra_per_char` PNGs per class (orig.png first)
    extra_per_char      from `extra_dir/<hexcode>/`, listed in `extra_dir/index.json`. They follow the
                        class split: seen classes -> train, unseen classes -> unseen.
    dataset             image source, `hust` or `evobc` (radevo.data.images). EVOBC has no validation list;
                        there the last k images (sorted) of every seen class are held out (k < 0 counts
                        as 0).

    Every sample carries label (radical presence), counts (occurrences of each radical),
    n_radicals (number of radicals) and char.
    """
    imgs_of = data.images(dataset)

    extra_paths_of = {}
    if extra_per_char > 0 and extra_dir:
        index_file = os.path.join(extra_dir, "index.json")
        if os.path.exists(index_file):
            for r in json.load(open(index_file, encoding="utf-8"))["chars"]:
                fd = os.path.join(extra_dir, r["hexcode"])
                if not os.path.isdir(fd):
                    continue
                fs = sorted(f for f in os.listdir(fd) if f.endswith(".png"))
                fs = ([f for f in fs if f == "orig.png"]
                      + [f for f in fs if f != "orig.png"])[:extra_per_char]
                if fs:
                    extra_paths_of[r["char"]] = [os.path.join(fd, f) for f in fs]

    def labels_of(char):
        comps = [p for p in radicals_of.get(char, []) if p in radical_idx]
        cnt = np.zeros(len(radical_idx), dtype=np.float32)
        for p in comps:
            cnt[radical_idx[p]] += 1.0
        lab = (cnt > 0).astype(np.float32)
        return lab, cnt, float(cnt.sum())

    def make_paths(char, paths):
        lab, cnt, hard = labels_of(char)
        return [{"image": p, "label": lab, "counts": cnt, "char": char, "n_radicals": hard}
                for p in paths]

    train, seen_test, unseen = [], [], []
    n_extra_train = n_extra_unseen = 0
    for ch, d in split["seen"].items():
        allimgs = imgs_of.get(ch, [])
        if dataset == "hust":
            test_bn = set(d.get("val_images", []))
            if seen_holdout_k >= 0:
                test_bn = set(sorted(d.get("val_images", []))[:seen_holdout_k])
            test = [p for p in allimgs if os.path.basename(p) in test_bn]
        else:
            k = max(seen_holdout_k, 0)
            test = allimgs[len(allimgs) - k:] if k else []
        tset = set(test)
        train += make_paths(ch, [p for p in allimgs if p not in tset])
        seen_test += make_paths(ch, test)
        if ch in extra_paths_of:
            s = make_paths(ch, extra_paths_of[ch]); train += s; n_extra_train += len(s)
    for ch, d in split["unseen"].items():
        unseen += make_paths(ch, imgs_of.get(ch, []))
        if ch in extra_paths_of:
            s = make_paths(ch, extra_paths_of[ch]); unseen += s; n_extra_unseen += len(s)
    if extra_per_char > 0 and extra_dir:
        print(f"[extra glyphs] seen classes -> train +{n_extra_train} | "
              f"unseen classes -> unseen monitoring set +{n_extra_unseen}")
    return train, seen_test, unseen


def subsample_per_char(samples, k, seed=0):
    """At most k images per class, chosen deterministically (k <= 0 keeps everything)."""
    if k <= 0:
        return samples
    by = defaultdict(list)
    for s in samples:
        by[s["char"]].append(s)
    rng = random.Random(seed)
    out = []
    for ch in sorted(by):
        ss = list(by[ch])
        rng.shuffle(ss)
        out += ss[:k]
    return out


# ============================================================
# Multimodal prototypes
# ============================================================

def load_text_anchors(model, anchor_path, radical_idx):
    """Fill the frozen text embeddings phi_txt(t_v) of the head from an npz with `labels` and `vecs`
    (rows are matched to the label space by radical). Returns the number of radicals filled."""
    head = model.head
    buf = head.text_anchor.data                       # [C, d_text]
    C, d = buf.shape
    dev = buf.device
    z = np.load(anchor_path, allow_pickle=True)
    labels = [str(x) for x in z["labels"]]
    lab2vec = {l: z["vecs"][i] for i, l in enumerate(labels)}
    rows, idxs = [], []
    for p, i in radical_idx.items():
        v = lab2vec.get(p)
        if v is not None:
            rows.append(torch.tensor(v, dtype=buf.dtype, device=dev)); idxs.append(i)
    for i, r in zip(idxs, rows):
        buf[i] = r
    print(f"[prototypes] text embeddings for {len(idxs)}/{len(radical_idx)} radicals "
          f"(dim {d}, from {os.path.basename(anchor_path)})")
    return len(idxs)


def refresh_visual_prototypes(model, exemplar_pixels, row_of, device):
    """Re-encode the radical exemplar images with the current backbone and store their [CLS] features as
    phi_img(I_v). `row_of` maps the index of an exemplar to its row in the label space."""
    bm = model.module if isinstance(model, nn.DataParallel) else model
    was = bm.training
    bm.eval()
    with torch.no_grad():
        for i0 in range(0, exemplar_pixels.size(0), 64):
            pv_ = exemplar_pixels[i0:i0 + 64].to(device, non_blocking=True)
            cls_ = bm.backbone(pixel_values=pv_).last_hidden_state[:, 0]
            for k in range(cls_.size(0)):
                r = row_of.get(i0 + k)
                if r is not None:
                    bm.head.visual_anchor.data[r] = cls_[k]
    if was:
        bm.train()


# ============================================================
# Training / evaluation
# ============================================================

def compute_pos_weight(samples, num_radicals, cap=50.0):
    """Per-radical positive weight of the BCE loss: negatives / positives over the training samples,
    clipped to [1, cap]."""
    counts = np.zeros(num_radicals, dtype=np.float64)
    for s in samples:
        counts += s["label"]
    n = len(samples)
    pos = np.maximum(counts, 1.0)
    neg = n - counts
    w = neg / pos
    return torch.from_numpy(np.clip(w, 1.0, cap)).float()


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    """Radical-level metrics.

      precision / recall / f1          radicals with probability > threshold
      p_count / r_count / f1_count     the k highest-scoring radicals, k = predicted number of radicals
                                       (rounded, clamped to [1, 6])
      count_mae                        error of k against the true number of radicals
      avg_pos_pred, mean_max_prob      radicals above 0.5 per image, highest probability per image
    """
    model.eval()
    tp = fp = fn = 0
    tp_c = fp_c = fn_c = 0
    count_abs_err = 0.0
    n_samples = 0

    pos_pred_sum = 0.0
    maxprob_sum = 0.0

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        y = batch["label"].to(device)
        logits, count_pred = model(pixel_values)
        probs = torch.sigmoid(logits)
        pos_pred_sum += (probs > 0.5).float().sum().item()
        maxprob_sum += probs.max(dim=1).values.sum().item()

        preds_t = (probs > threshold).float()
        tp += (preds_t * y).sum().item()
        fp += (preds_t * (1 - y)).sum().item()
        fn += ((1 - preds_t) * y).sum().item()

        k_per_image = count_pred.clamp(1.0, 6.0).round().long().clamp(min=1, max=6)
        true_counts = y.sum(dim=1).long()
        count_abs_err += (k_per_image.float() - true_counts.float()).abs().sum().item()
        for i in range(probs.size(0)):
            k = int(k_per_image[i].item())
            top_idx = probs[i].topk(k).indices
            pred_set = torch.zeros_like(probs[i])
            pred_set[top_idx] = 1.0
            tp_c += (pred_set * y[i]).sum().item()
            fp_c += (pred_set * (1 - y[i])).sum().item()
            fn_c += ((1 - pred_set) * y[i]).sum().item()

        n_samples += probs.size(0)

    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)

    p_c = tp_c / max(tp_c + fp_c, 1)
    r_c = tp_c / max(tp_c + fn_c, 1)
    f1_c = 2 * p_c * r_c / max(p_c + r_c, 1e-9)
    count_mae = count_abs_err / max(n_samples, 1)

    out = {
        "precision": p, "recall": r, "f1": f1,
        "f1_count": f1_c, "p_count": p_c, "r_count": r_c, "count_mae": count_mae,
        "avg_pos_pred": pos_pred_sum / max(n_samples, 1),
        "mean_max_prob": maxprob_sum / max(n_samples, 1),
    }
    return out


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    use_dp = n_gpus > 1

    # --- data: class-level split + knowledge base (radical sequence of every character) ---
    split = data.split()
    radicals_of = {e["char"]: e["components"] for e in data.knowledge_base("oracle")[0]}
    radical_names = sorted({p for cs in radicals_of.values() for p in cs})
    radical_idx = {p: i for i, p in enumerate(radical_names)}
    print(f"[data] radicals={len(radical_idx)} | "
          f"seen={len(split['seen'])} unseen={len(split['unseen'])}")

    train_s, seen_val_s, unseen_s = build_samples(
        split, radicals_of, radical_idx, seen_holdout_k=SEEN_HOLDOUT_K,
        extra_dir=args.extra_glyphs_dir, extra_per_char=args.extra_glyphs_per_char, dataset=args.dataset)

    if args.max_train_samples > 0:
        random.Random(args.seed).shuffle(train_s)
        train_s = train_s[:args.max_train_samples]
    print(f"[data] samples: train={len(train_s)} seen_val={len(seen_val_s)} "
          f"unseen={len(unseen_s)}")
    if args.select_on == "seen" and not seen_val_s:
        raise SystemExit("--select-on seen needs seen validation images, but none were found")

    d_text = int(np.load(args.text_anchors, allow_pickle=True)["vecs"].shape[1])

    # --- index.json: the radicals in output order and the architecture record, read by the inference loader ---
    json.dump({"radicals": radical_names, "backbone": BACKBONE, "image_size": IMAGE_SIZE, "d_text": d_text},
              open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # --- model: DINOv2 + Query2Label head with multimodal prototypes ---
    image_processor = AutoImageProcessor.from_pretrained(BACKBONE)
    backbone = AutoModel.from_pretrained(BACKBONE)
    model = RadicalRecognizer(backbone, len(radical_idx), d_text=d_text).to(device)
    # Text side of the prototypes: frozen text embeddings.
    load_text_anchors(model, args.text_anchors, radical_idx)
    # Visual side: exemplar images, re-encoded with the current backbone at the start of every epoch.
    rad_map = data.radical_images()
    rad_chars, exemplar_pixels = load_radical_tensors(rad_map, image_processor)
    row_of = {k: radical_idx[c] for k, c in enumerate(rad_chars) if c in radical_idx}
    print(f"[prototypes] exemplar images for {len(row_of)}/{len(radical_idx)} radicals | "
          f"contrastive weight={args.contrast_weight} tau={args.tau}")
    if use_dp:
        model = nn.DataParallel(model)
    base_model = model.module if use_dp else model

    # --- data loaders ---
    seen_eval_s = subsample_per_char(seen_val_s, EVAL_IMAGES_PER_CLASS)
    unseen_eval_s = subsample_per_char(unseen_s, EVAL_IMAGES_PER_CLASS)
    composer = None
    if args.synth_p > 0:
        composer = SyntheticComposer(restrict=list(radical_idx), size=IMAGE_SIZE,
                                     single_p=args.single_radical_p, repeat_p=args.repeat_p)
        print(f"[synth] pseudo-character synthesis p={args.synth_p} | "
              f"radicals with an exemplar {len(composer.pool)} | "
              f"single-radical p={args.single_radical_p} | repeated-radical p={args.repeat_p}")
    train_ds = GlyphDataset(train_s, image_processor, augment=True, ffd_p=args.ffd_p,
                              composer=composer, synth_p=args.synth_p, radical_idx=radical_idx)
    seen_ds = GlyphDataset(seen_eval_s, image_processor, augment=False, radical_idx=radical_idx)
    unseen_ds = GlyphDataset(unseen_eval_s, image_processor, augment=False, radical_idx=radical_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    seen_loader = DataLoader(seen_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    unseen_loader = DataLoader(unseen_ds, batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers, pin_memory=True)

    # --- loss / optimiser ---
    pos_w = compute_pos_weight(train_s, len(radical_idx)).to(device)
    presence_loss = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    count_loss_fn = nn.SmoothL1Loss()
    bb_params = list(base_model.backbone.parameters())
    head_params = list(base_model.head.parameters()) + list(base_model.count_head.parameters())
    optimizer = AdamW([{"params": bb_params, "lr": args.backbone_lr},
                       {"params": head_params, "lr": args.head_lr}],
                      weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup = int(total_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / max(1, warmup) if s < warmup
        else 0.5 * (1 + np.cos(np.pi * (s - warmup) / max(1, total_steps - warmup))))

    print(f"[train] epochs={args.epochs} batch={args.batch_size} steps/epoch={len(train_loader)} "
          f"loss=BCE+pos_weight FFD_p={args.ffd_p}")
    best_f1, best_ep = -1.0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        refresh_visual_prototypes(model, exemplar_pixels, row_of, device)
        model.train()
        ep_loss, nb, t0 = 0.0, 0, time.time()
        for batch in train_loader:
            pv = batch["pixel_values"].to(device, non_blocking=True)
            yp = batch["label"].to(device)
            yc = batch["n_radicals"].to(device, non_blocking=True)
            z = None
            if args.contrast_weight > 0:
                logits, count_pred, z = model(pv, return_features=True)
            else:
                logits, count_pred = model(pv)
            loss = (presence_loss(logits, yp)
                    + COUNT_LOSS_WEIGHT * count_loss_fn(count_pred, yc))
            if z is not None:
                # Prototype contrastive term: the query feature of every radical present in the image
                # is classified among all C prototypes (softmax over the prototypes).
                anchors = F.normalize(base_model.head.prototypes(), dim=-1)               # [C, D]
                sim = torch.einsum("bcd,kd->bck", z, anchors) / args.tau
                logp = F.log_softmax(sim, dim=-1)
                C_ = sim.size(1)
                idx_ = torch.arange(C_, device=sim.device).view(1, C_, 1).expand(
                    sim.size(0), C_, 1)
                diag = logp.gather(-1, idx_).squeeze(-1)                                  # [B, C]
                present = (yp > 0.5).float()
                if present.sum() > 0:
                    loss = loss + args.contrast_weight * (
                        -(diag * present).sum() / present.sum())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            nb += 1
        um = evaluate(model, unseen_loader, device)
        sm = evaluate(model, seen_loader, device)
        dt = time.time() - t0
        history.append({"epoch": epoch, "loss": ep_loss / max(nb, 1),
                        "unseen_f1c": um["f1_count"], "seen_f1c": sm["f1_count"], "sec": dt})
        print(f"epoch {epoch}/{args.epochs} loss={ep_loss/max(nb,1):.4f} | "
              f"Unseen[R={um['r_count']:.3f} P={um['p_count']:.3f} F1={um['f1_count']:.3f}] "
              f"Seen[R={sm['r_count']:.3f} P={sm['p_count']:.3f} F1={sm['f1_count']:.3f}] "
              f"probe[posPred={um['avg_pos_pred']:.2f}] | {dt:.0f}s")
        sel_f1 = sm["f1_count"] if args.select_on == "seen" else um["f1_count"]
        if sel_f1 > best_f1:
            best_f1, best_ep = sel_f1, epoch
            torch.save({"state_dict": base_model.state_dict(), "epoch": epoch,
                        "select_on": args.select_on, "sel_f1_count": best_f1},
                       os.path.join(out_dir, "best.pt"))
            print(f"  [save best] {'S' if args.select_on == 'seen' else 'U'}_F1@cnt={best_f1:.3f}")

    json.dump({"history": history, "best_epoch": best_ep, "select_on": args.select_on},
              open(os.path.join(out_dir, "history.json"), "w"), ensure_ascii=False, indent=2)
    print(f"[done] best epoch {best_ep} ({args.select_on} F1 {best_f1:.3f}) -> {out_dir}/best.pt")


def parse_args():
    p = argparse.ArgumentParser(
        description="Train the Radical Discovery model (DINOv2 + Query2Label head).")
    # data
    p.add_argument("--dataset", default="hust", choices=["hust", "evobc"], help="image source")
    p.add_argument("--extra-glyphs-dir", default=None,
                   help="optional folder with additional glyph images per class (index.json + <hexcode>/*.png)")
    p.add_argument("--extra-glyphs-per-char", type=int, default=30,
                   help="additional glyph images per class taken from --extra-glyphs-dir; seen classes -> "
                        "training set, unseen classes -> unseen monitoring set")
    p.add_argument("--max-train-samples", type=int, default=0,
                   help="keep only this many training samples, chosen at random with --seed (0 = all)")
    # augmentation
    p.add_argument("--synth-p", type=float, default=0.5,
                   help="probability that a training sample is replaced by a pseudo-character")
    p.add_argument("--single-radical-p", type=float, default=0.15,
                   help="share of pseudo-characters that show a single radical; > 0 also switches the "
                        "radical sampling to inverse-frequency weights")
    p.add_argument("--repeat-p", type=float, default=0.2,
                   help="share of the remaining pseudo-characters that repeat one radical in every slot")
    p.add_argument("--ffd-p", type=float, default=0.5,
                   help="probability of free-form deformation of a real training image")
    # multimodal prototype anchoring
    p.add_argument("--text-anchors", default=str(ROOT / "cache" / "text_anchors.npz"),
                   help="npz with the text embedding of every radical (labels, vecs)")
    p.add_argument("--contrast-weight", type=float, default=0.2,
                   help="weight lambda of the prototype contrastive term (0 = term switched off)")
    p.add_argument("--tau", type=float, default=0.07,
                   help="temperature of the prototype contrastive term")
    # optimisation
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05,
                   help="share of the training steps with linear warm-up (cosine decay afterwards)")
    p.add_argument("--select-on", choices=["seen", "unseen"], default="seen",
                   help="subset whose radical F1 selects best.pt: the held-out images of the seen classes "
                        "(default), or images of the unseen classes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto", help="auto, cuda:N, mps or cpu")
    p.add_argument("--output-dir", default=str(CHECKPOINTS / "recognizer"))
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())

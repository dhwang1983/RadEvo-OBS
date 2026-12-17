"""The two learned components: the radical recognizer and the glyph verifier ψ.

Everything downstream of them (CMS ranking, glyph synthesis, score fusion, auditing) is a symbolic
inference-time procedure.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel

from radevo.recognizer import BACKBONE, IMAGE_SIZE, RadicalRecognizer

__all__ = ["BACKBONE", "IMAGE_SIZE", "VerifierEncoder", "pick_device", "load_recognizer", "radical_logits",
           "patch_features", "load_verifier", "embed_images"]


def pick_device(name="auto"):
    """`auto` selects a CUDA device, then Apple MPS, then the CPU; any other name is used if it is available."""
    if name != "auto":
        if name.startswith("cuda") and not torch.cuda.is_available():
            name = "auto"
        elif name == "mps" and not torch.backends.mps.is_available():
            name = "auto"
        else:
            return name
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class VerifierEncoder(nn.Module):
    """The verifier ψ: a DINOv2 encoder with an MLP projection head, L2-normalised output."""

    def __init__(self, backbone, proj_dim=256):
        super().__init__()
        self.backbone = backbone
        d = backbone.config.hidden_size
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, proj_dim))

    def forward(self, x):
        cls = self.backbone(pixel_values=x).last_hidden_state[:, 0]
        return F.normalize(self.proj(cls), dim=-1)


def load_recognizer(run_dir, device="cuda:0"):
    """run_dir holds best.pt and index.json (the radicals in output order and the architecture record).
    Returns (model, radical names in output order, image processor)."""
    index = json.load(open(os.path.join(run_dir, "index.json"), encoding="utf-8"))
    names = index["radicals"]
    processor = AutoImageProcessor.from_pretrained(index["backbone"])
    model = RadicalRecognizer(AutoModel.from_pretrained(index["backbone"]), len(names), d_text=index["d_text"])
    state = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state)
    return model.to(device).eval(), names, processor


def radical_logits(model, x):
    """Presence logits [B, n_radicals] for normalised images x."""
    return model.head(model.backbone(pixel_values=x).last_hidden_state[:, 1:])


def patch_features(model, x):
    """L2-normalised patch features [B, N, D] of normalised images x (used for localisation)."""
    return F.normalize(model.backbone(pixel_values=x).last_hidden_state[:, 1:], dim=-1)


def load_verifier(checkpoint, device="cuda:0"):
    model = VerifierEncoder(AutoModel.from_pretrained(BACKBONE))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def embed_images(model, images, processor, device, batch_size=32):
    """Images (file paths or PIL images) -> [N, d] ψ embeddings."""
    norm = transforms.Normalize(processor.image_mean, processor.image_std)

    def tensor(im):
        im = Image.open(im) if isinstance(im, (str, os.PathLike)) else im
        return norm(transforms.functional.to_tensor(
            im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)))

    out = []
    for i in range(0, len(images), batch_size):
        x = torch.stack([tensor(im) for im in images[i:i + batch_size]]).to(device)
        out.append(model(x).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 256), np.float32)

"""The Radical Discovery model.

A DINOv2 backbone encodes a glyph image into patch tokens. A Query2Label head keeps one learnable query per
radical; every query cross-attends to the patch tokens and a shared linear classifier turns the attended
feature into the presence logit of that radical. A linear head on the [CLS] token regresses how many radicals
the glyph contains.

Multimodal prototype anchoring. Every radical v has a prototype

    a_v = MLP([phi_img(I_v); phi_txt(t_v)])

where phi_img(I_v) is the backbone [CLS] feature of the exemplar image of the radical (re-encoded by the
training script at the start of every epoch) and phi_txt(t_v) is a frozen text embedding of its description.
The prototypes act through an auxiliary contrastive term only (scripts/train_recognizer.py): the projected
query feature of every radical present in the image has to pick its own prototype among all prototypes. The
term is decoupled from the presence classifier, whose logits do not depend on the prototypes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONE = "facebook/dinov2-base"
IMAGE_SIZE = 224


class Query2LabelHead(nn.Module):
    """Query2Label head (Liu et al., arXiv:2107.10834) with multimodal radical prototypes.

    num_radicals  number of radicals C
    d_model       width of the backbone tokens
    d_text        width of the text embeddings phi_txt(t_v)
    """

    def __init__(self, num_radicals, d_model=768, n_layers=2, n_heads=8, dropout=0.1, d_text=512):
        super().__init__()
        # One learnable query per radical.
        self.queries = nn.Parameter(torch.randn(num_radicals, d_model) * 0.02)
        # Pre-norm cross-attention layers: the queries read the patch tokens.
        layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        # Presence classifier, shared by all queries.
        self.classifier = nn.Linear(d_model, 1)

        # Prototype inputs: phi_img(I_v) is rewritten by the training script every epoch, phi_txt(t_v) is
        # filled once and stays frozen. Rows of radicals without an exemplar image or a description are zero.
        self.register_buffer("visual_anchor", torch.zeros(num_radicals, d_model))
        self.register_buffer("text_anchor", torch.zeros(num_radicals, d_text))
        # Fusion MLP of the prototypes, and projection of the query features into prototype space.
        self.fuse = nn.Sequential(nn.Linear(d_model + d_text, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.query_proj = nn.Linear(d_model, d_model)

    def prototypes(self):
        """a_v = MLP([phi_img(I_v); phi_txt(t_v)]) for every radical -> [C, D], not normalised."""
        return self.fuse(torch.cat([self.visual_anchor, self.text_anchor], dim=-1))

    def forward(self, patch_tokens, return_features=False):
        """patch_tokens: [B, N, D] backbone patch tokens (without [CLS]).

        Returns the presence logits [B, C]; with return_features=True also the L2-normalised projected query
        features z [B, C, D] that the contrastive term compares with the prototypes.
        """
        queries = self.queries.unsqueeze(0).expand(patch_tokens.size(0), -1, -1)
        attended = self.decoder(queries, patch_tokens)                  # [B, C, D]
        logits = self.classifier(attended).squeeze(-1)                  # [B, C]
        if return_features:
            return logits, F.normalize(self.query_proj(attended), dim=-1)
        return logits


class RadicalRecognizer(nn.Module):
    """DINOv2 backbone + Query2Label head (radical presence) + radical-count regression head."""

    def __init__(self, backbone, num_radicals, d_text=512):
        super().__init__()
        self.backbone = backbone
        d_model = backbone.config.hidden_size
        self.head = Query2LabelHead(num_radicals, d_model=d_model, d_text=d_text)
        # Number of radicals in the glyph, regressed from the [CLS] token.
        self.count_head = nn.Linear(d_model, 1)

    def forward(self, pixel_values, return_features=False):
        """Returns (presence logits [B, C], predicted number of radicals [B]); with return_features=True the
        projected query features z [B, C, D] are appended."""
        tokens = self.backbone(pixel_values=pixel_values).last_hidden_state
        count = self.count_head(tokens[:, 0]).squeeze(-1)
        if return_features:
            logits, z = self.head(tokens[:, 1:], return_features=True)
            return logits, count, z
        return self.head(tokens[:, 1:]), count

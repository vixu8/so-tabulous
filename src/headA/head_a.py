"""Head A: pretrained Kong features -> LayerNorm/projection -> TabCNN-style classifier.

There is NO residual fusion adapter in this variant.  Kong's original 512-dim
frame_gru features feed a learned projection into the input space of the
pretrained TabCNN classifier.  The classifier's two Linear layers are initialized
from the matching held-out-player TabCNN fold; LeakyReLU replaces ReLU to avoid
permanently dead hidden units when the feature spaces differ.

Classes per string: 0 = silent, 1..20 = frets 0..19.
Stage 1: Kong frozen; projection + classifier train.
Stage 2: LoRA on Kong; projection + classifier continue training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# N_STRINGS / IGNORE_INDEX mirror src/data/constants.py; head_a is imported standalone
# (without the data layer on sys.path), so it keeps its own copy. N_CLASSES is head-A
# specific (0 = silent, 1..20 = frets 0..19).
N_STRINGS = 6
N_CLASSES = 21
IGNORE_INDEX = -100


class TabCNNHead(nn.Module):
    """TabCNN classifier initialized from its Linear weights, adapted to Kong features."""

    def __init__(self, input_dim: int = 512, classifier_input_dim: int | None = None):
        super().__init__()
        classifier_input_dim = classifier_input_dim or input_dim

        # Always construct these layers, so Stage 1/2 state keys match.
        # Normalize before the fresh projection to improve stability.
        self.projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, classifier_input_dim),
        )
        self.dense = nn.Sequential(
            nn.Linear(classifier_input_dim, 128),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(0.5),
            nn.Linear(128, N_STRINGS * N_CLASSES),
        )

    def forward(self, features: Tensor) -> Tensor:
        # features [B,T,512] -> logits [B,T,6,21]
        logits = self.dense(self.projection(features))
        return logits.reshape(*logits.shape[:-1], N_STRINGS, N_CLASSES)


def load_tabcnn_head(checkpoint: str, input_dim: int = 512,
                     random_head: bool = False) -> TabCNNHead:
    """Initialize the classifier using matching-fold TabCNN weights.pt.

    Keep TabCNN's two Linear layers, which remain at dense.0 and dense.3.
    A new LayerNorm + Linear projects from Kong's features to the dimensions
    of the pretrained classifier. Set random_head=True for an optional ablation:
    this retains the same architecture/dimensions but resets both Linear layers.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    keys = ("0.weight", "0.bias", "3.weight", "3.bias")
    classifier = {k: state[f"classifier.{k}"] for k in keys}

    head = TabCNNHead(input_dim, classifier["0.weight"].shape[1])
    head.dense.load_state_dict(classifier, strict=True)
    if random_head:
        for layer in head.dense:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
    return head


class KongHeadA(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = TabCNNHead(input_dim=encoder.feature_dim)

    def forward(self, waveform: Tensor) -> Tensor:
        features = self.encoder(waveform)["features"]
        return self.head(features)

    def set_stage(self, stage: int, rank: int = 8, alpha: float = 16.0):
        """Stage 1 freezes Kong; Stage 2 enables LoRA updates on Kong."""
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        if not hasattr(self.encoder, "set_finetune"):
            raise TypeError("set_stage requires TunableKongEncoder (src/kong_wrapper/lora.py)")
        if stage == 1:
            self.encoder.set_finetune("frozen")
        else:
            self.encoder.set_finetune("lora", rank=rank, alpha=alpha)

    @staticmethod
    def loss(logits: Tensor, targets: Tensor) -> Tensor:
        assert logits.shape[:-1] == targets.shape, (logits.shape, targets.shape)
        return N_STRINGS * F.cross_entropy(
            logits.reshape(-1, N_CLASSES).float(),
            targets.reshape(-1).long(),
            ignore_index=IGNORE_INDEX,
        )

    @torch.no_grad()
    def predict(self, waveform: Tensor) -> Tensor:
        return self.forward(waveform).argmax(dim=-1)


def tab_loss(logits: Tensor, tab: Tensor, n_valid: Tensor) -> Tensor:
    """Ignore zero-padded frames when computing the six-string CE loss."""
    frames = torch.arange(tab.shape[1], device=tab.device)
    pad = frames[None, :] >= n_valid.to(tab.device)[:, None]
    return KongHeadA.loss(logits, tab.long().masked_fill(pad[..., None], IGNORE_INDEX))


@torch.no_grad()
def predict_tab_grid(probs: Tensor, threshold: float | None = None) -> Tensor:
    """Class probabilities (...,6,21) -> tab classes (...,6).

    threshold=None chooses argmax. Otherwise sound whenever 1 - P(silent)
    meets the threshold, and use the most likely fret conditional on sound.
    """
    if threshold is None:
        return probs.argmax(-1)
    fret = probs[..., 1:].argmax(-1) + 1
    return torch.where(1 - probs[..., 0] >= threshold, fret, torch.zeros_like(fret))

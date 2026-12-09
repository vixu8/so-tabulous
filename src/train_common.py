"""Small utilities shared by the model trainers (train_head_a / train_head_c /
train_decoder).

`batch_to`, `Logger` and `cpu_state` were copy-pasted across those three. The
model-specific `snapshot` / `restore` / `trainable` stay in each trainer (they
save different things). This lives at the src/ top level, so each trainer adds
HERE.parent (src) to sys.path before importing it.
"""

from __future__ import annotations

from pathlib import Path

import torch


def batch_to(batch, device):
    """Move a collated batch's tensors to `device`; leave non-tensors (lists) as-is."""
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def cpu_state(module):
    """A detached CPU clone of `module.state_dict()`, for checkpointing."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


class Logger:
    """Print each line to stdout and append it to a log file."""

    def __init__(self, path):
        self.path = Path(path)

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        with self.path.open("a") as f:
            f.write(line + "\n")

"""Shared plumbing for the per-model note-level evaluators.

`stitch_windows`, `reference_notes` and `make_pool` were copy-pasted (with
"keep in sync" notes) across src/headA/eval_head_a.py, src/headC/eval_head_c.py
and src/decoder/eval_decoder.py; `pooled_f1_row` formats the pooled-F1 summary
line shared by the two head evaluators. They live here so they stay in one place.
(The decoder keeps its own `_row`, which also prints frame columns.)
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np
import torch

FRAMES_PER_WINDOW = 1000   # frame 1000 of a 10 s window = frame 0 of the next


def stitch_windows(x, n_valid):
    """(W, T, ...) non-overlapping windows -> one clip (1000 * (W - 1) + n_valid[-1], ...)."""
    x = np.asarray(x) if not torch.is_tensor(x) else x
    parts = [x[i, :FRAMES_PER_WINDOW] for i in range(len(x) - 1)]
    parts.append(x[-1, :int(n_valid[-1])])
    return torch.cat(parts) if torch.is_tensor(x) else np.concatenate(parts)


def reference_notes(root, rows):
    """{track_id: tab_notes} from the clips' HDF5 files.

    Tolerates a backslash in hdf5_path (a manifest built on Windows stores "\\",
    which is a literal character, not a separator, on Linux/macOS).
    """
    refs = {}
    for track_id, rel in zip(rows.track_id, rows.hdf5_path):
        with h5py.File(Path(root) / str(rel).replace("\\", "/"), "r") as hf:
            refs[track_id] = hf["tab_notes"][:]
    return refs


def make_pool(workers):
    """A spawn pool for score_clips (None for workers <= 1). Reuse it across calls."""
    return mp.get_context("spawn").Pool(workers) if workers > 1 else None


def pooled_f1_row(name, agg):
    """One formatted line: pooled Note / Tab F1 (onset & offset) + playability rate."""
    g = lambda k: agg[k]["pooled"]["f1"]  # noqa: E731
    return (f"{name:<28} {g('note_onset'):.3f}   {g('note_offset'):.3f}    {g('tab_onset'):.3f}"
            f"   {g('tab_offset'):.3f}    {agg['playability']['pooled']['rate']:.3f}")

"""Shared pieces for the per-model fold summaries.

`NOTE_METRICS` is the note-level getter table that summarize_head_a.py,
summarize_head_c.py and summarize_decoder.py all report (each used to keep its
own copy "in sync"); `fold_stats` turns a {fold: row} mapping into
{"folds", "mean", "std"} with the sample standard deviation (ddof=1) over folds.
Each summarizer adds its own extra columns (frame metrics, string accuracy, ...).
"""

from __future__ import annotations

import numpy as np

# (name, getter on an eval.json["test"][<setting>] block).
NOTE_METRICS = [
    ("note_f1", lambda r: r["note_onset"]["pooled"]["f1"]),
    ("note_f1_offset", lambda r: r["note_offset"]["pooled"]["f1"]),
    ("tab_f1", lambda r: r["tab_onset"]["pooled"]["f1"]),
    ("tab_f1_offset", lambda r: r["tab_offset"]["pooled"]["f1"]),
    ("playability", lambda r: r["playability"]["pooled"]["rate"]),
    ("note_f1_clip_mean", lambda r: r["note_onset"]["mean_f1"]),
    ("tab_f1_clip_mean", lambda r: r["tab_onset"]["mean_f1"]),
    ("note_precision", lambda r: r["note_onset"]["pooled"]["precision"]),
    ("note_recall", lambda r: r["note_onset"]["pooled"]["recall"]),
]


def fold_stats(folds):
    """{fold name: {metric: value}} -> {"folds", "mean", "std"}.

    Mean and sample standard deviation (ddof=1, 0.0 for a single fold) over folds.
    """
    keys = list(next(iter(folds.values())))
    mean = {k: float(np.mean([f[k] for f in folds.values()])) for k in keys}
    std = {k: (float(np.std([f[k] for f in folds.values()], ddof=1)) if len(folds) > 1 else 0.0)
           for k in keys}
    return {"folds": folds, "mean": mean, "std": std}

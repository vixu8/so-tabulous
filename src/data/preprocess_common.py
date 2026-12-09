"""Dataset-agnostic helpers shared by the GuitarSet and SynthTab preprocessors.

Tuning / sample-rate / fret constants and the audio + Kong-event helpers that both
src/data/preprocess_guitarset.py and src/data/preprocess_synthtab.py build on.
Pure numpy (no mirdata / librosa / h5py), so it stays cheap to import.
"""

from collections import defaultdict

import numpy as np

SAMPLE_RATE = 16000                          # Kong's input sample rate
OPEN_STRING_MIDI = [40, 45, 50, 55, 59, 64]  # standard tuning, low E -> high e
MAX_FRET = 19                                # matches TabCNN's output range
PLACEHOLDER_VELOCITY = 64


def float32_to_int16(x):
    # Same conversion as Kong's piano_transcription utilities.
    return (np.clip(x, -1, 1) * 32767.0).astype(np.int16)


def to_kong_events(tab_notes, stats):
    """Pitch-level note events for Kong's target processor.

    Unisons (same pitch on two strings at once) are merged into one note,
    since Kong's targets are per pitch, not per string.
    """
    intervals_by_pitch = defaultdict(list)
    for _, _, onset, offset, pitch in tab_notes:
        intervals_by_pitch[pitch].append([onset, offset])

    events = []  # (time, order, message); offsets sort before onsets at equal times
    for pitch, intervals in intervals_by_pitch.items():
        intervals.sort()
        merged = []
        for onset, offset in intervals:
            if merged and onset < merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], offset)
                stats["merged_unisons"] += 1
            else:
                merged.append([onset, offset])
        for onset, offset in merged:
            events.append((onset, 1, f"note_on channel=0 note={pitch} "
                                     f"velocity={PLACEHOLDER_VELOCITY} time=0"))
            events.append((offset, 0, f"note_on channel=0 note={pitch} "
                                      f"velocity=0 time=0"))
    events.sort(key=lambda e: (e[0], e[1]))
    return [e[2] for e in events], np.array([e[0] for e in events], dtype=np.float32)

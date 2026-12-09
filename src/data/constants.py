"""Single source of the physical / label-space constants used across the repo.

Pure Python (no numpy / torch), so any module can import it cheaply via the
repo's flat-import convention (src/data on sys.path). The data and metrics layers
and the preprocessors import from here.

A few deliberately self-contained modules keep their own local copies on purpose,
rather than importing this, so they don't require the data layer on sys.path:
the model heads (src/headA/head_a.py, src/headC/head_c.py, each imported
standalone in tests) and the standalone Kong wrapper (src/kong_wrapper/). If you
change a value here, update those mirrors too.
"""

SAMPLE_RATE = 16_000                         # Kong's input sample rate (Hz)
FRAMES_PER_SECOND = 100                      # Kong's frame rate
OPEN_STRING_MIDI = [40, 45, 50, 55, 59, 64]  # standard tuning, low E -> high e
N_STRINGS = len(OPEN_STRING_MIDI)
MAX_FRET = 19                                # matches TabCNN's output range
BEGIN_NOTE = 21                              # Kong pitch index 0 = MIDI 21 (A0)
N_PITCHES = 88                               # Kong's piano range
IGNORE_INDEX = -100                          # torch cross-entropy default ignore index

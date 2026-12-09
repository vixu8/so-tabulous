# so-tabulous

### Generative-AI Final Project

Our final project explores guitar tablature transcription: given a clip of guitar audio, predict the tab (string and fret played, per note/frame) that was played to produce it. We explore the extent to which a pretrained piano-transcription model can help with guitar tablature transcription.

## Models

| Model | Summary | Path |
|---|---|---|
| **TabCNN** (baseline) | Port of Wiggins & Kim (ISMIR 2019): a CNN over CQT frames → 6×21 fret logits. Independent of Kong. | `src/tabcnn/` |
| **Head A** | Kong features → LayerNorm + projection → a TabCNN-initialized classifier → per-frame fret class per string. | `src/headA/` |
| **Head C** | Use Kong's pitch outputs directly; an MLP only decides which string plays each sounding pitch (fret is derived). | `src/headC/` |
| **AR decoder** | A Transformer decoder that cross-attends to Kong features and emits tab tokens (`BOS, [ONSET,DUR,STRING,FRET]×N, EOS`) autoregressively, with grammar-constrained greedy/beam decoding. We use Decoder1 for comparison against TabCNN, and Decoder2 for comparison against TART. | `src/decoder/` |
| **Diffusion** | A D3RM-inspired absorbing-MASK discrete diffusion model over the tab grid, conditioned on Kong features. | `src/diffusion/` |

## Setup

```bash
python -m pip install -r requirements/dev.txt     # data.txt + model.txt + pytest
```

Set up the Kong encoder (vendored repo + pretrained note weights) — full details in
`src/kong_wrapper/README.md`:

```bash
cd src/kong_wrapper
git clone --depth 1 https://github.com/bytedance/piano_transcription.git \
  third_party/piano_transcription
curl -L 'https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1' \
  -o checkpoints/kong_note_pedal.pth
```

Training/eval of the models needs a GPU; the data pipeline and tests run on CPU.

## Data and preprocessing

Both datasets are packed into Kong-style HDF5 schema so the shared
`TabDataset` loader reads them unchanged (16 kHz int16 audio, MIDI events,
`tab_notes` = `(N,4)` of `[string, fret, onset_s, offset_s]`).

Standard tuning (low E → high e), frets 0–19, 16 kHz audio at 100
frames/s, 10 s windows.

**GuitarSet** (downloaded via `mirdata`):

```bash
python src/data/preprocess_guitarset.py --test_player 05          # writes features/v1/
python src/data/preprocess_guitarset.py --test_player 05 --skip_download
```

**SynthTab**:

```bash
# From a local SynthTab download:
python src/data/preprocess_synthtab.py --synthtab_root <path> --out_dir features/synthtab
# Or stream straight from Box → S3 (resumable), then merge the per-shard manifests:
python scripts/preprocess_synthtab_box.py --s3 s3://<bucket>/features/synthtab ...
python scripts/merge_manifests.py ./manifests --out manifest.csv --stats-dir ./stats
```

**Leave-one-player-out protocol** (same as TabCNN; no validation player): each of the
6 GuitarSet players is the test player once, the other 5 train. `scripts/run_folds.py`
fills `{test}` into a command template and runs all folds; `load_split` builds a fold
from one `features/` folder. Inspect the tokenizer on real data with
`python scripts/tokenizer_stats.py --hdf5_dir features/v1/hdf5s`.

## Training and evaluation

Each model except TabCNN uses two stages for training: **stage 1** trains the task head
on a frozen Kong, **stage 2** continues with LoRA adapting Kong. Each run writes
`final.pt`, logs, and metrics under `runs/<model>/<tag>_test<player>/`; a separate
`eval_*.py` scores it, and `summarize_*.py` averages over folds (mean ± std).

**TabCNN baseline** (needs precomputed CQT spectrograms from the original TabCNN pipeline):

```bash
python src/tabcnn/train.py --data_path ../data/spec_repr/ --epochs 8   # 6-fold, writes results.csv
```

**Head A** (stage 1 needs the matching fold's TabCNN checkpoint):

```bash
python src/headA/train_head_a.py --stage 1 --test_player 05 \
    --tabcnn_checkpoint checkpoints/tabcnn/5/weights.pt --device cuda
python src/headA/train_head_a.py --stage 2 --test_player 05 --device cuda
python src/headA/eval_head_a.py --run_dir runs/head_a/stage1_test05      # usually auto-run by train
python src/headA/summarize_head_a.py --runs runs/head_a --stage stage1
```

**Head C:**

```bash
python src/headC/train_head_c.py --stage 1 --test_player 05
python src/headC/train_head_c.py --stage 2 --test_player 05 --lam 0.2
python src/headC/eval_head_c.py --run_dir runs/head_c/stage1_test05
python src/headC/summarize_head_c.py --runs runs/head_c --stage stage1
```

**AR decoder** — `decoder1` on GuitarSet folds, `decoder2` (TART-style) on SynthTab,
tested zero-shot on GuitarSet:

```bash
python src/decoder/train_decoder.py --arch decoder1 --stage 1 --test_player 05
python src/decoder/train_decoder.py --arch decoder1 --stage 2 --test_player 05
python src/decoder/train_decoder.py --arch decoder2 --stage 1 --train_root features/synthtab
python src/decoder/eval_decoder.py --run_dir runs/decoder1/stage2_test05 --decoding beam
python src/decoder/summarize_decoder.py --arch decoder1 --stage stage2      # decoder2 → zero-shot
```

**Diffusion:**

```bash
python src/diffusion/train_diffusion.py --stage 1 --test_player 05 --amp
python src/diffusion/train_diffusion.py --stage 2 --test_player 05 --amp
python src/diffusion/eval_diffusion.py --run_dir runs/diffusion/stage1_test05
python src/diffusion/summarize_diffusion.py --tag stage1 --folds 00 01 02 03 04 05
```

**All six folds at once** (any model) via the shared runner:

```bash
python scripts/run_folds.py \
    --cmd "python src/headA/train_head_a.py --stage 1 --test_player {test}" \
    --cmd "python src/headA/train_head_a.py --stage 2 --test_player {test}"
python scripts/run_folds.py --dry_run --cmd "..."        # print commands only
```

### Ablations

- **Head A random head:** `--random_head` resets the TabCNN classifier layers.
- **Decoder on a randomly-initialized Kong** (no MAESTRO pretraining, one stage):
  `python src/decoder/train_decoder.py --arch decoder1 --kong_init random --stage 1 --test_player 05 --amp`

## Tests

```bash
python -m pytest -q                      # full suite
```

Some integration tests load the real Kong model and are slow on CPU. On a machine
without a usable GPU, skip those and run the fast suite:

```bash
python -m pytest -q -k "not end_to_end and not reload and not zeroshot"
```

Tests that need the real Kong checkpoint skip themselves when it
isn't set up.
"""Adapter-free Head A trainer: frozen pretrained Kong, then Kong LoRA.

Example (run from repository root):

    python src/headA/train_head_a.py --stage 1 --test_player 05 \
        --tabcnn_checkpoint checkpoints/tabcnn/5/weights.pt \
        --tag noadapter_stage1 --epochs 3 --batch_size 2 --skip_eval

    python src/headA/train_head_a.py --stage 2 --test_player 05 \
        --stage1_dir runs/head_a/noadapter_stage1_test05 \
        --tag noadapter_stage2

Model: Kong (use_adapter=False) -> LayerNorm + trainable projection ->
TabCNN-initialized dense classifier (Linear -> LeakyReLU -> Dropout -> Linear).

Stage 1: Kong frozen; projection + classifier train (default lr 3e-4).
Stage 2: initialize from adapter-free Stage 1; LoRA on Kong plus head train
         (default lr 1e-4).

Matches the project's leave-one-player-out protocol (five players train,
one held out for test); no separate validation player. Test evaluation uses
fixed, predeclared thresholds; use --skip_eval for debugging/pilot runs so
test-fold metrics are not used to tune hyperparameters.

Every epoch logs training loss, predicted and ground-truth sounding percentages,
and saves last.pt. Final stage checkpoint and metrics are in final.pt and
metrics.json. By default, after training, class probabilities for the test
player are cached and evaluated by the unchanged eval_head_a.py.

Old adapter-based checkpoints are intentionally incompatible; do not use
--resume with a checkpoint from the earlier architecture.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for _sub in (HERE, HERE.parent / "data", HERE.parent / "kong_wrapper", HERE.parent / "metrics"):
    if str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

import eval_head_a as ev  # noqa: E402
from head_a import KongHeadA, TabCNNHead, load_tabcnn_head, predict_tab_grid, tab_loss  # noqa: E402
from loader import GuitarSetDataset, collate, load_split  # noqa: E402
from lora import TunableKongEncoder, load_lora_state_dict, lora_parameters, lora_state_dict  # noqa: E402
from tab_metrics import frame_metrics  # noqa: E402

REPO = HERE.parents[1]
DEFAULT_KONG_REPO = HERE.parent / "kong_wrapper" / "third_party" / "piano_transcription"
STAGE_DEFAULTS = {
    1: {"lr": 3e-4, "weight_decay": 1e-4, "epochs": 30},
    2: {"lr": 1e-4, "weight_decay": 0.0, "epochs": 20},
}
FRAME_SOUNDS = (ev.FIXED[0], ev.ARGMAX[0])
ARCHITECTURE = "head_a_no_adapter_ln_leaky_v1"


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def stage1_dir(args):
    return Path(args.stage1_dir or Path(args.out_dir) / f"stage1_test{args.test_player}")


def build_model(args, device):
    """Build adapter-free Stage 1 or initialize adapter-free Stage 2 from Stage 1."""
    torch.manual_seed(args.seed)
    if args.stage == 1 and not args.tabcnn_checkpoint:
        raise ValueError("Stage 1 requires --tabcnn_checkpoint for the same test-player fold")

    encoder = TunableKongEncoder.from_checkpoint(
        args.checkpoint,
        repo_path=args.kong_repo,
        use_adapter=False,
    )
    model = KongHeadA(encoder)
    assert model.encoder.fusion_adapter is None, "Expected an adapter-free encoder"

    if args.stage == 1:
        model.head = load_tabcnn_head(
            args.tabcnn_checkpoint, encoder.feature_dim,
            random_head=args.random_head,
        )
        model.set_stage(1)
        return model.to(device)

    path = stage1_dir(args) / "final.pt"
    stage1 = torch.load(path, map_location="cpu", weights_only=False)
    if stage1.get("architecture") != ARCHITECTURE or stage1.get("use_adapter") is not False:
        raise ValueError(
            f"{path} is not a compatible adapter-free Head A checkpoint. "
            "Train Stage 1 using these new files, then pass its directory with --stage1_dir."
        )
    classifier_dim = stage1["head"]["dense.0.weight"].shape[1]
    model.head = TabCNNHead(encoder.feature_dim, classifier_dim)
    model.head.load_state_dict(stage1["head"], strict=True)
    model.set_stage(2, rank=args.rank, alpha=args.alpha)
    return model.to(device)


def trainable(model):
    """Only Head A + LoRA parameters; no adapter or frozen Kong parameters."""
    lora = lora_parameters(model.encoder.note_model)
    groups = [{"params": list(model.head.parameters())}]
    if lora:
        groups.insert(0, {"params": lora})
    return groups


def _cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def snapshot(model):
    return {
        "lora": lora_state_dict(model.encoder.note_model),
        "head": _cpu_state(model.head),
    }


def restore(model, state):
    if "adapter" in state:
        raise ValueError("This is an old adapter-based checkpoint; do not resume it")
    if state.get("lora"):
        load_lora_state_dict(model.encoder.note_model, state["lora"])
    model.head.load_state_dict(state["head"], strict=True)


def loss_fn(logits, batch):
    loss = tab_loss(logits, batch["tab"], batch["n_valid_frames"])
    return loss, {"tab": loss}


def batch_to(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


@torch.no_grad()
def clip_windows(model, row, root, device):
    """Model output for all of a clip's non-overlapping 10-second windows."""
    ds = GuitarSetDataset(pd.DataFrame([row._asdict()]), root, mode="windows")
    batch = collate([ds[k] for k in range(len(ds))])
    b = batch_to(batch, device)
    return b, model(b["waveform"])


class Logger:
    def __init__(self, path):
        self.path = Path(path)

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        with self.path.open("a") as f:
            f.write(line + "\n")


def sounding_stats(logits, batch):
    """Return sounding counts on valid string-frames; no extra model forward."""
    with torch.no_grad():
        pred = logits.argmax(dim=-1)
        valid = (torch.arange(pred.shape[1], device=pred.device)[None, :]
                 < batch["n_valid_frames"][:, None])
        valid = valid.unsqueeze(-1).expand_as(pred)
        n = int(valid.sum().item())
        predicted = int(((pred > 0) & valid).sum().item())
        expected = int(((batch["tab"] > 0) & valid).sum().item())
        return predicted, expected, n


def run(args, log=None):
    device = pick_device(args.device)
    run_dir = Path(args.out_dir) / f"{args.tag}_test{args.test_player}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = log or Logger(run_dir / "train.log")

    if args.resume and (run_dir / "eval.json").exists():
        log(f"{run_dir} already evaluated; skipping")
        return json.loads((run_dir / "eval.json").read_text())
    if not args.resume and (run_dir / "final.pt").exists():
        raise FileExistsError(f"{run_dir}/final.pt exists. Choose a new --tag to preserve results")
    if not args.resume and (run_dir / "last.pt").exists():
        raise FileExistsError(f"{run_dir}/last.pt exists. Use --resume or a new --tag")

    np.random.seed(args.seed)
    model = build_model(args, device)
    source = (f"TabCNN classifier from {args.tabcnn_checkpoint}" if args.stage == 1
              else f"adapter-free Stage 1 head from {stage1_dir(args)}")
    if args.stage == 1 and args.random_head:
        source += " (classifier layers reset: random-head ablation)"
    log(f"stage {args.stage}; device {device}; run {run_dir}; no adapter; {source}")

    torch.manual_seed(args.seed)
    splits = load_split(args.root, args.test_player)
    train_ds = GuitarSetDataset(
        splits["train"], args.root, mode="random",
        crops_per_clip=args.crops_per_clip,
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    if len(loader) == 0:
        raise ValueError("DataLoader is empty; reduce --batch_size")

    opt = torch.optim.AdamW(trainable(model), lr=args.lr, weight_decay=args.weight_decay)
    n_lora = sum(p.numel() for p in lora_parameters(model.encoder.note_model))
    n_head = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    log(f"train {len(splits['train'])} clips x {args.crops_per_clip} crops = "
        f"{len(train_ds)} per epoch ({len(loader)} steps); "
        f"LoRA {n_lora:,} + head/projection {n_head:,} trainable; "
        f"lr {args.lr}; weight decay {args.weight_decay}; "
        f"grad clip {args.grad_clip}; {args.epochs} epochs")

    history, start = [], 1
    last_path = run_dir / "last.pt"
    if args.resume and last_path.exists():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if last.get("architecture") != ARCHITECTURE:
            raise ValueError(f"{last_path} is not an adapter-free checkpoint")
        restore(model, last["state"])
        opt.load_state_dict(last["optimizer"])
        torch.set_rng_state(last["torch_rng"])
        history, start = last["history"], last["epoch"] + 1
        log(f"resumed after epoch {last['epoch']}")

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        model.train()
        sums, steps = defaultdict(float), 0
        pred_sound_total = true_sound_total = valid_total = 0
        for batch in loader:
            b = batch_to(batch, device)
            logits = model(b["waveform"])
            total, parts = loss_fn(logits, b)

            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.grad_clip
            )
            opt.step()

            predicted, expected, valid = sounding_stats(logits.detach(), b)
            pred_sound_total += predicted
            true_sound_total += expected
            valid_total += valid

            for key, value in {**parts, "total": total}.items():
                sums[key] += value.item()
            steps += 1

        train_parts = {key: value / max(steps, 1) for key, value in sums.items()}
        train_parts["pred_sounding_pct"] = 100 * pred_sound_total / max(valid_total, 1)
        train_parts["true_sounding_pct"] = 100 * true_sound_total / max(valid_total, 1)
        history.append({
            "epoch": epoch,
            "train_loss": train_parts,
            "seconds": time.time() - t0,
        })
        log(f"epoch {epoch:3d}/{args.epochs} | "
            f"train {train_parts['total']:.4f} | "
            f"pred sounding {train_parts['pred_sounding_pct']:.2f}% | "
            f"true sounding {train_parts['true_sounding_pct']:.2f}% | "
            f"{history[-1]['seconds']:.0f} s")

        torch.save({
            "architecture": ARCHITECTURE,
            "epoch": epoch,
            "state": snapshot(model),
            "optimizer": opt.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "history": history,
        }, last_path)

    # Handles --resume when all epochs were already done but evaluation was skipped.
    return finish(args, model, run_dir, history, device, log)


@torch.no_grad()
def build_probs_cache(model, rows, root, cache_dir, device, log=print):
    """Save per-clip probability windows for unchanged eval_head_a.py."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    t0 = time.time()
    for i, row in enumerate(rows.itertuples(index=False)):
        b, logits = clip_windows(model, row, root, device)
        np.savez(
            cache_dir / f"{row.track_id}.npz",
            probs=logits.float().softmax(-1).half().cpu().numpy(),
            tab=b["tab"].cpu().numpy().astype(np.int8),
            n_valid=b["n_valid_frames"].cpu().numpy(),
        )
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            log(f"  cached {i + 1}/{len(rows)} clips, {time.time() - t0:.0f} s")


def frame_eval(cache_dir, track_ids, sounds):
    """Frame-level pitch and tab metrics for fixed/argmax decoding."""
    probs, tab, n_valid = [], [], []
    for track in track_ids:
        with np.load(Path(cache_dir) / f"{track}.npz") as z:
            probs.append(z["probs"])
            tab.append(z["tab"])
            n_valid.append(z["n_valid"])
    probs = torch.from_numpy(np.concatenate(probs)).float()
    tab = torch.from_numpy(np.concatenate(tab))
    n_valid = torch.from_numpy(np.concatenate(n_valid))
    return {
        sound_name(s): frame_metrics(predict_tab_grid(probs, s), tab, n_valid)
        for s in sounds
    }


def sound_name(sound):
    return "argmax" if sound is None else str(sound)


def _summary(name, res, key):
    fm = res[key]
    return (f"{name:>10}: frame @ {key}: pitch P/R/F "
            f"{fm['pitch']['precision']:.3f}/{fm['pitch']['recall']:.3f}/{fm['pitch']['f1']:.3f}, "
            f"tab P/R/F {fm['tab']['precision']:.3f}/{fm['tab']['recall']:.3f}/{fm['tab']['f1']:.3f}")


def finish(args, model, run_dir, history, device, log):
    """Save the current adapter-free model; optionally evaluate held-out player."""
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cache_dir = run_dir / "probs_cache"
    config["cache_dir"] = str(cache_dir)
    state = snapshot(model)
    ckpt = {
        "architecture": ARCHITECTURE,
        "use_adapter": False,
        "head": state["head"],
        "threshold": sound_name(ev.FIXED[0]),
        "epochs": args.epochs,
        "args": config,
        "stage": args.stage,
    }
    if args.stage == 2:
        ckpt.update(lora=state["lora"], lora_config={"rank": args.rank, "alpha": args.alpha})
    torch.save(ckpt, run_dir / "final.pt")

    metrics = {
        "architecture": ARCHITECTURE,
        "stage": args.stage,
        "epochs": args.epochs,
        "threshold": ckpt["threshold"],
        "history": history,
        "args": config,
    }

    if args.skip_eval:
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        log("--skip_eval: saved final.pt and metrics.json; test player not evaluated")
        return metrics

    splits = load_split(args.root, args.test_player)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    log(f"Caching class probabilities for the test player into {cache_dir} ...")
    build_probs_cache(model, splits["test"], args.root, cache_dir, device, log)
    test = {"frame": frame_eval(cache_dir, splits["test"].track_id, FRAME_SOUNDS)}
    metrics["test"] = test
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(_summary("test", test["frame"], sound_name(ev.FIXED[0])))
    log(_summary("test", test["frame"], "argmax"))

    results = ev.run(run_dir, args.workers, log=log)
    if not args.keep_cache:
        shutil.rmtree(cache_dir)
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--tabcnn_checkpoint", help="Stage 1: matching held-out player's TabCNN weights.pt")
    p.add_argument("--random_head", action="store_true", help="Ablation: reset TabCNN classifier Linear weights")
    p.add_argument("--root", default=str(REPO / "features" / "v1"))
    p.add_argument("--test_player", default="05")
    p.add_argument("--tag", default=None, help="run folder prefix (default stage1 / stage2)")
    p.add_argument("--out_dir", default=str(REPO / "runs" / "head_a"))
    p.add_argument("--stage1_dir", default=None,
                   help="Stage 2: adapter-free Stage 1 run directory (containing final.pt)")
    p.add_argument("--checkpoint", default=str(REPO / "src" / "kong_wrapper" / "checkpoints" / "kong_note_pedal.pth"))
    p.add_argument("--kong_repo", default=str(DEFAULT_KONG_REPO))
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--crops_per_clip", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--workers", type=int, default=None, help="note-scoring processes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, cuda, mps, cpu")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep_cache", action="store_true")
    p.add_argument("--skip_eval", action="store_true", help="Skip test evaluation for debug/pilot runs")
    args = p.parse_args(argv)
    args.test_player = args.test_player.zfill(2)
    for key, value in STAGE_DEFAULTS[args.stage].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.tag = args.tag or f"stage{args.stage}"
    if args.workers is None:
        args.workers = max(1, (os.cpu_count() or 2) - 1)
    return args


if __name__ == "__main__":
    run(parse_args())

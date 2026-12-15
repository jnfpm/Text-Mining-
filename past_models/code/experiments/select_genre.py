# Lyrics - run the timed model-selection study from the project directory

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from tensorboard import program

from classification_model import load_excluded_ids
from config import SELECTION_HOURS, SELECTION_MODELS, SELECTION_REPORTS, SELECTION_SEEDS
from experiments.genre_scores import load_json, save_json
from experiments.selection_figures import plot_training
from experiments.selection_search import lock_selection, screen_models, train_finalists
from experiments.song_splits import grouped_folds, make_split
from tools.datasets import load_datasets
from tools.keep_awake import keep_computer_awake


def arguments():
    """Read the PowerShell options for a full study or a small verification run."""
    parser = argparse.ArgumentParser(description="Timed lyrics classification with Optuna TPE")
    parser.add_argument("--hours", type=float, default=SELECTION_HOURS)
    parser.add_argument("--models", nargs="+", choices=SELECTION_MODELS, default=SELECTION_MODELS)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", type=Path, default=Path(SELECTION_REPORTS))
    parser.add_argument("--quick", action="store_true", help="Use a small non-submittable sample")
    parser.add_argument("--copies-only", action="store_true", help="Allow artists in several splits")
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--evaluate", type=Path, help="Reuse a frozen study without retraining")
    args = parser.parse_args()
    if not 0 < args.hours <= 24:
        parser.error("--hours must be positive and at most 24")
    return args


def start_tensorboard(root):
    """Serve the current study on localhost while training continues."""
    dashboard = program.TensorBoard()
    dashboard.configure(argv=[None, "--logdir", str(root.resolve()),
                              "--host", "127.0.0.1", "--port", "0"])
    try:
        print(f"TensorBoard   {dashboard.launch()}", flush=True)
    except (RuntimeError, OSError) as error:
        print(f"Could not start the dashboard. Event logs will still be saved. {error}")
    return dashboard


def prepare_study(args, root, device):
    """Save shared song IDs and all class counts before the first fit."""
    train, _, _ = load_datasets(args.data_dir)
    if args.quick:
        train = train.groupby("tag").sample(n=60, random_state=39)
    frame = make_split(train, SELECTION_SEEDS[0], by_artist=not args.copies_only)
    # Use the same small pilot for all families to leave room for more TPE trials.
    if not args.quick:
        pilot = frame.screen
        frame.loc[pilot, "screen"] = grouped_folds(frame[pilot], 2, 39) == 0
    columns = ["id", "group", "split", "fold", "screen"]
    frame[columns].to_csv(root / "splits.csv", index=False, encoding="utf-8")
    excluded = frame.id.isin(load_excluded_ids(args.data_dir))
    fitting = frame[(frame.split == "train") & ~excluded]
    plot_training(root, fitting, sorted(frame.tag.unique()))
    counts = pd.crosstab(frame.split, frame.tag).to_dict(orient="index")
    session = {
        "started": datetime.now().isoformat(), "hours": args.hours, "device": device,
        "data_dir": str(Path(args.data_dir).resolve()), "models": args.models,
        "counts": counts, "training_counts": fitting.tag.value_counts().to_dict(),
        "screen_counts": fitting[fitting.screen].tag.value_counts().to_dict(),
        "group_artists": not args.copies_only, "quick": args.quick, "seed": SELECTION_SEEDS[0],
        "primary_metric": "f1_macro", "method": "Optuna TPE",
    }
    save_json(root / "session.json", session)
    return frame[frame.split == "validation"]


def run_session(args):
    """Keep 38% for screening, 42% for full fits and 20% for frozen evaluation."""
    start = time.monotonic()
    seconds = args.hours * 3600
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
        print(f"GPU   {torch.cuda.get_device_name()}")
    elif not args.quick and args.models != ["tfidf"]:
        raise RuntimeError("CUDA is unavailable. Use the project's CUDA Python environment.")

    root = args.evaluate
    if root is None:
        prefix = "selection_quick" if args.quick else "selection"
        root = args.output / f"{prefix}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
        root.mkdir(parents=True)
    print(f"Reports   {root.resolve()}")
    print(f"Free disk space   {shutil.disk_usage(root).free / 2**30:.1f} GiB")
    keep_computer_awake()
    if not args.no_dashboard:
        dashboard = start_tensorboard(root)
    if args.evaluate is None:
        valid = prepare_study(args, root, device)
        log = []
        screen_models(root, args.models, start + seconds * 0.38, device, log, args.quick)
        if not args.quick:
            train_finalists(root, start + seconds * 0.80, device, log)
        lock_selection(root, log, valid)

    remaining = start + seconds - time.monotonic()
    command = [sys.executable, "-u", "-m", "experiments.evaluate_selection",
               str(root), device, str(start + seconds - 5)]
    try:
        subprocess.run(command, timeout=max(1, remaining), check=True)
    except subprocess.TimeoutExpired:
        print("Time budget reached. Completed files are preserved.")
        print(f"Continue the frozen evaluation with --evaluate {root}")
        return
    print(f"Results   {root / 'final'}")
    if load_json(root / "session.json")["quick"]:
        print("Quick check only. This small CSV is not a competition submission.")
    else:
        print(f"Chosen submission   {root / 'final' / 'submission.csv'}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_session(arguments())

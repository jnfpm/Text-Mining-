# Lyrics - run one isolated training job so a failed trial cannot end the study

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.tensorboard import SummaryWriter

from experiments.hidden_labels import simulate_labels

from classification_model import load_excluded_ids
from experiments.genre_scores import load_json, save_json
from experiments.train_songs import fit_trial, save_validation


def read_partitions(root, stage):
    """Match saved IDs to lyrics. Never send the holdout into the search."""
    run = load_json(root / "session.json")
    data_dir = Path(run["data_dir"])
    rows = pd.read_csv(root / "splits.csv", encoding="utf-8")
    rows = rows[rows.split != "holdout"]
    songs = pd.read_csv(data_dir / "train.csv", usecols=["id", "tag", "lyrics"],
                        encoding="utf-8")
    songs["lyrics"] = songs.lyrics.fillna("")
    rows = rows.merge(songs, on="id", validate="one_to_one")
    train = rows[rows.split == "train"]
    train = train[~train.id.isin(load_excluded_ids(data_dir))]
    if stage in ("screen", "diagnostic"):
        train = train[train.screen]
    return train, rows[rows.split == "validation"]


def run_job(folder, deadline, device):
    """Read the trial settings from disk and record any failure for later review."""
    settings = load_json(folder / "settings.json")
    train, valid = read_partitions(folder.parent, settings["stage"])
    print(f"Training {len(train):,} songs   Validation {len(valid):,}", flush=True)
    if settings["model"] == "simulation":
        classes = np.array(sorted(train.tag.unique()))
        control, student = simulate_labels(train, valid, folder)
        for label, scores in [("control", control), ("student", student)]:
            with SummaryWriter(str(folder / label)) as writer:
                report = save_validation(folder / label, valid, classes, scores, None, writer)
            save_json(folder / label / "validation.json", report)
        save_json(folder / "validation.json", report)
        return
    fit_trial(settings, train, valid, folder, device, deadline)


if __name__ == "__main__":
    trial_folder = Path(sys.argv[1])
    try:
        run_job(trial_folder, float(sys.argv[2]), sys.argv[3])
    except Exception as error:
        save_json(trial_folder / "failure.json",
                  {"reason": str(error), "traceback": traceback.format_exc()})
        raise

"""Shared steps for the notebook and command line. Default to the submitted checkpoint."""
import argparse
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from classification.config import (DATA_FOLDER, MODEL_FOLDER, OUTPUT_FOLDER, GENRES,
                                   SPLIT_SEED, EXCLUDED_IDS_FILE)
from classification.datasets import (load_datasets, load_excluded_ids, verify_files, saved_split,
                                     align_scores, build_submission)
from classification.training import (load_json, save_json, load_model, train_candidate, predict_ids,
                                     prepare_ids, genre_numbers, validation_loss, make_loss_weights)
from classification.evaluation import evaluate


def sample_rows(frame, fraction):
    size = max(1, round(len(frame) * fraction))
    if size < len(GENRES):
        return frame.sample(n=size, random_state=SPLIT_SEED)
    parts = []
    for _, group in frame.groupby("tag"):
        parts.append(group.sample(n=max(1, round(len(group)*fraction)), random_state=SPLIT_SEED))
    return pd.concat(parts)


def prepare(training=False, fraction=1, hours=1):
    if not 0 < fraction <= 1 or (not training and fraction != 1):
        raise ValueError("Use full data for replay and a positive fraction for training.")
    deadline = time.monotonic() + 3600 * hours
    manifest = load_json(MODEL_FOLDER / "manifest.json")
    files = manifest["files"]
    if training:
        files = {k: files[k] for k in ("final_settings.json", "splits.csv", "selection.json", "search_trials.csv")}
    verify_files(MODEL_FOLDER, files)
    verify_files(DATA_FOLDER, manifest["inputs"])
    settings = load_json(MODEL_FOLDER / "final_settings.json")
    if manifest["classes"] != GENRES or settings["model"] != manifest["model"]:
        raise ValueError("Inconsistent class order or model identity.")
    labelled, test, template = load_datasets(DATA_FOLDER)
    songs = saved_split(labelled, pd.read_csv(MODEL_FOLDER / "splits.csv"))
    exclusions = load_excluded_ids(EXCLUDED_IDS_FILE)
    train = songs[(songs.split == "train") & ~songs.id.isin(exclusions)]
    valid = songs[songs.split == "validation"]
    mode = "evaluation"
    if training:
        mode = "refit"
        if fraction < 1:
            mode = "demo"
            train = sample_rows(train, fraction)
            valid = sample_rows(valid, fraction)
            test = test.sample(frac=fraction, random_state=SPLIT_SEED)
            template = template[template.id.isin(test.id)]
    folder = OUTPUT_FOLDER / mode / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    return dict(train=train, valid=valid, test=test, template=template, settings=settings,
                manifest=manifest, folder=folder, training=training, deadline=deadline,
                exclusions=exclusions)


def cached_scores(frame, name):
    order = pd.read_csv(MODEL_FOLDER / (name + "_order.csv"))
    scores = np.load(MODEL_FOLDER / (name + "_probabilities.npy"))
    return align_scores(frame, order, scores, GENRES)


def fit_or_load(run, device):
    settings = run["settings"]
    if run["training"]:
        return train_candidate(settings, run["train"], run["valid"], device,
                               run["deadline"], run["folder"])
    model = load_model(MODEL_FOLDER, device)
    scores = cached_scores(run["valid"], "validation")
    history = load_json(MODEL_FOLDER / "training_history.json")
    best = next(row for row in history if row["epoch"] == run["manifest"]["epoch"])
    weights = make_loss_weights(settings, genre_numbers(run["train"]), "cpu")
    best["validation_loss"] = validation_loss(scores, genre_numbers(run["valid"]), weights)
    return dict(name=settings["model"], model=model, valid_probabilities=scores, history=history)


def score(run, candidate):
    rule = None if run["training"] else run["manifest"]["multipliers"]
    return evaluate(run["valid"], candidate["valid_probabilities"], rule)


def submit(run, candidate, summary):
    test = run["test"]
    folder = run["folder"]
    if run["training"]:
        model = candidate["model"]
        ids = prepare_ids(model, test.lyrics)
        scores = predict_ids(model["network"], ids, run["settings"]["batch"], run["deadline"])
        np.save(folder / "test_probabilities.npy", scores)
        test[["id"]].to_csv(folder / "test_order.csv", index=False)
    else:
        scores = cached_scores(test, "test")
    predictions = np.asarray(GENRES)[(scores * summary["multipliers"]).argmax(1)]
    submission = build_submission(test.id, predictions, run["template"])
    submission.to_csv(folder / "submission.csv", index=False)
    best = max(candidate["history"], key=lambda row: row["validation_f1_macro"])
    save_json(dict(model=candidate["name"], settings=run["settings"], epoch=best["epoch"],
                   classes=GENRES, split=run["manifest"]["files"]["splits.csv"],
                   training_rows=len(run["train"]), **summary), folder / "result.json")
    return submission


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", type=float, help="Fraction for a separate small training run")
    parser.add_argument("--hours", type=float, default=1)
    parser.add_argument("--no-training", action="store_true", help="Replay (default)")
    args = parser.parse_args()
    if args.demo is not None and (args.no_training or not 0 < args.demo < 1):
        parser.error("Choose a demo fraction between zero and one without --no-training.")
    run = prepare(args.demo is not None, args.demo or 1, args.hours)
    candidate = fit_or_load(run, "cuda" if torch.cuda.is_available() else "cpu")
    summary, _ = score(run, candidate)
    submit(run, candidate, summary)
    print(summary, run["folder"])


if __name__ == "__main__":
    main()

# Lyrics - evaluate frozen decisions once and export one prediction per submission ID

import gc
import shutil
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from experiments.genre_scores import (
    compare_to_roberta, decision_scores, describe, load_json, save_json,
)
from experiments.selection_figures import plot_coverage, plot_results
from experiments.train_songs import SavedModel
from tools.datasets import build_submission, load_datasets


def read_evaluation_data(root):
    """Load labelled holdout and unlabelled submission rows only after selection."""
    lock = load_json(root / "selection.lock.json")
    session = load_json(root / "session.json")
    rows = pd.read_csv(root / "splits.csv", encoding="utf-8")
    songs, test, template = load_datasets(session["data_dir"])
    songs.lyrics = songs.lyrics.fillna("")
    test.lyrics = test.lyrics.fillna("")
    rows = rows.merge(songs, on="id", validate="one_to_one")
    if session["quick"]:
        test = test.head(60)
        template = template[template.id.isin(test.id)]
    return lock, rows[rows.split == "holdout"], rows[rows.split == "validation"], test, template


def predict_member(root, settings, holdout, test, device, deadline):
    """Reload a single saved fit. Neither the labels nor metadata enter prediction."""
    model = SavedModel(root / settings["trial"], device)
    scores, coverage, _ = model.predict(holdout[["lyrics"]], deadline)
    submission, _, _ = model.predict(test[["lyrics"]], deadline)
    return scores, submission, coverage


def combine_scores(root, name, members, values):
    """Apply a frozen probability mean or the validation-trained stack."""
    scores = [values[member] for member in members]
    if name == "stack":
        return joblib.load(root / "combiner.joblib").predict_proba(np.hstack(scores))
    return np.mean(scores, axis=0)


def score_candidate(root, name, candidate, holdout, test, template, classes, outputs):
    """Write the actual decisions, probabilities, IDs and error counts for one model."""
    scores, submission, coverage = outputs
    predicted = decision_scores(scores, candidate["rule"]).argmax(1)
    tags = classes[decision_scores(submission, candidate["rule"]).argmax(1)]
    result = build_submission(test.id, tags, template)
    result.to_csv(root / f"{name}.csv", index=False, encoding="utf-8")
    np.savez_compressed(root / f"{name}.npz", holdout_ids=holdout.id.to_numpy(),
                        holdout=scores, test_ids=test.id.to_numpy(),
                        submission=submission, classes=classes, predicted=predicted)
    if coverage is not None:
        np.save(root / f"{name}_coverage.npy", coverage)
    return describe(holdout, scores, predicted, classes, coverage), classes[predicted]


def evaluation_order(lock):
    """Finish the winning submission first, including its dependencies."""
    ordered = []
    def visit(name):
        """Add each required model once, before the ensemble that uses it."""
        if name in ordered:
            return
        for member in lock["candidates"][name].get("members", []):
            visit(member)
        ordered.append(name)
    visit(lock["winner"])
    for name in lock["candidates"]:
        visit(name)
    return ordered


def evaluate(root, device, deadline):
    """Finish all predictions before spending any spare time on explanations."""
    lock, holdout, valid, test, template = read_evaluation_data(root)
    classes = np.array(lock["classes"])
    output = root / "final"
    output.mkdir(exist_ok=True)
    predictions = {}
    reports = {}
    holdout_scores = {}
    submission_scores = {}
    coverage = {}
    for name in evaluation_order(lock):
        print(f"\nScoring locked model {name}", flush=True)
        started = time.monotonic()
        candidate = lock["candidates"][name]
        try:
            if "trial" in candidate:
                results = predict_member(root, candidate, holdout, test, device, deadline)
            else:
                members = candidate["members"]
                scores = combine_scores(root, name, members, holdout_scores)
                submission = combine_scores(root, name, members, submission_scores)
                results = scores, submission, None
            holdout_scores[name], submission_scores[name], records = results
            if records is not None:
                coverage[name] = records
            reports[name], predictions[name] = score_candidate(
                output, name, candidate, holdout, test, template, classes, results)
            reports[name]["inference_seconds"] = round(time.monotonic() - started, 2)
            save_json(output / "holdout.json", reports)
            print(f"{name}   holdout macro F1 {reports[name]['f1_macro']:.4f}")
            if name == lock["winner"]:
                shutil.copyfile(output / f"{name}.csv", output / "submission.csv")
        except Exception:
            save_json(output / f"{name}_failure.json", {"traceback": traceback.format_exc()})
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()

    if not predictions:
        raise RuntimeError("No frozen models could be evaluated.")
    comparisons = compare_to_roberta(holdout, predictions, classes)
    save_json(output / "against_roberta.json", comparisons)
    plot_coverage(output, holdout, coverage)
    plot_results(output, holdout, predictions, reports, lock)
    if not (output / "submission.csv").exists():
        raise RuntimeError("The chosen model failed. See the failure report in final.")

    from experiments.song_explanations import explain_finalists
    explain_finalists(root, valid, lock, device, deadline)
    return reports


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]))

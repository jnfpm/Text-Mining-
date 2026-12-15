# Lyrics - TPE screening, full training and frozen selection

import subprocess
from datetime import datetime
import sys
import time

import joblib
import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import SELECTION_SEEDS
from experiments.genre_scores import describe, load_json, save_json
from experiments.selection_plan import matched_trial, suggest_settings
from experiments.train_songs import save_validation


def run_trial(root, settings, seconds, device, log):
    """Run a separate Python process with a hard timeout and record the result."""
    name = settings["model"]
    stage = settings["stage"]
    folder = root / f"{len(log):03}_{stage}_{name}"
    folder.mkdir()
    save_json(folder / "settings.json", settings)
    print(f"\n{folder.name}   budget {seconds / 60:.1f} min", flush=True)
    print(settings, flush=True)
    started = time.monotonic()
    command = [sys.executable, "-u", "-m", "experiments.selection_worker",
               str(folder), str(started + seconds * 0.97), device]
    record = {"trial": folder.name, "model": name, "stage": stage, "settings": settings,
              "started": datetime.now().isoformat()}
    try:
        job = subprocess.run(command, timeout=seconds, check=False)
        record["exit_code"] = job.returncode
    except subprocess.TimeoutExpired:
        record["timeout"] = True
    record["seconds"] = round(time.monotonic() - started, 2)
    if (folder / "validation.json").exists():
        report = load_json(folder / "validation.json")
        record["score"] = report["metrics"]["f1_macro"]
        print(f"Validation macro F1 {record['score']:.4f}   {record['seconds']:.0f} seconds")
    else:
        record["score"] = None
        if not (folder / "failure.json").exists():
            save_json(folder / "failure.json", record)
        print(f"Trial incomplete. See {folder / 'failure.json'}")
    log.append(record)
    save_json(root / "trials.json", log)
    return record


def screen_models(root, models, deadline, device, log, quick=False):
    """Give each family a turn before starting a second round."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    studies = {}
    failures = dict.fromkeys(models, 0)
    for name in models:
        sampler = optuna.samplers.TPESampler(seed=39, n_startup_trials=2)
        studies[name] = optuna.create_study(direction="maximize", sampler=sampler)

    for number in range(30):
        order = models.copy()
        if number == 2 and "roberta" in models and not quick:
            order.append("longformer")
            studies["longformer"] = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=39))
            failures["longformer"] = 0
        for i, name in enumerate(tqdm(order, desc=f"Screen {number + 1}")):
            remaining = deadline - time.monotonic()
            if remaining < 40:
                return
            if failures[name] >= 2:
                continue
            study = studies[name]
            fixed = matched_trial(name, len(study.trials))
            if fixed:
                study.enqueue_trial(fixed)
            trial = study.ask()
            settings = suggest_settings(trial, name)
            settings.update(stage="screen", optuna_trial=trial.number)
            if quick:
                settings["epochs"] = 1
                settings["glove"] = False
                settings["letters"] = False
            # Protect later families from a slow first trial or download.
            limit = min(remaining, 2400)
            if number == 0:
                limit = min(limit, remaining / (len(order) - i))
            record = run_trial(root, settings, limit, device, log)
            if record["score"] is None:
                failures[name] += 1
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            else:
                failures[name] = 0
                study.tell(trial, record["score"])
        if number == 0 and not quick and "tfidf" in models:
            remaining = deadline - time.monotonic()
            if remaining > 300:
                settings = {"model": "simulation", "stage": "diagnostic", "seed": 39}
                run_trial(root, settings, min(900, remaining), device, log)
        if quick or all(failures[name] >= 2 for name in models):
            return


def strongest_trials(log, stage):
    """Rank the best completed run from each family using validation only."""
    winners = {}
    for trial in log:
        if trial["stage"] != stage or trial["score"] is None:
            continue
        name = trial["model"]
        if name not in winners or trial["score"] > winners[name]["score"]:
            winners[name] = trial
    return sorted(winners.values(), key=lambda trial: trial["score"], reverse=True)


def train_finalists(root, deadline, device, log):
    """Prioritize full-data fits, then matched seeds of the strongest neural model."""
    finalists = strongest_trials(log, "screen")
    for i, record in enumerate(finalists):
        remaining = deadline - time.monotonic()
        if remaining < 120:
            return
        settings = record["settings"].copy()
        settings["stage"] = "full"
        # Reserve a minimum share for remaining models. Reuse unused time.
        share = remaining / (len(finalists) - i)
        limit = min(remaining, share * 1.5, max(900, record["seconds"] * 16))
        run_trial(root, settings, limit, device, log)

    for record in strongest_trials(log, "full"):
        if record["model"] == "tfidf":
            continue
        for seed in SELECTION_SEEDS[1:]:
            remaining = deadline - time.monotonic()
            if remaining < record["seconds"] * 1.05:
                return
            settings = record["settings"].copy()
            settings.update(stage="repeat", seed=seed)
            run_trial(root, settings, remaining, device, log)
        break


def aligned_probabilities(root, trial, valid, classes):
    """Refuse to combine scores unless the IDs and genre columns match exactly."""
    with np.load(root / trial / "validation.npz") as scores:
        if not np.array_equal(scores["ids"], valid.id.to_numpy()):
            raise ValueError(f"{trial} has different validation IDs")
        if not np.array_equal(scores["classes"], classes):
            raise ValueError(f"{trial} has different genre columns")
        return scores["probabilities"]


def add_blend(root, name, members, inputs, valid, classes, candidates):
    """Compare probability averaging after the same grouped decision fitting."""
    folder = root / name
    folder.mkdir()
    probabilities = np.mean([inputs[member] for member in members], axis=0)
    with SummaryWriter(str(folder / "events")) as writer:
        report = save_validation(folder, valid, classes, probabilities, None, writer)
    save_json(folder / "validation.json", report)
    inputs[name] = probabilities
    candidates[name] = {"members": members, "rule": report["rule"],
                        "score": report["metrics"]["f1_macro"]}


def add_stack(root, members, inputs, valid, classes, candidates):
    """Cross-fit a logistic combiner on predictions from held-out validation songs."""
    features = np.hstack([inputs[member] for member in members])
    folds = valid.fold.to_numpy()
    truth = valid.tag.to_numpy()
    probabilities = np.zeros((len(valid), len(classes)))
    for fold in np.unique(folds):
        held = folds == fold
        model = LogisticRegression(max_iter=500).fit(features[~held], truth[~held])
        probabilities[held] = model.predict_proba(features[held])
    metrics = describe(valid, probabilities, probabilities.argmax(1), classes)
    model = LogisticRegression(max_iter=500).fit(features, truth)
    joblib.dump(model, root / "combiner.joblib")
    save_json(root / "stack.json", metrics)
    candidates["stack"] = {"members": members, "rule": {"method": "raw"},
                           "score": metrics["f1_macro"]}


def lock_selection(root, log, valid):
    """Write all model choices, ensemble members and rules before scoring the holdout."""
    best = strongest_trials(log, "screen")
    # Compare screen and full fits on the same validation rows.
    finalists = {row["model"]: row for row in best}
    for row in strongest_trials(log, "full"):
        if row["score"] >= finalists[row["model"]]["score"]:
            finalists[row["model"]] = row
    if not finalists:
        raise RuntimeError(f"No successful trials. Check {root / 'trials.json'}.")
    classes = np.array(sorted(valid.tag.unique()))
    candidates = {}
    inputs = {}
    for name, row in finalists.items():
        trial = row["trial"]
        report = load_json(root / trial / "validation.json")
        inputs[name] = aligned_probabilities(root, trial, valid, classes)
        candidates[name] = {"trial": trial, "score": row["score"], "rule": report["rule"]}

    members = list(candidates)
    if len(members) > 1:
        add_blend(root, "average", members, inputs, valid, classes, candidates)
        add_stack(root, members, inputs, valid, classes, candidates)
    if "roberta" in inputs and "deberta" in inputs:
        add_blend(root, "encoder_blend", ["roberta", "deberta"], inputs,
                  valid, classes, candidates)

    repeats = [trial for trial in log if trial["stage"] == "repeat" and trial["score"] is not None]
    if repeats:
        name = repeats[0]["model"]
        if finalists[name]["stage"] == "full":
            members = [name]
            for row in repeats:
                key = f"{name}_{row['settings']['seed']}"
                report = load_json(root / row["trial"] / "validation.json")
                candidates[key] = {"trial": row["trial"], "score": row["score"],
                                   "rule": report["rule"]}
                inputs[key] = aligned_probabilities(root, row["trial"], valid, classes)
                members.append(key)
            add_blend(root, "seed_average", members, inputs, valid, classes, candidates)

    winner = max(candidates, key=lambda key: candidates[key]["score"])
    lock = {"winner": winner, "classes": classes.tolist(), "candidates": candidates,
            "metric": "validation macro F1", "families": list(finalists)}
    summary = {}
    for trial in log:
        family = trial["model"]
        if family not in summary:
            summary[family] = {"trials": 0, "completed": 0, "seconds": 0, "scores": []}
        entry = summary[family]
        entry["trials"] += 1
        entry["seconds"] += trial["seconds"]
        if trial["score"] is not None:
            entry["completed"] += 1
            entry["scores"].append(trial["score"])
    save_json(root / "search_summary.json", summary)
    save_json(root / "selection.lock.json", lock)
    print(f"Locked winner {winner}   validation macro F1 {candidates[winner]['score']:.4f}")
    return lock

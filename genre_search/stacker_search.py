# Stacker search - random search over the second step of the model
#
# The second step reads the SVM's six genre scores plus some song measurements and
# chooses the genre with boosted trees. One trial = one random choice of:
#   - which text trial gives the SVM scores (one of the best of text_search)
#   - which measurements join them (the 16 layout numbers and/or groups of project numbers)
#   - the tree settings and how the genres are weighted
# Each trial is scored with 5-fold cross-validation, with plain argmax and with genre
# offsets (tuned on 4/5 of the songs, scored on the other 1/5). It saves its settings and
# scores (genre_search/results/stacker) and its trees, test probabilities and a Kaggle
# file (data/cache/genre_search/stacker).
#
# Run from the project folder:  python -m genre_search.stacker_search --trials 40

import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_predict
from sklearn.utils.class_weight import compute_sample_weight

from genre_search.search_tools import (
    CACHE_FOLDER, GENRES, RESULTS_FOLDER, SEED, STACKER_FOLD_SEED, genre_f1_scores,
    honest_offset_score, load_json, load_songs, macro_f1, save_json, tune_offsets, write_log,
)
from genre_search.text_search import LOG_PATH as TEXT_LOG_PATH
from genre_search.text_search import inverse_f1_weights

TRIAL_RESULTS = RESULTS_FOLDER / "stacker"
TRIAL_FILES = CACHE_FOLDER / "stacker"
LOG_PATH = RESULTS_FOLDER / "stacker_trials.csv"
TOP_TEXT_TRIALS = 3        # the stacker only uses the best text trials

TREE_CHOICES = {
    "learning_rate": [0.03, 0.05, 0.08, 0.1],
    "max_leaf_nodes": [15, 31, 63],
    "max_iter": [200, 500, 1000],
    "l2_regularization": [0, 1, 3],
    "min_samples_leaf": [20, 50, 100],
}
WEIGHT_CHOICES = ["none", "inverse_f1", "balanced", "square_root_balanced"]

# trial 0 is the simple recipe of the genre_phrases notebook, as a reference
BASELINE_TREES = {"learning_rate": 0.08, "max_leaf_nodes": 15, "max_iter": 200,
                  "l2_regularization": 1, "min_samples_leaf": 20}


def best_text_trials():
    """returns the names of the best text trials, judged by the simple stack score."""
    text_log = pd.read_csv(TEXT_LOG_PATH)
    text_log = text_log.sort_values("stack_macro_f1", ascending=False)
    return text_log["trial"].head(TOP_TEXT_TRIALS).tolist()


def make_trial_list(number_of_trials, text_trials, number_groups):
    """draws the settings of every stacker trial with scikit-learn's ParameterSampler.

    trial 0 is always the simple recipe of the genre_phrases notebook, as a reference
    returns a list of settings dictionaries
    """
    trials = [{"text_trial": text_trials[0], "layout": True, "groups": [],
               "trees": BASELINE_TREES, "weights": "inverse_f1"}]

    # every choice is a list; each group of project numbers is either in or out
    choices = {"text_trial": text_trials, "layout": [True, False], "weights": WEIGHT_CHOICES}
    for name, options in TREE_CHOICES.items():
        choices[name] = options
    for group in number_groups:
        choices[f"group {group}"] = [False, True]

    sampler = ParameterSampler(choices, n_iter=number_of_trials - 1, random_state=SEED)
    for drawn in sampler:
        trees = {}
        for name in TREE_CHOICES:
            trees[name] = drawn[name]
        groups = []
        for group in number_groups:
            if drawn[f"group {group}"]:
                groups.append(group)
        trials.append({"text_trial": drawn["text_trial"], "layout": drawn["layout"],
                       "groups": groups, "trees": trees, "weights": drawn["weights"]})
    return trials


def build_inputs(settings, split, number_groups):
    """puts the SVM scores and the chosen measurements side by side.

    split: "train" (out-of-fold scores) or "test"
    returns a DataFrame with one row per song
    """
    text_files = CACHE_FOLDER / "text" / settings["text_trial"]
    if split == "train":
        scores = np.load(text_files / "out_of_fold.npy")
    else:
        scores = np.load(text_files / "test_scores.npy")
    score_columns = []
    for genre in GENRES:
        score_columns.append(f"svm {genre}")
    parts = [pd.DataFrame(scores, columns=score_columns)]

    if settings["layout"]:
        parts.append(pd.read_pickle(CACHE_FOLDER / f"layout_{split}.pkl"))
    if len(settings["groups"]) > 0:
        project = pd.read_pickle(CACHE_FOLDER / f"project_{split}.pkl")
        columns = []
        for group in settings["groups"]:
            columns.extend(number_groups[group])
        parts.append(project[columns].reset_index(drop=True))
    return pd.concat(parts, axis=1)


def song_weights(settings, labels):
    """returns the training weight of every song (or None for equal weights)."""
    if settings["weights"] == "inverse_f1":
        text_files = CACHE_FOLDER / "text" / settings["text_trial"]
        scores = np.load(text_files / "out_of_fold.npy")
        return inverse_f1_weights(labels, scores)
    if settings["weights"] == "balanced":
        return compute_sample_weight("balanced", labels)
    if settings["weights"] == "square_root_balanced":
        return np.sqrt(compute_sample_weight("balanced", labels))
    return None


def run_trial(trial_number, settings, number_groups, labels, test_ids):
    """runs one stacker trial and saves its scores, model and Kaggle file."""
    name = f"stacker_{trial_number:03d}"
    start = time.perf_counter()

    # --- Step 1: out-of-fold probabilities of the trees ---
    inputs = build_inputs(settings, "train", number_groups)
    weights = song_weights(settings, labels)
    trees = HistGradientBoostingClassifier(early_stopping=True, random_state=SEED,
                                           **settings["trees"])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=STACKER_FOLD_SEED)
    probabilities = cross_val_predict(trees, inputs, labels, cv=folds, method="predict_proba",
                                      n_jobs=5, params={"sample_weight": weights})
    log_probabilities = np.log(np.clip(probabilities, 1e-9, 1))
    plain = macro_f1(labels, log_probabilities.argmax(axis=1))
    with_offsets, offset_predictions = honest_offset_score(log_probabilities, labels)

    # --- Step 2: final trees on all songs, offsets from all out-of-fold probabilities ---
    final_trees = clone(trees).fit(inputs, labels, sample_weight=weights)
    offsets = tune_offsets(log_probabilities, labels)
    test_inputs = build_inputs(settings, "test", number_groups)
    test_probabilities = final_trees.predict_proba(test_inputs)
    test_log = np.log(np.clip(test_probabilities, 1e-9, 1))

    # --- Step 3: save the model, the test probabilities and two Kaggle files ---
    files = TRIAL_FILES / name
    files.mkdir(parents=True, exist_ok=True)
    joblib.dump({"settings": settings, "trees": final_trees, "offsets": offsets},
                files / "model.joblib")
    np.save(files / "test_probabilities.npy", test_probabilities.astype(np.float32))
    plain_tags = GENRES[test_log.argmax(axis=1)]
    offset_tags = GENRES[(test_log + offsets).argmax(axis=1)]
    pd.DataFrame({"id": test_ids, "tag": plain_tags}).to_csv(files / "submission_plain.csv",
                                                             index=False)
    pd.DataFrame({"id": test_ids, "tag": offset_tags}).to_csv(files / "submission_offsets.csv",
                                                              index=False)

    result = {
        "trial": name,
        "macro_f1": round(plain, 4),
        "offsets_macro_f1": round(with_offsets, 4),
        "text_trial": settings["text_trial"],
        "layout": settings["layout"],
        "groups": "+".join(settings["groups"]),
        "weights": settings["weights"],
        "trees": settings["trees"],
        "columns": int(inputs.shape[1]),
        "offsets": dict(zip(GENRES.tolist(), np.round(offsets, 2).tolist())),
        "genre_f1_with_offsets": genre_f1_scores(labels, offset_predictions),
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "files": str(files),
    }
    save_json(result, TRIAL_RESULTS / f"{name}.json")
    print(f"{name}: plain {plain:.4f} | offsets {with_offsets:.4f} | {settings}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="random search of the stacker")
    parser.add_argument("--trials", type=int, default=40)
    arguments = parser.parse_args()

    songs, labels, test_ids, test_songs = load_songs()
    number_groups = load_json(CACHE_FOLDER / "number_groups.json")
    text_trials = best_text_trials()
    print(f"Best text trials: {text_trials}", flush=True)

    trials = make_trial_list(arguments.trials, text_trials, number_groups)
    for trial_number, settings in enumerate(trials):
        result_path = TRIAL_RESULTS / f"stacker_{trial_number:03d}.json"
        if result_path.exists():
            continue
        run_trial(trial_number, settings, number_groups, labels, test_ids)
        write_log(TRIAL_RESULTS, LOG_PATH, "macro_f1")
    write_log(TRIAL_RESULTS, LOG_PATH, "macro_f1")


if __name__ == "__main__":
    main()

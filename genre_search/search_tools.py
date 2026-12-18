# Search tools - data, folds, scores and logging shared by the genre search scripts
#
# Every search trial is judged the same way: 5-fold stratified cross-validation on the
# whole training set (seed 42), macro F1. The small results (settings and scores) go to
# genre_search/results, the big files (models, scores per song) to data/cache/genre_search,
# which git ignores.

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
DATA_FOLDER = PROJECT_FOLDER / "data"
CACHE_FOLDER = DATA_FOLDER / "cache" / "genre_search"
RESULTS_FOLDER = PROJECT_FOLDER / "genre_search" / "results"

GENRES = np.array(["country", "misc", "pop", "rap", "rb", "rock"])
SEED = 42
NUMBER_OF_FOLDS = 5
STACKER_FOLD_SEED = 1   # the trees get their own folds, as in the original stack
OFFSET_FOLD_SEED = 7    # offsets are tuned on 4/5 and scored on the other 1/5


def load_songs():
    """reads the training and test lyrics.

    returns train lyrics, train genre numbers (0-5), test ids and test lyrics
    """
    train = pd.read_csv(DATA_FOLDER / "train.csv", usecols=["lyrics", "tag"])
    test = pd.read_csv(DATA_FOLDER / "test.csv", usecols=["id", "lyrics"])
    train_lyrics = train["lyrics"].fillna("").tolist()
    test_lyrics = test["lyrics"].fillna("").tolist()
    labels = np.searchsorted(GENRES, train["tag"].to_numpy())
    return train_lyrics, labels, test["id"].to_numpy(), test_lyrics


def make_folds(labels, seed=SEED):
    """returns the list of (training rows, validation rows) pairs of the 5 folds."""
    splitter = StratifiedKFold(n_splits=NUMBER_OF_FOLDS, shuffle=True, random_state=seed)
    empty_features = np.zeros(len(labels))
    return list(splitter.split(empty_features, labels))


def make_trees(settings, seed):
    """builds the boosted trees from a dictionary of settings.

    settings that are missing keep scikit-learn's default value
    returns an untrained HistGradientBoostingClassifier
    """
    return HistGradientBoostingClassifier(
        learning_rate=settings.get("learning_rate", 0.1),
        max_leaf_nodes=settings.get("max_leaf_nodes", 31),
        max_iter=settings.get("max_iter", 100),
        l2_regularization=settings.get("l2_regularization", 0.0),
        min_samples_leaf=settings.get("min_samples_leaf", 20),
        early_stopping=settings.get("early_stopping", "auto"),
        random_state=seed,
    )


def macro_f1(labels, predictions):
    """macro F1 from a confusion matrix (much faster than sklearn inside loops).

    returns the average of the six genre F1 scores
    """
    number_of_genres = len(GENRES)
    cells = labels * number_of_genres + predictions
    counts = np.bincount(cells, minlength=number_of_genres * number_of_genres)
    matrix = counts.reshape(number_of_genres, number_of_genres)
    true_positives = np.diag(matrix)
    predicted_and_true = matrix.sum(axis=0) + matrix.sum(axis=1)
    genre_f1 = 2 * true_positives / np.maximum(predicted_and_true, 1)
    return float(np.mean(genre_f1))


def tune_offsets(log_probabilities, labels, rounds=2):
    """finds one number per genre to add to the log-probabilities before argmax.

    tries 81 values for one genre while the others stay fixed, keeps the best,
    and goes through all genres twice
    returns the six offsets
    """
    grid = np.linspace(-2, 2, 81)
    offsets = np.zeros(len(GENRES))
    best_score = macro_f1(labels, log_probabilities.argmax(axis=1))
    for round_number in range(rounds):
        for genre in range(len(GENRES)):
            for value in grid:
                trial = offsets.copy()
                trial[genre] = value
                score = macro_f1(labels, (log_probabilities + trial).argmax(axis=1))
                if score > best_score:
                    best_score = score
                    offsets = trial
    return offsets


def honest_offset_score(log_probabilities, labels):
    """macro F1 with offsets, tuned on 4/5 of the songs and applied to the other 1/5.

    returns the score and the predictions
    """
    predictions = np.zeros(len(labels), dtype=int)
    for tune_rows, score_rows in make_folds(labels, seed=OFFSET_FOLD_SEED):
        offsets = tune_offsets(log_probabilities[tune_rows], labels[tune_rows])
        shifted = log_probabilities[score_rows] + offsets
        predictions[score_rows] = shifted.argmax(axis=1)
    return macro_f1(labels, predictions), predictions


def genre_f1_scores(labels, predictions):
    """returns a dictionary {genre: F1} rounded to 4 decimals."""
    scores = {}
    for number, genre in enumerate(GENRES):
        is_true = labels == number
        is_predicted = predictions == number
        both = np.sum(is_true & is_predicted)
        total = np.sum(is_true) + np.sum(is_predicted)
        scores[genre] = round(float(2 * both / max(total, 1)), 4)
    return scores


def save_json(data, path):
    """writes a dictionary to a JSON file (creates the folder if needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_json(path):
    """reads a JSON file and returns its dictionary."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def write_log(folder, log_path, sort_column):
    """joins every trial JSON of a folder into one CSV log, best trial first.

    returns the log as a DataFrame
    """
    rows = []
    for trial_path in sorted(folder.glob("*.json")):
        trial = load_json(trial_path)
        row = {}
        for key, value in trial.items():
            if isinstance(value, dict):
                for inner_key, inner_value in value.items():
                    row[f"{key}.{inner_key}"] = inner_value
            else:
                row[key] = value
        rows.append(row)
    log = pd.DataFrame(rows)
    if len(log) > 0:
        log = log.sort_values(sort_column, ascending=False)
        log.to_csv(log_path, index=False, encoding="utf-8")
    return log

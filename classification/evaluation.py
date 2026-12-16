"""Scores on the grouped validation split and diagnostics for the fitted model."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from classification.config import GENRES, SPLIT_SEED, BIAS_FOLDS
from classification.datasets import grouped_folds
from classification.training import genre_numbers

BIAS_STEPS = [0.4, 0.2, 0.1, 0.05]
MIN_SONGS_FOR_BIAS = 20


def fit_bias(probabilities, labels):
    """find one multiplier per genre that raises the macro f1 (coordinate search).

    plain argmax favours pop and rap; a bigger multiplier lets rb and country win
    more often. each genre is moved up and down by smaller and smaller steps.
    """
    log_offsets = np.zeros(len(GENRES))
    songs_per_genre = np.bincount(labels, minlength=len(GENRES))
    best_score = f1_score(labels, probabilities.argmax(1), average="macro")
    for step in BIAS_STEPS:
        for genre in range(len(GENRES)):
            if songs_per_genre[genre] < MIN_SONGS_FOR_BIAS:
                continue
            start_value = log_offsets[genre]
            for change in [-step, step]:
                candidate = log_offsets.copy()
                candidate[genre] = start_value + change
                predicted = (probabilities * np.exp(candidate)).argmax(1)
                score = f1_score(labels, predicted, average="macro")
                if score > best_score:
                    best_score = score
                    log_offsets = candidate
    bias = np.exp(log_offsets)
    return bias / bias.mean()


def apply_bias(probabilities, bias):
    """return the predicted genre numbers after multiplying by the per-genre bias."""
    return (probabilities * bias).argmax(1)


def cross_fit_bias(probabilities, labels, folds):
    """Return the attempted out-of-fold score and predictions before rule selection."""
    predicted = np.zeros(len(labels), dtype=int)
    for fold in np.unique(folds):
        is_held_out = folds == fold
        bias = fit_bias(probabilities[~is_held_out], labels[~is_held_out])
        predicted[is_held_out] = apply_bias(probabilities[is_held_out], bias)
    return f1_score(labels, predicted, average="macro"), predicted


# --- Metrics ---

def describe_predictions(true_labels, predicted_labels):
    """accuracy, macro f1 and per-genre precision, recall, f1, missed and extra songs."""
    report = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "f1_macro": float(f1_score(true_labels, predicted_labels, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, predicted_labels)),
    }
    genre_range = list(range(len(GENRES)))
    table = confusion_matrix(true_labels, predicted_labels, labels=genre_range)
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=genre_range, zero_division=0)
    report["confusion"] = table.tolist()
    report["per_genre"] = {}
    for genre in genre_range:
        report["per_genre"][GENRES[genre]] = {
            "precision": float(precision[genre]),
            "recall": float(recall[genre]),
            "f1": float(f1[genre]),
            "support": int(support[genre]),
            # missed: songs of this genre given another genre
            "missed": int(support[genre] - table[genre, genre]),
            # extra: other songs given this genre
            "extra": int(table[:, genre].sum() - table[genre, genre]),
        }
    return report

def evaluate(valid, probabilities, rule=None):
    """Audit the attempted adjustment separately. Use the frozen rule for deployment."""
    labels = genre_numbers(valid)
    plain = probabilities.argmax(1)
    raw = describe_predictions(labels, plain)
    attempted = None
    predicted = plain
    if valid.groupby("tag").group.nunique().reindex(GENRES, fill_value=0).min() >= BIAS_FOLDS:
        folds = grouped_folds(valid, BIAS_FOLDS, SPLIT_SEED)
        attempted, adjusted = cross_fit_bias(probabilities, labels, folds)
        if rule is None and attempted > raw["f1_macro"]:
            rule = fit_bias(probabilities, labels)
            predicted = adjusted
    if rule is None:
        rule = np.ones(len(GENRES))
    elif np.all(np.asarray(rule) == 1):
        predicted = plain
    elif predicted is plain:
        predicted = apply_bias(probabilities, rule)
    report = describe_predictions(labels, predicted)
    return {"plain_macro_f1": raw["f1_macro"], "attempted_macro_f1": attempted,
            "multipliers": list(rule), "validation": report}, predicted


def intervals(valid, predicted, repeats=2000):
    """Resample whole groups with replacement, keeping the model and predictions fixed."""
    _, groups = np.unique(valid.group, return_inverse=True)
    n = groups.max() + 1
    k = len(GENRES)
    codes = groups * k * k + genre_numbers(valid) * k + predicted
    counts = np.bincount(codes, minlength=n*k*k).reshape(n, k*k)
    rng = np.random.default_rng(SPLIT_SEED)
    values = []
    for _ in range(repeats):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        matrix = (weights @ counts).reshape(k, k)
        denom = matrix.sum(0) + matrix.sum(1)
        f1 = 2 * matrix.diagonal() / denom.clip(min=1)
        values.append([f1.mean(), matrix.trace() / matrix.sum()])
    return np.quantile(values, [0.025, 0.975], axis=0)

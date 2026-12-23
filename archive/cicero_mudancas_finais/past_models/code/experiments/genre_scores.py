# Lyrics - choose one genre using validation data only

import json

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support

from classification_model import compute_metrics
from lyric_features import SWEAR_WORDS, find_words

MIN_POSITIVES = 20


def save_json(path, report):
    """Replace a report only after the new copy is complete."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def load_json(path):
    """Read saved settings or scores."""
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def macro_score(actual, predicted, size):
    """Calculate macro F1 from integer label counts, including absent labels."""
    counts = np.bincount(size * actual + predicted, minlength=size * size)
    table = counts.reshape(size, size)
    total = table.sum(0) + table.sum(1)
    return float(np.mean(2 * table.diagonal() / np.maximum(total, 1)))


def fit_rule(probabilities, actual):
    """Tune log offsets, then estimate the optional 25% false-positive correction."""
    size = probabilities.shape[1]
    truth = np.bincount(actual, minlength=size)
    offsets = np.zeros(size)
    best = macro_score(actual, probabilities.argmax(1), size)
    for step in (0.4, 0.2, 0.1, 0.05):
        for label in range(size):
            if truth[label] < MIN_POSITIVES:
                continue
            start = offsets[label]
            for change in (-step, step):
                candidate = offsets.copy()
                candidate[label] = start + change
                predicted = (probabilities * np.exp(candidate)).argmax(1)
                score = macro_score(actual, predicted, size)
                if score > best:
                    best = score
                    offsets = candidate
    slope = np.exp(offsets)
    slope = slope / slope.mean()
    chosen = (probabilities * slope).argmax(1)
    total = truth + np.bincount(chosen, minlength=size)
    hits = np.bincount(actual[chosen == actual], minlength=size)
    gradient = 1 / np.maximum(total, 1)
    gradient = gradient / gradient.mean()
    cost = gradient * hits / np.maximum(total, 1)
    if np.any(truth < MIN_POSITIVES):
        gradient = slope.copy()
        cost = np.zeros(size)
    return {"slope": slope.tolist(), "gradient": gradient.tolist(), "cost": cost.tolist()}


def decision_scores(probabilities, rule):
    """Compare the default winner, bias alone and bias with a false-positive cost."""
    if rule["method"] == "raw":
        return probabilities
    biased = probabilities * rule["slope"]
    if rule["method"] == "bias":
        return biased
    corrected = probabilities * rule["gradient"] - rule["cost"]
    return 0.75 * biased + 0.25 * corrected


def cross_fit(probabilities, actual, folds):
    """Fit on four validation folds and predict the fifth. Freeze on all five."""
    size = probabilities.shape[1]
    scores = {}
    predictions = {}
    for method in ("raw", "bias", "cost"):
        predictions[method] = np.zeros(len(actual), dtype=int)
    for fold in np.unique(folds):
        held = folds == fold
        rule = fit_rule(probabilities[~held], actual[~held])
        for method in predictions:
            rule["method"] = method
            adjusted = decision_scores(probabilities[held], rule)
            predictions[method][held] = adjusted.argmax(1)
    for method, prediction in predictions.items():
        scores[method] = macro_score(actual, prediction, size)
    rule = fit_rule(probabilities, actual)
    rule["method"] = max(scores, key=scores.get)
    return scores, rule, predictions[rule["method"]]


def slice_report(frame, predicted, coverage):
    """Count support and accuracy by size, structure and explicit vocabulary."""
    words = frame.lyrics.fillna("").str.split().str.len().to_numpy()
    truth = frame.tag.to_numpy()
    explicit = []
    for text in frame.lyrics.fillna(""):
        explicit.append(bool(SWEAR_WORDS.intersection(find_words(text))))
    masks = {"short": words < 150, "long": words >= 150,
             "short_rb": (truth == "rb") & (words < 150),
             "clean_rap_lexicon": (truth == "rap") & ~np.array(explicit),
             "explicit_nonrap_lexicon": (truth != "rap") & np.array(explicit)}
    if coverage is not None:
        masks["over_512_rb"] = (truth == "rb") & (coverage[:, 0] > 512)
        masks["verse_chorus"] = coverage[:, 2] == 1
        masks["truncated"] = coverage[:, 1] == 1
        masks["untagged"] = ~frame.lyrics.str.contains(r"\[", na=False).to_numpy()
    result = {}
    for name, mask in masks.items():
        if mask.any():
            result[name] = {"songs": int(mask.sum()),
                            "accuracy": float(np.mean(predicted[mask] == truth[mask])),
                            "rap_rate": float(np.mean(predicted[mask] == "rap"))}
    return result


def describe(frame, probabilities, prediction, classes, coverage=None):
    """Report support, precision, recall, F1 and ranking quality in saved label order."""
    predicted = classes[prediction]
    truth = frame.tag.to_numpy()
    result = compute_metrics(truth, predicted)
    table = confusion_matrix(truth, predicted, labels=classes)
    result["confusion"] = table.tolist()
    result["classes"] = classes.tolist()
    result["per_genre"] = {}
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0)
    for i, label in enumerate(classes):
        result["per_genre"][label] = {
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "support": int(support[i]),
            "average_precision": float(average_precision_score(truth == label,
                                                              probabilities[:, i])),
            "missed": int(support[i] - table[i, i]),
            "extra": int(table[:, i].sum() - table[i, i]),
        }
    result["slices"] = slice_report(frame, predicted, coverage)
    return result


def compare_to_roberta(frame, predictions, classes):
    """Resample whole artist/copy groups together for paired macro F1 differences."""
    if "roberta" not in predictions:
        return {}
    random = np.random.default_rng(39)
    actual = np.searchsorted(classes, frame.tag.to_numpy())
    _, groups = np.unique(frame.group.to_numpy(), return_inverse=True)
    total_groups = groups.max() + 1
    size = len(classes)
    codes = {}
    deltas = {}
    baseline = predictions["roberta"]
    for name, labels in predictions.items():
        codes[name] = actual * size + np.searchsorted(classes, labels)
        deltas[name] = []
    for _ in range(500):
        selected = random.integers(0, total_groups, size=total_groups)
        weights = np.bincount(selected, minlength=total_groups)[groups]
        scores = {}
        for name, pairs in codes.items():
            counts = np.bincount(pairs, weights=weights, minlength=size * size)
            matrix = counts.reshape(size, size)
            total = matrix.sum(0) + matrix.sum(1)
            scores[name] = (2 * matrix.diagonal() / np.maximum(total, 1)).mean()
        for name, score in scores.items():
            deltas[name].append(score - scores["roberta"])

    results = {}
    for name, labels in predictions.items():
        change = {"paired_f1_interval": np.percentile(deltas[name], [2.5, 97.5]).tolist()}
        for genre in classes:
            truth = frame.tag.to_numpy() == genre
            change[genre] = {
                "rescued": int(np.sum(truth & (baseline != genre) & (labels == genre))),
                "lost": int(np.sum(truth & (baseline == genre) & (labels != genre))),
                "new_false_positives": int(np.sum(~truth & (baseline != genre)
                                                  & (labels == genre))),
            }
        results[name] = change
    return results

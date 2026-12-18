"""Fixed song splits, paired comparisons and genre diagnostics."""

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, make_scorer, multilabel_confusion_matrix,
                             precision_score, recall_score)

from .stack_de_svmss import GENRES, SEED

K = len(GENRES)
LABELS = np.arange(K)
MACRO = dict(labels=LABELS, average="macro", zero_division=0)
SCORING = {"f1_macro": make_scorer(f1_score, **MACRO),
           "precision_macro": make_scorer(precision_score, **MACRO),
           "recall_macro": make_scorer(recall_score, **MACRO),
           "accuracy": "accuracy"}


def scores(y, pred):
    return dict(f1_macro=f1_score(y, pred, **MACRO),
                precision_macro=precision_score(y, pred, **MACRO),
                recall_macro=recall_score(y, pred, **MACRO),
                accuracy=accuracy_score(y, pred))


def exclude_copies(texts, train, valid):
    seen = set(texts[train])
    return np.array([i for i in valid if texts[i] not in seen], dtype=int)


def split(texts, y):
    dev, hold = train_test_split(np.arange(len(y)), test_size=0.2,
                                 stratify=y, random_state=SEED)
    hold = exclude_copies(texts, dev, hold)
    a, b = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=SEED)
    return dev, hold, a, exclude_copies(texts, a, b)


def folds(rows, texts, y, n):
    splitter = StratifiedKFold(n, shuffle=True, random_state=SEED)
    for a, b in splitter.split(rows, y[rows]):
        # Keep every OOF prediction, filtering copies from its training set.
        yield exclude_copies(texts, rows[b], rows[a]), rows[b]


def macro(matrix):
    totals = matrix.sum(-2) + matrix.sum(-1)
    return (2 * matrix.diagonal(axis1=-2, axis2=-1) / np.maximum(1, totals)).mean(-1)


def paired_interval(y, base, candidate, samples=2000):
    """Bootstrap paired songs via their joint (label, baseline, candidate) counts."""
    counts = np.bincount((y * K + base) * K + candidate, minlength=K ** 3)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(y), counts / len(y), size=samples).reshape(-1, K, K, K)
    difference = macro(draws.sum(2)) - macro(draws.sum(3))
    return np.quantile(difference, [0.025, 0.975]).tolist()


def metrics(y, p, base):
    pred = p.argmax(axis=1)
    report = classification_report(y, pred, labels=LABELS, target_names=GENRES,
                                   zero_division=0, output_dict=True)
    cm = confusion_matrix(y, pred, labels=LABELS)
    normalized = confusion_matrix(y, pred, labels=LABELS, normalize="true")
    binary = multilabel_confusion_matrix(y, pred, labels=LABELS)
    result = dict(macro_f1=report["macro avg"]["f1-score"],
                  macro_precision=report["macro avg"]["precision"],
                  macro_recall=report["macro avg"]["recall"],
                  accuracy=accuracy_score(y, pred),
                  disagreement=float((pred != base).mean()),
                  corrected=int(((pred == y) & (base != y)).sum()),
                  lost=int(((pred != y) & (base == y)).sum()),
                  confusion=cm.tolist(), normalized=normalized.tolist(),
                  one_vs_rest=binary.tolist(),
                  report={g: report[g] for g in GENRES + ["macro avg"]})
    for i, genre in enumerate(GENRES):
        for key in ["precision", "recall", "support", "f1-score"]:
            result[genre + "_" + key.replace("-score", "")] = report[genre][key]
        errors = cm[i].copy()
        errors[i] = 0
        result[genre + "_confused_with"] = GENRES[errors.argmax()] if errors.max() else ""
        result[genre + "_recovered"] = int(((y == i) & (pred == i) & (base != i)).sum())
    return result

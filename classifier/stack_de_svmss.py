"""Edit this file to compare text views, models and votes."""

from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42
GENRES = ["country", "misc", "pop", "rap", "rb", "rock"]
WORD = r"(?u)\b\w[\w'\u2019]*\b"
CHAR = dict(analyzer="char", ngram_range=(2, 5), lowercase=False,
            min_df=5, max_df=0.9, max_features=1_500_000, sublinear_tf=True)
VIEWS = {
    "A": CHAR,
    "R": CHAR.copy(),  # Same settings with repeated lines removed
    "B": dict(token_pattern=WORD, lowercase=False, ngram_range=(1, 2),
              binary=True, min_df=6, max_df=0.9),
    "C": dict(CHAR, analyzer="char_wb", ngram_range=(3, 5)),
    "D": dict(token_pattern=WORD, lowercase=True, min_df=3, max_df=0.9),
}
DEDUPLICATE = ["R"]
STRIP_HEADERS = ["B", "D"]
SVM = dict(C=0.1, class_weight="balanced", random_state=SEED)
TREES = dict(max_leaf_nodes=15, max_iter=200, learning_rate=0.08,
             l2_regularization=1, early_stopping=True, random_state=SEED)
NB = {f"D{alpha}_{int(prior)}": dict(alpha=alpha, fit_prior=prior)
      for alpha in (0.01, 0.1, 0.5, 1.0) for prior in (False, True)}

# A letter is a text model. Each list feeds its scores to one tree model.
STACKS = {"E01": ["A"], "E02": ["B"], "E03": ["A", "B"],
          "E04": ["A", "C"], "E05": ["A", "B", "C"], "C_tree": ["C"]}
PAIR_WEIGHTS = [(5, 5), (6, 4), (7, 3), (8, 2), (9, 1), (19, 1)]
TRIPLE_WEIGHTS = [(1, 1, 1)] + [w for w in product(range(1, 9), repeat=3) if sum(w) == 10]


# The fixed comparison is independent of the optional parameter search.
# Add a version here and describe its exact views, tree overrides or vote below.
MODELS = {
    "M00": "Most frequent control",
    "M03": "Raw character SVM",
    "M04": "Raw character stack",
    "M07": "genre_phrases stack",
    "M08": "No repeated lines",
    "M05": "E03 shared stack",
    "M06": "E07 vote 70/30",
    "M09": "E10 vote 20/40/40",
    "M10": "No repeats + phrases",
    "M11": "No repeats + within-word",
    "M12": "No repeats, small trees",
    "M13": "No repeats vote 70/30",
    "M14": "Raw + no repeats vote",
    "M15": "Three views, one stack",
    "M16": "Two shared stacks vote",
}
SINGLES = {"M03": "A"}
STACK_VIEWS = {"M04": ["A"], "M05": ["A", "B"], "M07": ["B"],
               "M08": ["R"], "within_word": ["C"],
               "M10": ["R", "B"], "M11": ["R", "C"], "M12": ["R"],
               "M15": ["R", "B", "C"]}
TREE_OVERRIDES = {"M12": {"max_leaf_nodes": 7, "l2_regularization": 5}}
SVM_OVERRIDES = {"B": {"dual": True}}
VOTES = {"M06": (["M04", "M07"], (7, 3)),
         "M09": (["M04", "M07", "within_word"], (2, 4, 4)),
         "M13": (["M08", "M07"], (7, 3)),
         "M14": (["M04", "M08"], (1, 1)),
         "M16": (["M05", "M10"], (1, 1))}
TEXT_GRID = {
    "M08": {"C": [0.05, 0.1, 0.2, 0.5], "class_weight": [None, "balanced"]},
    "M03": {"C": [0.05, 0.1, 0.2, 0.5], "class_weight": [None, "balanced"]},
}
TREE_GRID = {"max_leaf_nodes": [7, 15, 31], "l2_regularization": [1, 5]}
SIZES = [0.1, 0.25, 0.5, 0.75, 1.0]


def model_for(name):
    if name in NB:
        return MultinomialNB(**NB[name])
    return LinearSVC(**(SVM | SVM_OVERRIDES.get(name, {})))


def experiments(group):
    """Yield a name, combination method, members and weights."""
    yield "E01", "stack", STACKS["E01"], ()
    if group == "baseline":
        return
    for name, members in STACKS.items():
        if name != "E01":
            yield name, "stack", members, ()
    for i, weights in enumerate(PAIR_WEIGHTS):
        yield ("E06" if i == 0 else "E07"), "soft", ["E01", "E02"], weights
        yield "E08", "soft", ["E01", "C_tree"], weights
    for weights in TRIPLE_WEIGHTS:
        yield "E09", "hard", ["E01", "E02", "C_tree"], weights
        yield "E10", "soft", ["E01", "E02", "C_tree"], weights
    if group == "all":
        for name in NB:
            yield "E11", "stack", ["A", name], ()
            yield "E12", "stack", ["A", "B", name], ()
            for weights in PAIR_WEIGHTS:
                yield "E13", "soft", ["E01", name], weights
            yield "E14", "soft", ["A", "B", name], (1, 1, 1)


class SongStack:
    """Combine out-of-fold text scores with 16 measurements of each song."""

    def __init__(self, **settings):
        self.trees = HistGradientBoostingClassifier(**(TREES | settings))

    def fit(self, scores, layout, y):
        # The first SVM defines the weight of each genre, using training rows only.
        genre_f1 = f1_score(y, scores[0].argmax(axis=1), average=None,
                            labels=np.arange(len(GENRES)), zero_division=0)
        weights = 1 / np.maximum(genre_f1[y], 0.1)
        self.trees.fit(np.column_stack([*scores, layout]), y, sample_weight=weights)
        return self

    def predict_proba(self, scores, layout):
        return self.trees.predict_proba(np.column_stack([*scores, layout]))

    def predict(self, scores, layout):
        return self.predict_proba(scores, layout).argmax(axis=1)


def calibrate(train_scores, y, scores):
    """Find a temperature using out-of-fold margins or NB log probabilities."""
    def loss(log_temperature):
        p = log_softmax(train_scores / np.exp(log_temperature), axis=1)
        return -p[np.arange(len(y)), y].mean()

    best = minimize_scalar(loss, bounds=(-5, 5), method="bounded")
    return softmax(scores / np.exp(best.x), axis=1)


def vote(probabilities, method, weights):
    """Reuse fitted predictions for the same weighted votes as VotingClassifier."""
    if method == "hard":
        probabilities = [np.eye(len(GENRES))[p.argmax(axis=1)] for p in probabilities]
    return np.average(probabilities, axis=0, weights=weights)

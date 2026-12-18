# Tree grid - grid search of the boosted trees of the final model
#
# Everything before the trees is frozen at the best settings of the earlier search: raw lyrics,
# character 2-5 TF-IDF, LinearSVC (C=0.1, squared hinge, L2), 8 layout numbers, inverse-F1
# weights. The trees read the saved out-of-fold SVM scores, so nothing else is retrained.
# Grid: learning rate x leaves x L2 x min_samples_leaf = 36 settings, max_iter fixed at 500
# (early stopping decides the real number of trees), one seed, 5-fold CV.
# Results: results/tree_grid.csv (best first).
# Run from the project folder:  python -m genre_search.tree_grid

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_predict

from genre_search.search_tools import (
    CACHE_FOLDER, RESULTS_FOLDER, SEED, STACKER_FOLD_SEED, load_songs, macro_f1,
)
from genre_search.simplify_stack import make_inputs
from genre_search.text_search import inverse_f1_weights

SCORES_FILE = CACHE_FOLDER / "text" / "baseline_C0.1" / "out_of_fold.npy"
LAYOUT_8 = ["punctuated end", "non-ASCII share", "blank breaks", "characters per line",
            "verse markers", "words", "repeated line share", "distinct word share"]
TREE_GRID = {
    "learning_rate": [0.05, 0.08, 0.1],
    "max_leaf_nodes": [15, 31],
    "l2_regularization": [0, 1],
    "min_samples_leaf": [20, 50, 100],
}
MAX_TREES = 500
# the setting the final model uses now, as a reference
CURRENT_TREES = {"learning_rate": 0.08, "max_leaf_nodes": 15, "l2_regularization": 1,
                 "min_samples_leaf": 20, "max_iter": 200}


def score_trees(settings, inputs, labels, weights):
    """macro F1 of the trees with these settings, 5-fold CV, one seed."""
    trees = HistGradientBoostingClassifier(early_stopping=True, random_state=SEED, **settings)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=STACKER_FOLD_SEED)
    probabilities = cross_val_predict(trees, inputs, labels, cv=folds, method="predict_proba",
                                      n_jobs=5, params={"sample_weight": weights})
    return macro_f1(labels, probabilities.argmax(axis=1))


def main():
    start = time.perf_counter()
    songs, labels, test_ids, test_songs = load_songs()
    scores = np.load(SCORES_FILE)
    layout = pd.read_pickle(CACHE_FOLDER / "layout_train.pkl")
    inputs = make_inputs(scores, layout, LAYOUT_8)
    weights = inverse_f1_weights(labels, scores)

    # --- Step 1: the current setting, as the reference ---
    reference = score_trees(CURRENT_TREES, inputs, labels, weights)
    print(f"current trees: {reference:.4f}", flush=True)

    # --- Step 2: every combination of the grid ---
    rows = []
    for number, settings in enumerate(ParameterGrid(TREE_GRID)):
        settings = dict(settings)
        settings["max_iter"] = MAX_TREES
        score = score_trees(settings, inputs, labels, weights)
        row = dict(settings)
        row["macro F1"] = round(score, 4)
        row["change vs current"] = round(score - reference, 4)
        rows.append(row)
        print(f"{number + 1}/36 {settings} -> {score:.4f} ({score - reference:+.4f})", flush=True)
        table = pd.DataFrame(rows).sort_values("macro F1", ascending=False)
        table.to_csv(RESULTS_FOLDER / "tree_grid.csv", index=False)

    print(f"current trees: {reference:.4f}")
    print(table.head(5).to_string(index=False))
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()

# Simplify stack - how much of the second step can we remove without losing score?
#
# Uses the saved out-of-fold scores of the raw character SVM (baseline_C0.1), so nothing is
# retrained except the trees. Each setting is scored with 5-fold CV and 3 tree seeds (the
# mean is less noisy than one run). Steps:
#   1. tuned trees (as now) against scikit-learn's default trees
#   2. rank the 16 layout numbers by permutation importance
#   3. keep only the most important layout numbers (8, 4, 2, 0)
# Results go to results/simplify_stack.csv and results/layout_importance.csv.
# Run from the project folder:  python -m genre_search.simplify_stack

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from genre_search.search_tools import (
    CACHE_FOLDER, GENRES, RESULTS_FOLDER, STACKER_FOLD_SEED, load_songs, macro_f1,
)
from genre_search.text_search import inverse_f1_weights

SCORES_FILE = CACHE_FOLDER / "text" / "baseline_C0.1" / "out_of_fold.npy"
TREE_SEEDS = [0, 1, 2]
TUNED_TREES = {"max_leaf_nodes": 15, "max_iter": 200, "learning_rate": 0.08,
               "l2_regularization": 1, "early_stopping": True}
DEFAULT_TREES = {}       # scikit-learn's own defaults


def make_inputs(scores, layout, columns):
    """puts the six SVM scores next to the chosen layout columns."""
    score_table = pd.DataFrame(scores, columns=[f"svm {genre}" for genre in GENRES])
    return pd.concat([score_table, layout[columns].reset_index(drop=True)], axis=1)


def stack_score(inputs, labels, weights, tree_settings):
    """macro F1 of the trees with 5-fold CV, averaged over 3 tree seeds.

    returns the mean and the standard deviation over the seeds
    """
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=STACKER_FOLD_SEED)
    results = []
    for seed in TREE_SEEDS:
        trees = HistGradientBoostingClassifier(random_state=seed, **tree_settings)
        probabilities = cross_val_predict(trees, inputs, labels, cv=folds, method="predict_proba",
                                          n_jobs=5, params={"sample_weight": weights})
        results.append(macro_f1(labels, probabilities.argmax(axis=1)))
    return float(np.mean(results)), float(np.std(results))


def rank_layout(inputs, labels, weights, layout_columns):
    """ranks the layout numbers by how much macro F1 drops when each one is shuffled.

    returns the layout column names, most important first, and the importance table
    """
    rows = np.arange(len(labels))
    train_rows, check_rows = train_test_split(rows, test_size=0.2, stratify=labels, random_state=0)
    trees = HistGradientBoostingClassifier(random_state=0, **TUNED_TREES)
    trees.fit(inputs.iloc[train_rows], labels[train_rows], sample_weight=weights[train_rows])
    result = permutation_importance(trees, inputs.iloc[check_rows], labels[check_rows],
                                    scoring="f1_macro", n_repeats=3, random_state=0, n_jobs=5)
    table = pd.DataFrame({"column": inputs.columns, "importance": result.importances_mean})
    table = table.sort_values("importance", ascending=False)
    ranked = [column for column in table["column"] if column in layout_columns]
    return ranked, table


def main():
    songs, labels, test_ids, test_songs = load_songs()
    scores = np.load(SCORES_FILE)
    layout = pd.read_pickle(CACHE_FOLDER / "layout_train.pkl")
    all_columns = list(layout.columns)
    weights = inverse_f1_weights(labels, scores)
    rows = []

    # --- Step 1: tuned trees against default trees, with all 16 layout numbers ---
    inputs = make_inputs(scores, layout, all_columns)
    for name, settings in [("tuned trees", TUNED_TREES), ("default trees", DEFAULT_TREES)]:
        mean, spread = stack_score(inputs, labels, weights, settings)
        rows.append({"setting": f"{name}, 16 layout", "layout numbers": 16,
                     "macro F1": round(mean, 4), "seed SD": round(spread, 4)})
        print(rows[-1], flush=True)

    # --- Step 2: which layout numbers matter? ---
    ranked, importance = rank_layout(inputs, labels, weights, all_columns)
    importance.to_csv(RESULTS_FOLDER / "layout_importance.csv", index=False)
    print(importance.to_string(index=False), flush=True)

    # --- Step 3: keep only the most important layout numbers ---
    for keep in [8, 4, 2, 0]:
        inputs = make_inputs(scores, layout, ranked[:keep])
        mean, spread = stack_score(inputs, labels, weights, DEFAULT_TREES)
        rows.append({"setting": f"default trees, top {keep} layout", "layout numbers": keep,
                     "macro F1": round(mean, 4), "seed SD": round(spread, 4),
                     "columns": ", ".join(ranked[:keep])})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(RESULTS_FOLDER / "simplify_stack.csv", index=False)


if __name__ == "__main__":
    main()

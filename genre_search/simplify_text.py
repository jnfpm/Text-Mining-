# Simplify text - can the character view be smaller without losing score?
#
# Runs the same trial as text_search.py (raw lyrics, character TF-IDF, LinearSVC C=0.1,
# 5-fold out-of-fold scores, simple stack) with smaller vocabularies. Results are logged in
# results/text_trials.csv next to the search trials.
# Run from the project folder:  python -m genre_search.simplify_text

import pandas as pd

from genre_search.search_tools import CACHE_FOLDER, load_songs, make_folds
from genre_search.text_search import (
    BASELINE_VECTORIZER, is_finished, raw_cleaning, run_trial, update_log,
)

# smaller character views to try: (name, smallest n-gram, largest n-gram, most features kept)
SMALLER_VIEWS = [
    ("simple_2to4_300k", 2, 4, 300_000),
    ("simple_2to5_300k", 2, 5, 300_000),
]


def main():
    songs, labels, test_ids, test_songs = load_songs()
    layout = pd.read_pickle(CACHE_FOLDER / "layout_train.pkl")
    folds = make_folds(labels)
    for name, smallest, largest, most_features in SMALLER_VIEWS:
        vectorizer = dict(BASELINE_VECTORIZER)
        vectorizer["smallest_ngram"] = smallest
        vectorizer["largest_ngram"] = largest
        vectorizer["max_features"] = most_features
        settings = {"name": name, "cleaning": raw_cleaning(), "vectorizer": vectorizer,
                    "C_values": [0.1]}
        if is_finished(settings):
            print(f"{name} already done", flush=True)
            continue
        run_trial(settings, songs, labels, test_songs, layout, folds)
    update_log()


if __name__ == "__main__":
    main()

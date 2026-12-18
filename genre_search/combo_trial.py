# Combo trial - the final model on lyrics cleaned with several steps together
#
# Cleaning: fix unicode + repair the Cyrillic "е" (it only works together with unicode fixing)
# + remove performer names. Everything else is the final model: character 2-5 TF-IDF, LinearSVC
# C=0.1, 8 layout numbers, tuned trees, inverse-F1 weights.
# It is compared with the same model on raw lyrics (CV 0.6194, mean of 3 tree seeds) and writes
# a Kaggle file. Run from the project folder:  python -m genre_search.combo_trial

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from genre_search.search_tools import (
    CACHE_FOLDER, GENRES, RESULTS_FOLDER, SEED, load_json, load_songs, make_folds, save_json,
)
from genre_search.simplify_stack import TUNED_TREES, make_inputs, stack_score
from genre_search.text_search import (
    BASELINE_VECTORIZER, TRIAL_RESULTS, inverse_f1_weights, raw_cleaning, run_trial,
)

NAME = "combo_unicode_cyrillic_performers"
RAW_SCORE_8_LAYOUT = 0.6194
LAYOUT_8 = ["punctuated end", "non-ASCII share", "blank breaks", "characters per line",
            "verse markers", "words", "repeated line share", "distinct word share"]


def main():
    songs, labels, test_ids, test_songs = load_songs()
    layout = pd.read_pickle(CACHE_FOLDER / "layout_train.pkl")
    test_layout = pd.read_pickle(CACHE_FOLDER / "layout_test.pkl")
    folds = make_folds(labels)

    # --- Step 1: the usual trial (SVM score and the 16-layout stack, as in the search) ---
    cleaning = raw_cleaning()
    cleaning["normalize_unicode"] = True
    cleaning["repair_mixed_script"] = True
    cleaning["remove_performer_names"] = True
    settings = {"name": NAME, "cleaning": cleaning, "vectorizer": BASELINE_VECTORIZER,
                "C_values": [0.1]}
    run_trial(settings, songs, labels, test_songs, layout, folds)

    # --- Step 2: the final model's second step (8 layout numbers, tuned trees, 3 seeds) ---
    files = CACHE_FOLDER / "text" / f"{NAME}_C0.1"
    scores = np.load(files / "out_of_fold.npy")
    weights = inverse_f1_weights(labels, scores)
    mean, spread = stack_score(make_inputs(scores, layout, LAYOUT_8), labels, weights, TUNED_TREES)
    print(f"8 layout, tuned trees: {mean:.4f} +- {spread:.4f} | raw lyrics: {RAW_SCORE_8_LAYOUT}",
          flush=True)

    # --- Step 3: Kaggle file with the final model's second step ---
    trees = HistGradientBoostingClassifier(random_state=SEED, **TUNED_TREES)
    trees.fit(make_inputs(scores, layout, LAYOUT_8), labels, sample_weight=weights)
    test_scores = np.load(files / "test_scores.npy")
    tags = GENRES[trees.predict(make_inputs(test_scores, test_layout, LAYOUT_8))]
    submission = pd.DataFrame({"id": test_ids, "tag": tags})
    submission.to_csv(files / "submission.csv", index=False)

    result = load_json(TRIAL_RESULTS / f"{NAME}_C0.1.json")
    result["final_model_macro_f1"] = round(mean, 4)
    result["final_model_seed_sd"] = round(spread, 4)
    result["change_vs_raw_final_model"] = round(mean - RAW_SCORE_8_LAYOUT, 4)
    save_json(result, TRIAL_RESULTS / f"{NAME}_C0.1.json")
    print("saved", files / "submission.csv", flush=True)


if __name__ == "__main__":
    main()

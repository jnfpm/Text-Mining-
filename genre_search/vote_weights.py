# Vote weights - which mix of the character model (M08) and the word model (M07) is best?
#
# M13 averages the genre probabilities of two models: 70% M08 (character n-grams) and 30% M07
# (the genre_phrases word model). This script tries every weight from 0% to 100% M08 in steps
# of 5%, on the out-of-fold probabilities that the classifier package already saved (107,973
# development songs, 5 folds). Nothing is retrained, so it runs in seconds.
# Run from the project folder:  python -m genre_search.vote_weights

import numpy as np
import pandas as pd

from genre_search.search_tools import GENRES, PROJECT_FOLDER, RESULTS_FOLDER, macro_f1, save_json

RUN_FOLDER = (PROJECT_FOLDER / "classifier" / "results" / "experiments"
              / "20261218_044001_509756_e92924154574610c")
CHARACTER_FILE = "oof_M08_a1b112434bdb0cf3.npy"
WORD_FILE = "oof_M07_cbd587796e3969cc.npy"
M13_FILE = "oof_M13_5a375053d73c0ae8.npy"
SAVED_M13_SCORE = 0.6268352509548121     # macro F1 of M13 written by the classifier package
CHOSEN_WEIGHT = 0.7                      # the weight M13 uses


def load_development_labels():
    """reads the genres of the development songs, in the order of the saved probabilities.

    returns the genre numbers (0-5) and the 5 validation folds as positions in that order
    """
    train = pd.read_csv(PROJECT_FOLDER / "data" / "train.csv", usecols=["id", "tag"])
    song_ids = np.load(RUN_FOLDER / "song_ids.npy")
    if not np.array_equal(train["id"].to_numpy(), song_ids):
        raise ValueError("train.csv is not in the order the classifier package used")
    labels = np.searchsorted(GENRES, train["tag"].to_numpy())

    splits = np.load(RUN_FOLDER / "splits.npz")
    development_rows = splits["dev"]
    position = {}
    for place, row in enumerate(development_rows):
        position[row] = place
    folds = []
    for fold in range(1, 6):
        places = []
        for row in splits[f"valid{fold}"]:
            places.append(position[row])
        folds.append(np.array(places))
    return labels[development_rows], folds


def score_weight(weight, character, word, labels, folds):
    """scores one mix: weight x character model + (1 - weight) x word model.

    returns the pooled macro F1 and the macro F1 of each fold
    """
    mixed = weight * character + (1 - weight) * word
    predictions = mixed.argmax(axis=1)
    fold_scores = []
    for places in folds:
        fold_scores.append(macro_f1(labels[places], predictions[places]))
    return macro_f1(labels, predictions), fold_scores


def main():
    labels, folds = load_development_labels()
    character = np.load(RUN_FOLDER / CHARACTER_FILE)
    word = np.load(RUN_FOLDER / WORD_FILE)

    # --- Step 1: check that we rebuild the saved M13 exactly ---
    rebuilt, unused = score_weight(CHOSEN_WEIGHT, character, word, labels, folds)
    saved = macro_f1(labels, np.load(RUN_FOLDER / M13_FILE).argmax(axis=1))
    print(f"M13 rebuilt: {rebuilt:.6f} | saved file: {saved:.6f} | "
          f"classifier report: {SAVED_M13_SCORE:.6f}")
    assert abs(rebuilt - SAVED_M13_SCORE) < 1e-6, "the songs or labels do not line up"

    # --- Step 2: every weight from 0% to 100% character model ---
    chosen_total, chosen_folds = score_weight(CHOSEN_WEIGHT, character, word, labels, folds)
    rows = []
    for percent in range(0, 101, 5):
        weight = percent / 100
        total, fold_scores = score_weight(weight, character, word, labels, folds)
        folds_won = 0
        for fold in range(5):
            if fold_scores[fold] > chosen_folds[fold]:
                folds_won = folds_won + 1
        rows.append({"character %": percent, "word %": 100 - percent,
                     "pooled macro F1": round(total, 4),
                     "mean fold macro F1": round(float(np.mean(fold_scores)), 4),
                     "fold SD": round(float(np.std(fold_scores)), 4),
                     "change vs 70/30": round(total - chosen_total, 4),
                     "folds beating 70/30": folds_won})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    table.to_csv(RESULTS_FOLDER / "vote_weights.csv", index=False)
    best = table.sort_values("pooled macro F1", ascending=False).iloc[0]
    save_json({"best_character_percent": int(best["character %"]),
               "best_pooled_macro_f1": float(best["pooled macro F1"]),
               "chosen_character_percent": 70,
               "chosen_pooled_macro_f1": round(chosen_total, 4)},
              RESULTS_FOLDER / "vote_weights.json")


if __name__ == "__main__":
    main()

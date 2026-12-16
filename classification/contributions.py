# Contributions - what each modelling approach adds, measured on the same validation songs
#
# Run it from the project folder (it trains nothing, it only reads saved predictions):
#   python -m classification.contributions
#
# It writes data/final_model/contributions.json, which section 11 of the notebooks shows.

import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from classification.config import BIAS_FOLDS, GENRES, MODEL_FOLDER, PROJECT_FOLDER, SPLIT_SEED
from classification.datasets import grouped_folds
from classification.evaluation import evaluate

# --- Settings ---
BOOTSTRAP_REPEATS = 2000        # how many times the validation groups are resampled
TOKEN_LIMIT = 824               # four passages of 256 tokens, 190 tokens apart, cover at most 824
SMALLEST_PROBABILITY = 1e-8     # avoids the logarithm of zero
BLEND_ROBERTA_SHARE = 0.8       # the fixed blend: 80% RoBERTa, 20% TF-IDF
OUTPUT_FILE = MODEL_FOLDER / "contributions.json"


# --- Step 1: load the saved predictions, joined by song id ---

def load_validation():
    """the validation songs (id, tag, group) in the order of the saved roberta predictions."""
    order = pd.read_csv(MODEL_FOLDER / "validation_order.csv", encoding="utf-8")
    splits = pd.read_csv(MODEL_FOLDER / "splits.csv", encoding="utf-8")
    valid = order.merge(splits[["id", "group"]], on="id", how="left", validate="one_to_one")
    if valid["group"].isna().any():
        raise ValueError("Some validation songs have no group in splits.csv.")
    return valid


def tfidf_probabilities(scores):
    """turn the one-vs-rest margins of the linear model into probabilities that sum to 1."""
    probabilities = expit(scores.astype(float))
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def load_tfidf(valid):
    """the word and character tf-idf probabilities and token lengths, checked against the song ids."""
    saved = np.load(MODEL_FOLDER / "tfidf_validation.npz")
    if not np.array_equal(saved["ids"], valid["id"].to_numpy()):
        raise ValueError("The tf-idf predictions are not in the order of the validation songs.")
    if list(saved["classes"]) != GENRES:
        raise ValueError("The tf-idf predictions use another genre order.")
    word = tfidf_probabilities(saved["word_scores"])
    char = tfidf_probabilities(saved["char_scores"])
    return word, char, saved["token_lengths"]


# --- Step 2: scores and paired uncertainty ---

def score(labels, predicted):
    """macro f1, accuracy and f1 per genre of one set of predictions."""
    genre_f1 = f1_score(labels, predicted, labels=range(len(GENRES)), average=None, zero_division=0)
    per_genre = {}
    for number, genre in enumerate(GENRES):
        per_genre[genre] = round(float(genre_f1[number]), 4)
    return {"macro_f1": round(float(genre_f1.mean()), 4),
            "accuracy": round(float(accuracy_score(labels, predicted)), 4),
            "genre_f1": per_genre}


def group_counts(labels, predicted, group_numbers, number_of_groups):
    """for every group, how many songs fall in each cell of the 6 x 6 confusion matrix."""
    cells = len(GENRES) * len(GENRES)
    codes = group_numbers * cells + labels * len(GENRES) + predicted
    return np.bincount(codes, minlength=number_of_groups * cells).reshape(number_of_groups, cells)


def macro_f1_from_matrix(matrix):
    """macro f1 of a 6 x 6 confusion matrix (a genre never seen nor predicted counts as 0)."""
    songs_per_genre = matrix.sum(axis=0) + matrix.sum(axis=1)
    genre_f1 = 2 * matrix.diagonal() / np.clip(songs_per_genre, 1, None)
    return genre_f1.mean()


def paired_difference(labels, first, second, groups):
    """macro f1 of first minus second, with a 95% interval from resampling whole groups.

    both models are scored on the same resampled groups, so the interval is paired.
    it describes the validation songs only: retraining and choosing the settings add more doubt.
    """
    _, group_numbers = np.unique(groups, return_inverse=True)
    number_of_groups = group_numbers.max() + 1
    first_counts = group_counts(labels, first, group_numbers, number_of_groups)
    second_counts = group_counts(labels, second, group_numbers, number_of_groups)
    random_generator = np.random.default_rng(SPLIT_SEED)
    shape = (len(GENRES), len(GENRES))
    differences = []
    for _ in range(BOOTSTRAP_REPEATS):
        copies = np.bincount(random_generator.integers(number_of_groups, size=number_of_groups),
                             minlength=number_of_groups)
        first_score = macro_f1_from_matrix((copies @ first_counts).reshape(shape))
        second_score = macro_f1_from_matrix((copies @ second_counts).reshape(shape))
        differences.append(first_score - second_score)
    observed = f1_score(labels, first, average="macro") - f1_score(labels, second, average="macro")
    low, high = np.quantile(differences, [0.025, 0.975])
    return {"difference": round(float(observed), 4), "low": round(float(low), 4),
            "high": round(float(high), 4)}


# --- Step 3: the combinations, always scored on songs the combiner did not see ---

def stack_models(probabilities, labels, folds):
    """logistic regression on the log probabilities, fitted on four folds and used on the fifth."""
    features = np.log(np.column_stack(probabilities).clip(min=SMALLEST_PROBABILITY))
    predicted = np.zeros(len(labels), dtype=int)
    for fold in np.unique(folds):
        is_held_out = folds == fold
        training_labels = labels[~is_held_out]
        counts = np.bincount(training_labels, minlength=len(GENRES))
        # Rare genres count more, like the weighted loss of the transformer
        genre_weights = np.sqrt(counts.mean() / counts)
        model = LogisticRegression(C=1, max_iter=1000)
        model.fit(features[~is_held_out], training_labels, sample_weight=genre_weights[training_labels])
        predicted[is_held_out] = model.predict(features[is_held_out])
    return predicted


# --- Step 4: evidence that comes from the saved search and the historical study ---

def search_evidence():
    """descriptive summaries of the 14 optuna trials (the settings changed together, so no causal claim)."""
    trials = pd.read_csv(MODEL_FOLDER / "search_trials.csv", encoding="utf-8")
    finished = trials[trials["validation_f1_macro"].notna()]
    evidence = {"trials": int(len(finished)),
                "best": round(float(finished["validation_f1_macro"].max()), 4),
                "queued_first": round(float(finished.loc[finished["number"] == 0, "validation_f1_macro"].iloc[0]), 4)}
    for column in ["params_objective", "params_reading"]:
        summary = {}
        for value, rows in finished.groupby(column):
            summary[str(value)] = {"trials": int(len(rows)),
                                   "mean": round(float(rows["validation_f1_macro"].mean()), 4),
                                   "best": round(float(rows["validation_f1_macro"].max()), 4)}
        evidence[column.replace("params_", "")] = summary
    return evidence


def pilot_evidence():
    """the pilot comparison of the two encoders, with the same settings and the same songs."""
    selection = json.loads((MODEL_FOLDER / "selection.json").read_text(encoding="utf-8"))
    evidence = {}
    for name in selection:
        evidence[name] = round(float(selection[name]["validation_f1_macro"]), 4)
    return evidence


def historical_evidence():
    """holdout macro f1 of the seven families of the 24-hour study (another split, not comparable)."""
    holdout_file = PROJECT_FOLDER / "past_models" / "results" / "holdout.json"
    if not holdout_file.exists():
        return {}
    holdout = json.loads(holdout_file.read_text(encoding="utf-8"))
    evidence = {}
    for name in ["modernbert_73", "modernbert", "roberta", "xlmr", "tfidf", "deberta", "han", "textcnn"]:
        evidence[name] = round(float(holdout[name]["f1_macro"]), 4)
    return evidence


# --- Step 5: put everything together ---

def main():
    valid = load_validation()
    labels = np.searchsorted(GENRES, valid["tag"].to_numpy())
    roberta = np.load(MODEL_FOLDER / "validation_probabilities.npy")
    word, char, token_lengths = load_tfidf(valid)
    tfidf = (word + char) / 2
    print(f"Validation songs: {len(valid):,} in {valid['group'].nunique():,} groups")

    # The predictions compared on exactly the same songs
    folds = grouped_folds(valid, BIAS_FOLDS, SPLIT_SEED)
    predictions = {
        "majority (always pop)": np.full(len(labels), GENRES.index("pop")),
        "word TF-IDF": word.argmax(axis=1),
        "character TF-IDF": char.argmax(axis=1),
        "word + character TF-IDF": tfidf.argmax(axis=1),
        "RoBERTa (submitted)": roberta.argmax(axis=1),
        "80% RoBERTa + 20% TF-IDF": (BLEND_ROBERTA_SHARE * roberta + (1 - BLEND_ROBERTA_SHARE) * tfidf).argmax(axis=1),
        "stack of RoBERTa and TF-IDF": stack_models([roberta, word, char], labels, folds),
    }
    models = {}
    for name, predicted in predictions.items():
        models[name] = score(labels, predicted)
        print(f"{name:32s} macro F1 {models[name]['macro_f1']:.4f}   accuracy {models[name]['accuracy']:.4f}")

    # The submitted model must still give the reference score
    if abs(models["RoBERTa (submitted)"]["macro_f1"] - 0.6221) > 0.00005:
        raise ValueError("The saved RoBERTa predictions do not give the reference macro F1 0.6221.")

    groups = valid["group"].to_numpy()
    differences = {
        "word TF-IDF vs majority": paired_difference(labels, predictions["word TF-IDF"],
                                                     predictions["majority (always pop)"], groups),
        "adding character TF-IDF": paired_difference(labels, predictions["word + character TF-IDF"],
                                                     predictions["word TF-IDF"], groups),
        "RoBERTa vs TF-IDF": paired_difference(labels, predictions["RoBERTa (submitted)"],
                                               predictions["word + character TF-IDF"], groups),
        "blend vs RoBERTa": paired_difference(labels, predictions["80% RoBERTa + 20% TF-IDF"],
                                              predictions["RoBERTa (submitted)"], groups),
        "stack vs RoBERTa": paired_difference(labels, predictions["stack of RoBERTa and TF-IDF"],
                                              predictions["RoBERTa (submitted)"], groups),
    }
    for name, values in differences.items():
        print(f"{name:28s} {values['difference']:+.4f}  [{values['low']:+.4f}, {values['high']:+.4f}]")

    # Where RoBERTa and TF-IDF disagree, and how much the passage limit matters
    roberta_right = predictions["RoBERTa (submitted)"] == labels
    tfidf_right = predictions["word + character TF-IDF"] == labels
    is_truncated = token_lengths > TOKEN_LIMIT
    adjustment, _ = evaluate(valid, roberta)
    results = {
        "validation_songs": int(len(valid)),
        "validation_groups": int(valid["group"].nunique()),
        "models": models,
        "differences": differences,
        "disagreements": {"roberta_right_tfidf_wrong": int((roberta_right & ~tfidf_right).sum()),
                          "tfidf_right_roberta_wrong": int((tfidf_right & ~roberta_right).sum())},
        "truncation": {"truncated_songs": int(is_truncated.sum()),
                       "share": round(float(is_truncated.mean()), 4),
                       "errors": int((~roberta_right).sum()),
                       "errors_in_truncated_songs": int((~roberta_right & is_truncated).sum())},
        "adjustment": {"plain_macro_f1": round(float(adjustment["plain_macro_f1"]), 6),
                       "attempted_macro_f1": round(float(adjustment["attempted_macro_f1"]), 6)},
        "pilot": pilot_evidence(),
        "search": search_evidence(),
        "historical_holdout": historical_evidence(),
    }
    OUTPUT_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

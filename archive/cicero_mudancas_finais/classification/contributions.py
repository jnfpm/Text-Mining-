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
HISTORICAL_FAMILIES = ["modernbert_73", "modernbert", "roberta", "xlmr",
                       "tfidf", "deberta", "han", "textcnn"]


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
    """the word and character tf-idf probabilities and token lengths of every song.

    the saved file must list the songs in the same order as the roberta predictions.
    """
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
    genre_range = range(len(GENRES))
    genre_f1 = f1_score(labels, predicted, labels=genre_range, average=None, zero_division=0)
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
    counts = np.bincount(codes, minlength=number_of_groups * cells)
    return counts.reshape(number_of_groups, cells)


def macro_f1_from_matrix(matrix):
    """macro f1 of a 6 x 6 confusion matrix (a genre never seen nor predicted counts as 0)."""
    songs_per_genre = matrix.sum(axis=0) + matrix.sum(axis=1)
    genre_f1 = 2 * matrix.diagonal() / np.clip(songs_per_genre, 1, None)
    return genre_f1.mean()


def paired_difference(labels, first, second, groups):
    """macro f1 of first minus second, with a 95% interval from resampling whole groups.

    both models are scored on the same resampled groups, so the interval is paired.
    it describes the validation songs only: retraining and choosing settings add more doubt.
    """
    _, group_numbers = np.unique(groups, return_inverse=True)
    number_of_groups = group_numbers.max() + 1
    first_counts = group_counts(labels, first, group_numbers, number_of_groups)
    second_counts = group_counts(labels, second, group_numbers, number_of_groups)
    random_generator = np.random.default_rng(SPLIT_SEED)
    shape = (len(GENRES), len(GENRES))
    differences = []
    for _ in range(BOOTSTRAP_REPEATS):
        # Draw the groups with replacement: copies says how often each group is used
        drawn = random_generator.integers(number_of_groups, size=number_of_groups)
        copies = np.bincount(drawn, minlength=number_of_groups)
        first_score = macro_f1_from_matrix((copies @ first_counts).reshape(shape))
        second_score = macro_f1_from_matrix((copies @ second_counts).reshape(shape))
        differences.append(first_score - second_score)
    first_f1 = f1_score(labels, first, average="macro")
    second_f1 = f1_score(labels, second, average="macro")
    low, high = np.quantile(differences, [0.025, 0.975])
    return {"difference": round(float(first_f1 - second_f1), 4),
            "low": round(float(low), 4), "high": round(float(high), 4)}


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
        song_weights = genre_weights[training_labels]
        model = LogisticRegression(C=1, max_iter=1000)
        model.fit(features[~is_held_out], training_labels, sample_weight=song_weights)
        predicted[is_held_out] = model.predict(features[is_held_out])
    return predicted


def make_predictions(valid, labels, roberta, word, char):
    """the genre predicted for every validation song by each model or combination."""
    tfidf = (word + char) / 2
    blend = BLEND_ROBERTA_SHARE * roberta + (1 - BLEND_ROBERTA_SHARE) * tfidf
    folds = grouped_folds(valid, BIAS_FOLDS, SPLIT_SEED)
    stack = stack_models([roberta, word, char], labels, folds)
    return {
        "majority (always pop)": np.full(len(labels), GENRES.index("pop")),
        "word TF-IDF": word.argmax(axis=1),
        "character TF-IDF": char.argmax(axis=1),
        "word + character TF-IDF": tfidf.argmax(axis=1),
        "RoBERTa (submitted)": roberta.argmax(axis=1),
        "80% RoBERTa + 20% TF-IDF": blend.argmax(axis=1),
        "stack of RoBERTa and TF-IDF": stack,
    }


def compare_steps(labels, predictions, groups):
    """the macro f1 each step adds, as pairs (new model, model before the step)."""
    steps = {
        "word TF-IDF vs majority": ["word TF-IDF", "majority (always pop)"],
        "adding character TF-IDF": ["word + character TF-IDF", "word TF-IDF"],
        "RoBERTa vs TF-IDF": ["RoBERTa (submitted)", "word + character TF-IDF"],
        "blend vs RoBERTa": ["80% RoBERTa + 20% TF-IDF", "RoBERTa (submitted)"],
        "stack vs RoBERTa": ["stack of RoBERTa and TF-IDF", "RoBERTa (submitted)"],
    }
    differences = {}
    for step, (new_model, old_model) in steps.items():
        differences[step] = paired_difference(labels, predictions[new_model],
                                              predictions[old_model], groups)
        values = differences[step]
        print(f"{step:28s} {values['difference']:+.4f}  "
              f"[{values['low']:+.4f}, {values['high']:+.4f}]")
    return differences


# --- Step 4: evidence that comes from the saved search and the historical study ---

def summarize_trials(trials, column):
    """number of trials, mean and best score for every value of one optuna setting."""
    summary = {}
    for value, rows in trials.groupby(column):
        summary[str(value)] = {"trials": int(len(rows)),
                               "mean": round(float(rows["validation_f1_macro"].mean()), 4),
                               "best": round(float(rows["validation_f1_macro"].max()), 4)}
    return summary


def search_evidence():
    """descriptive summaries of the optuna trials.

    the settings changed together in every trial, so these numbers suggest effects
    but cannot prove them.
    """
    trials = pd.read_csv(MODEL_FOLDER / "search_trials.csv", encoding="utf-8")
    finished = trials[trials["validation_f1_macro"].notna()]
    first_trial = finished[finished["number"] == 0]
    return {"trials": int(len(finished)),
            "best": round(float(finished["validation_f1_macro"].max()), 4),
            "queued_first": round(float(first_trial["validation_f1_macro"].iloc[0]), 4),
            "objective": summarize_trials(finished, "params_objective"),
            "reading": summarize_trials(finished, "params_reading")}


def pilot_evidence():
    """the pilot comparison of the two encoders, with the same settings and the same songs."""
    selection = json.loads((MODEL_FOLDER / "selection.json").read_text(encoding="utf-8"))
    evidence = {}
    for name in selection:
        evidence[name] = round(float(selection[name]["validation_f1_macro"]), 4)
    return evidence


def historical_evidence():
    """holdout macro f1 of the families of the 24-hour study.

    that study used another split, so only the order of the families can be compared.
    """
    holdout_file = PROJECT_FOLDER / "past_models" / "results" / "holdout.json"
    if not holdout_file.exists():
        return {}
    holdout = json.loads(holdout_file.read_text(encoding="utf-8"))
    evidence = {}
    for name in HISTORICAL_FAMILIES:
        evidence[name] = round(float(holdout[name]["f1_macro"]), 4)
    return evidence


def truncation_evidence(labels, roberta_predicted, token_lengths):
    """how many songs are longer than the four passages, and how many errors fall on them."""
    is_wrong = roberta_predicted != labels
    is_truncated = token_lengths > TOKEN_LIMIT
    return {"truncated_songs": int(is_truncated.sum()),
            "share": round(float(is_truncated.mean()), 4),
            "errors": int(is_wrong.sum()),
            "errors_in_truncated_songs": int((is_wrong & is_truncated).sum())}


# --- Step 5: put everything together ---

def main():
    valid = load_validation()
    labels = np.searchsorted(GENRES, valid["tag"].to_numpy())
    roberta = np.load(MODEL_FOLDER / "validation_probabilities.npy")
    word, char, token_lengths = load_tfidf(valid)
    print(f"Validation songs: {len(valid):,} in {valid['group'].nunique():,} groups")

    # Every model scored on exactly the same songs
    predictions = make_predictions(valid, labels, roberta, word, char)
    models = {}
    for name, predicted in predictions.items():
        models[name] = score(labels, predicted)
        print(f"{name:32s} macro F1 {models[name]['macro_f1']:.4f}   "
              f"accuracy {models[name]['accuracy']:.4f}")

    # The submitted model must still give the reference score
    if abs(models["RoBERTa (submitted)"]["macro_f1"] - 0.6221) > 0.00005:
        raise ValueError("The saved RoBERTa predictions do not give the reference macro F1 0.6221.")

    differences = compare_steps(labels, predictions, valid["group"].to_numpy())

    # Where RoBERTa and TF-IDF disagree
    roberta_right = predictions["RoBERTa (submitted)"] == labels
    tfidf_right = predictions["word + character TF-IDF"] == labels
    disagreements = {"roberta_right_tfidf_wrong": int((roberta_right & ~tfidf_right).sum()),
                     "tfidf_right_roberta_wrong": int((tfidf_right & ~roberta_right).sum())}

    # The per-genre adjustment that was tried and rejected
    adjustment, _ = evaluate(valid, roberta)

    results = {
        "validation_songs": int(len(valid)),
        "validation_groups": int(valid["group"].nunique()),
        "models": models,
        "differences": differences,
        "disagreements": disagreements,
        "truncation": truncation_evidence(labels, predictions["RoBERTa (submitted)"],
                                          token_lengths),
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

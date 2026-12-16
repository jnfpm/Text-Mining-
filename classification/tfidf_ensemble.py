# TF-IDF Ensemble - trains fast classic models and combines them, scored with macro F1
#
# Run it from the project folder:
#   python -m classification.tfidf_ensemble                 (all the songs)
#   python -m classification.tfidf_ensemble --sample 0.03   (3% of the songs, a quick check)

import argparse
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from classification.config import BIAS_FOLDS, GENRES, MODEL_SEED, SPLIT_SEED
from classification.datasets import build_submission, grouped_folds
from classification.evaluation import apply_bias, describe_predictions, fit_bias, intervals
from classification.main import cached_scores, prepare, sample_rows
from classification.preprocessing import make_cleaning
from classification.training import genre_numbers, save_json

# --- Settings ---
MAX_FEATURES = 400_000      # keep only the most frequent words or letter pieces
MIN_SONGS = 3               # ignore words that appear in fewer than 3 songs
SVM_C = 0.05                # small C = simpler model, less overfitting
STACKING_FOLDS = 5          # parts of the training songs used for out-of-fold scores
BAYES_ALPHA = 0.3           # smoothing for words never seen in a genre
STACKER_C = 0.1
GREEDY_ROUNDS = 15          # how many votes the greedy ensemble gives out
SMALLEST_SCORE = 1e-6       # avoids the logarithm of zero

# The three ways of cutting the lyrics into pieces: (analyzer, smallest n, biggest n)
# char_wb takes letter pieces inside words only, never across two words
TEXT_VIEWS = {
    "word_1_2": ("word", 1, 2),
    "char_3_5": ("char_wb", 3, 5),
    "char_4_6": ("char_wb", 4, 6),
}
# Each group of tables is joined side by side and gets its own models
TABLE_GROUPS = {
    "word_1_2": ["word_1_2"],
    "char_3_5": ["char_3_5"],
    "char_4_6": ["char_4_6"],
    "word_and_char": ["word_1_2", "char_3_5"],
}
# Keeps short words such as "i" and contractions such as "don't"
WORD_PATTERN = r"\b\w[\w']*"

# A chorus header is "[Chorus: ...]" or a line that only says "Chorus"
CHORUS_HEADER = re.compile(
    r"^\s*(?:\[\s*(?:chorus|hook|refrain)\b|(?:chorus|hook|refrain)\s*\d*\s*:?\s*$)",
    re.IGNORECASE | re.MULTILINE)


# --- Step 1: Structural features ---

def song_structure(raw_text, clean_text):
    """describe the shape of one song with eight numbers.

    raw_text still has the section headers, which are needed to count the choruses.
    clean_text has only the sung lines.
    """
    lines = []
    for line in clean_text.lower().splitlines():
        if line.strip() != "":
            lines.append(line.strip())
    words = clean_text.lower().split()

    # max(..., 1) avoids dividing by zero when a song is empty
    number_of_lines = max(len(lines), 1)
    number_of_words = max(len(words), 1)
    line_counts = Counter(lines)
    most_repeated = max(line_counts.values(), default=0)
    chorus_count = len(CHORUS_HEADER.findall(raw_text))

    return [
        len(words),
        len(lines),
        len(words) / number_of_lines,                       # line length
        len(set(words)) / number_of_words,                  # vocabulary richness
        (len(lines) - len(line_counts)) / number_of_lines,  # share of repeated lines
        most_repeated / number_of_lines,
        chorus_count,
        chorus_count / number_of_lines,
    ]


def structure_table(raw_lyrics, clean_lyrics):
    """return one row of structural features per song."""
    rows = []
    for raw_text, clean_text in zip(raw_lyrics, clean_lyrics):
        rows.append(song_structure(raw_text, clean_text))
    return np.array(rows)


# --- Step 2: Base models ---

class NaiveBayesSVM:
    """an svm that reads tf-idf scores multiplied by how typical each word is of a genre.

    one svm is trained per genre: this genre against all the others.
    """

    def fit(self, features, labels):
        self.word_weights = []
        self.svms = []
        for genre in range(len(GENRES)):
            is_genre = labels == genre
            # How common each word is inside and outside the genre (+1 avoids zeros)
            inside = np.asarray(features[is_genre].sum(axis=0)).ravel() + 1
            outside = np.asarray(features[~is_genre].sum(axis=0)).ravel() + 1
            weights = np.log(inside / inside.sum()) - np.log(outside / outside.sum())
            svm = LinearSVC(C=SVM_C, class_weight="balanced", random_state=MODEL_SEED)
            svm.fit(features.multiply(weights).tocsr(), is_genre)
            self.word_weights.append(weights)
            self.svms.append(svm)
        return self

    def decision_function(self, features):
        columns = []
        for weights, svm in zip(self.word_weights, self.svms):
            columns.append(svm.decision_function(features.multiply(weights).tocsr()))
        return np.column_stack(columns)


def softmax(decision_scores):
    """turn the svm scores of each song into positive numbers that sum to 1."""
    # Subtracting the biggest score keeps the exponential from overflowing
    shifted = decision_scores - decision_scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def predict_scores(model, features):
    """return one row per song and one column per genre, in the order of GENRES."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)
    return softmax(model.decision_function(features))


def fit_and_save(name, model, train_features, train_labels, train_folds, valid_features,
                 test_features, folder):
    """train one model and save its training, validation and test scores.

    the training scores are out-of-fold: each song is scored by a model that did not
    learn from it. otherwise the stacking would trust models that only memorised songs.
    returns the seconds it took.
    """
    start = time.time()
    train_scores = np.zeros((len(train_labels), len(GENRES)))
    for fold in np.unique(train_folds):
        held_out = train_folds == fold
        model.fit(train_features[~held_out], train_labels[~held_out])
        train_scores[held_out] = predict_scores(model, train_features[held_out])
    np.save(folder / f"{name}_train.npy", train_scores)

    # The last fit uses all the training songs
    model.fit(train_features, train_labels)
    np.save(folder / f"{name}_valid.npy", predict_scores(model, valid_features))
    np.save(folder / f"{name}_test.npy", predict_scores(model, test_features))
    seconds = time.time() - start
    print(f"{name}: {seconds:.0f} seconds", flush=True)
    return seconds


def build_tables(view_names, train_lyrics, valid_lyrics, test_lyrics):
    """build the tf-idf tables and join them side by side.

    the vocabulary comes from the training songs only and never uses their genres.
    """
    train_tables = []
    valid_tables = []
    test_tables = []
    for view_name in view_names:
        analyzer, smallest_n, biggest_n = TEXT_VIEWS[view_name]
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=(smallest_n, biggest_n),
                                     token_pattern=WORD_PATTERN, min_df=MIN_SONGS,
                                     max_features=MAX_FEATURES, sublinear_tf=True,
                                     dtype=np.float32)
        train_tables.append(vectorizer.fit_transform(train_lyrics))
        valid_tables.append(vectorizer.transform(valid_lyrics))
        test_tables.append(vectorizer.transform(test_lyrics))
    return (hstack(train_tables).tocsr(), hstack(valid_tables).tocsr(),
            hstack(test_tables).tocsr())


def train_table_group(group_name, train_lyrics, train_labels, train_folds, valid_lyrics,
                      test_lyrics, folder):
    """train four models on one group of tables. returns model name -> seconds."""
    start = time.time()
    train_features, valid_features, test_features = build_tables(
        TABLE_GROUPS[group_name], train_lyrics, valid_lyrics, test_lyrics)
    print(f"{group_name}: table {train_features.shape}, {time.time() - start:.0f} seconds",
          flush=True)

    # "balanced" gives small genres bigger weights, because macro F1 counts every genre equally
    models = {
        "multinomial": MultinomialNB(alpha=BAYES_ALPHA),
        "complement": ComplementNB(alpha=BAYES_ALPHA),
        "svm": LinearSVC(C=SVM_C, class_weight="balanced", random_state=MODEL_SEED),
        "nbsvm": NaiveBayesSVM(),
    }
    seconds = {}
    for model_name, model in models.items():
        name = f"{group_name}_{model_name}"
        seconds[name] = fit_and_save(name, model, train_features, train_labels, train_folds,
                                     valid_features, test_features, folder)
    return seconds


def train_base_models(train, valid, test, cleaning, folder):
    """train all the base models and return a dictionary model name -> seconds."""
    cleaner = make_cleaning(cleaning)
    train_lyrics = cleaner.transform(train["lyrics"])
    valid_lyrics = cleaner.transform(valid["lyrics"])
    test_lyrics = cleaner.transform(test["lyrics"])
    train_labels = genre_numbers(train)
    # Songs by the same artist stay in the same fold
    train_folds = grouped_folds(train, STACKING_FOLDS, SPLIT_SEED)

    # One process per group of tables, so they are trained at the same time
    jobs = []
    for group_name in TABLE_GROUPS:
        jobs.append(delayed(train_table_group)(group_name, train_lyrics, train_labels,
                                               train_folds, valid_lyrics, test_lyrics, folder))
    results = Parallel(n_jobs=len(TABLE_GROUPS))(jobs)
    seconds = {}
    for result in results:
        seconds.update(result)

    # The structural features have very different sizes, so they are scaled first
    structure_model = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    seconds["structure_logistic"] = fit_and_save(
        "structure_logistic", structure_model, structure_table(train["lyrics"], train_lyrics),
        train_labels, train_folds, structure_table(valid["lyrics"], valid_lyrics),
        structure_table(test["lyrics"], test_lyrics), folder)
    return seconds


# --- Step 3: Combining the models ---
# "scores" always has the shape (models, songs, genres)

def weighted_average(scores, weights):
    """average the scores of the models, each model counted with its weight."""
    return np.average(scores, axis=0, weights=weights)


def greedy_weights(scores, labels):
    """give out votes one by one, always to the model that helps macro F1 the most."""
    votes = np.zeros(len(scores))
    best_votes = votes
    best_score = -1
    for _ in range(GREEDY_ROUNDS):
        round_scores = []
        for model_number in range(len(scores)):
            candidate = votes.copy()
            candidate[model_number] = candidate[model_number] + 1
            predicted = weighted_average(scores, candidate).argmax(axis=1)
            round_scores.append(describe_predictions(labels, predicted)["f1_macro"])
        winner = int(np.argmax(round_scores))
        votes[winner] = votes[winner] + 1
        if round_scores[winner] > best_score:
            best_score = round_scores[winner]
            best_votes = votes.copy()
    return best_votes


def stacking_table(scores):
    """put the log scores of every model side by side: one row per song."""
    log_scores = np.log(scores + SMALLEST_SCORE)
    return np.concatenate(list(log_scores), axis=1)


def fit_combiner(method, scores, labels):
    """learn how to combine the models: returns weights, or a model when stacking."""
    if method == "average":
        return np.ones(len(scores))
    if method == "greedy":
        return greedy_weights(scores, labels)
    if method == "stacking":
        stacker = LogisticRegression(C=STACKER_C, max_iter=2000)
        return stacker.fit(stacking_table(scores), labels)
    raise ValueError(f"Unknown method: {method}")


def combine(method, combiner, scores):
    """use a fitted combiner to get one table of genre scores."""
    if method == "stacking":
        return combiner.predict_proba(stacking_table(scores))
    return weighted_average(scores, combiner)


def cross_fit(method, scores, labels, folds):
    """predict every validation song with a combiner that never saw that song.

    the combiner and the genre multipliers are fitted on four folds and used on the fifth.
    returns the predictions without and with the genre multipliers.
    """
    plain = np.zeros(len(labels), dtype=int)
    adjusted = np.zeros(len(labels), dtype=int)
    for fold in np.unique(folds):
        held_out = folds == fold
        combiner = fit_combiner(method, scores[:, ~held_out], labels[~held_out])
        fitted_scores = combine(method, combiner, scores[:, ~held_out])
        bias = fit_bias(fitted_scores, labels[~held_out])
        held_out_scores = combine(method, combiner, scores[:, held_out])
        plain[held_out] = held_out_scores.argmax(axis=1)
        adjusted[held_out] = apply_bias(held_out_scores, bias)
    return plain, adjusted


def out_of_fold_stack(train_labels, train_scores, valid_scores, test_scores):
    """learn the stacking from the training songs. returns its validation and test scores."""
    stacker = fit_combiner("stacking", train_scores, train_labels)
    return (combine("stacking", stacker, valid_scores),
            combine("stacking", stacker, test_scores))


def list_experiments(base_names):
    """return the experiments as (name, method, models used).

    oof_stack is the stacking learned from the out-of-fold scores of the training songs.
    """
    linear_names = []
    for name in base_names:
        if "svm" in name:
            linear_names.append(name)

    experiments = []
    for name in base_names + ["oof_stack", "roberta"]:
        experiments.append((name, "average", [name]))       # each model alone
    experiments.append(("average_all", "average", base_names))
    experiments.append(("average_svm", "average", linear_names))
    experiments.append(("greedy", "greedy", base_names))
    experiments.append(("stacking", "stacking", base_names))
    experiments.append(("oof_stack_roberta", "stacking", ["oof_stack", "roberta"]))
    experiments.append(("greedy_roberta", "greedy", base_names + ["roberta"]))
    experiments.append(("stacking_roberta", "stacking", base_names + ["roberta"]))
    return experiments


def select_scores(all_scores, names):
    """stack the score tables of the chosen models into one array."""
    tables = []
    for name in names:
        tables.append(all_scores[name])
    return np.array(tables)


def compare_ensembles(valid, valid_scores, base_names, seconds):
    """score every experiment. returns the results table and the predictions of each row."""
    labels = genre_numbers(valid)
    folds = grouped_folds(valid, BIAS_FOLDS, SPLIT_SEED)
    rows = []
    predictions = {}
    for name, method, used_names in list_experiments(base_names):
        scores = select_scores(valid_scores, used_names)
        plain, adjusted = cross_fit(method, scores, labels, folds)
        for multipliers, predicted in [(False, plain), (True, adjusted)]:
            report = describe_predictions(labels, predicted)
            rows.append({"name": name, "method": method, "multipliers": multipliers,
                         "f1_macro": report["f1_macro"], "accuracy": report["accuracy"],
                         "seconds": seconds.get(name)})
            predictions[(name, multipliers)] = predicted
    results = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    return results, predictions


# --- Step 4: Submission ---

def predict_test(row, valid, valid_scores, test_scores, base_names):
    """fit the chosen ensemble on all the validation songs and predict the test songs."""
    labels = genre_numbers(valid)
    for name, method, used_names in list_experiments(base_names):
        if name == row["name"]:
            fit_scores = select_scores(valid_scores, used_names)
            combiner = fit_combiner(method, fit_scores, labels)
            bias = np.ones(len(GENRES))
            if row["multipliers"]:
                bias = fit_bias(combine(method, combiner, fit_scores), labels)
            scores = combine(method, combiner, select_scores(test_scores, used_names))
            return np.array(GENRES)[apply_bias(scores, bias)]
    raise ValueError(f"Unknown experiment: {row['name']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=float, default=1, help="share of the songs to use")
    sample = parser.parse_args().sample

    # The same split, exclusions and saved scores as our final RoBERTa
    run = prepare()
    train = run["train"]
    valid = run["valid"]
    test = run["test"]
    template = run["template"]
    folder = run["folder"]
    roberta_valid = cached_scores(valid, "validation")
    roberta_test = cached_scores(test, "test")

    if sample < 1:
        train = sample_rows(train, sample)
        small_valid = sample_rows(valid, sample)
        small_test = test.sample(frac=sample, random_state=SPLIT_SEED)
        # Keep only the RoBERTa scores of the sampled songs, in the same order
        roberta_valid = roberta_valid[valid.index.get_indexer(small_valid.index)]
        roberta_test = roberta_test[test.index.get_indexer(small_test.index)]
        valid = small_valid
        test = small_test
        template = template[template["id"].isin(test["id"])]
    print(f"Songs: {len(train):,} training, {len(valid):,} validation, {len(test):,} test")

    seconds = train_base_models(train, valid, test, run["settings"]["cleaning"], folder)
    base_names = list(seconds)
    valid_scores = {"roberta": roberta_valid}
    test_scores = {"roberta": roberta_test}
    train_scores = {}
    for name in base_names:
        valid_scores[name] = np.load(folder / f"{name}_valid.npy")
        test_scores[name] = np.load(folder / f"{name}_test.npy")
        train_scores[name] = np.load(folder / f"{name}_train.npy")

    valid_scores["oof_stack"], test_scores["oof_stack"] = out_of_fold_stack(
        genre_numbers(train), select_scores(train_scores, base_names),
        select_scores(valid_scores, base_names), select_scores(test_scores, base_names))

    results, predictions = compare_ensembles(valid, valid_scores, base_names, seconds)
    results.to_csv(folder / "ensemble_results.csv", index=False, encoding="utf-8")
    print(results.to_string(index=False))

    # One submission without any neural network, and one that may also use RoBERTa
    uses_roberta = results["name"].str.contains("roberta")
    choices = {"classic": results[~uses_roberta].iloc[0],
               "with_roberta": results[uses_roberta].iloc[0]}
    for label, best in choices.items():
        best_predictions = predictions[(best["name"], best["multipliers"])]
        limits = intervals(valid, best_predictions)
        print(f"Best {label}: {best['name']}, macro F1 {best['f1_macro']:.4f}, "
              f"95% interval {limits[0][0]:.4f} to {limits[1][0]:.4f}")
        save_json(describe_predictions(genre_numbers(valid), best_predictions),
                  folder / f"report_{label}.json")

        genres = predict_test(best, valid, valid_scores, test_scores, base_names)
        submission = build_submission(test["id"], genres, template)
        submission.to_csv(folder / f"submission_{label}.csv", index=False)
        print(f"Saved {len(submission):,} predictions in {folder / f'submission_{label}.csv'}")


if __name__ == "__main__":
    main()

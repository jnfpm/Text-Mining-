# Benchmark notebook builder - writes notebooks/benchmark_tests.ipynb
import sys
from pathlib import Path

import nbformat

PROJECT_FOLDER = Path(__file__).resolve().parents[2]
NOTEBOOK_FILE = PROJECT_FOLDER / "notebooks" / "benchmark_tests.ipynb"
if len(sys.argv) > 1:
    NOTEBOOK_FILE = Path(sys.argv[1])


def markdown(text):
    """returns a markdown cell with the given text"""
    return nbformat.v4.new_markdown_cell(text.strip())


def remove_comments(text):
    """removes comment lines, end-of-line comments and one-line docstrings"""
    kept_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped.startswith('"""') and stripped.endswith('"""') and len(stripped) > 6:
            continue
        if "  # " in line:
            line = line[:line.index("  # ")].rstrip()
        kept_lines.append(line)
    return "\n".join(kept_lines)


def code(text):
    """returns a code cell with the given source, without comments"""
    return nbformat.v4.new_code_cell(remove_comments(text.strip()))


def h2(number, title, anchor):
    """returns the html for a section title in the style of the other notebooks"""
    return (f'<h2 style="color: #4166c4; font-weight: 400;">{number}. {title} '
            f'<a id="{anchor}"></a></h2>')


cells = []

cells.append(markdown("""
<h1 style="color: #4166c4; font-weight: 700;">Benchmark Tests</h1>

## Table of Contents

- [1. Why these benchmarks](#why)
- [2. Setup and data](#setup)
- [3. Shared scores of the final model](#shared)
- [4. Benchmark A: guessing baselines](#dummy)
- [5. Benchmark B: which second model?](#second)
- [6. Benchmark C: is the gain of the trees real?](#bootstrap)
- [7. Benchmark D: near-duplicate lyrics](#duplicates)
- [8. Benchmark E: logistic regression, tuned](#logistic)
- [9. Benchmark F: no folds, 3 folds or 5 folds?](#folds)
- [10. Summary](#summary)
"""))

cells.append(markdown(h2(1, "Why these benchmarks", "why") + """

The final classifier (notebook `4_classifier`) reads character n-grams with a linear SVM and then
combines its six genre scores with eight layout numbers in boosted trees. Earlier searches tuned
the text, the cleaning and the trees, and `genre_search/classifier_benchmark.py` showed that the
linear SVM beats the other scikit-learn classifiers on the same features. This notebook answers
the questions that were still open:

| Benchmark | Question |
|---|---|
| A | How much better than guessing is the model? |
| B | Do we need boosted trees on top, or would a simpler second model do? |
| C | Is the gain of the trees over the SVM real, or luck of the validation songs? |
| D | Does the score depend on near-identical lyrics appearing in training and scoring? |
| E | Does logistic regression catch up with the SVM once it is tuned and converges? |
| F | Do the out-of-fold scores matter, and are 3 folds enough? |

Like every model in the project, these benchmarks use **only the lyrics**. The `id` column only
links rows and `tag` is the genre we predict. All models are trained on the training songs and
scored on the validation songs from notebook 2.
"""))

cells.append(markdown(h2(2, "Setup and data", "setup") + """

We load the same files as the final notebook and apply the same cleaning: performer names in
section headers and production credits are removed, everything else stays as written.
"""))

cells.append(code('''
from pathlib import Path
import hashlib
import json
import re
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedGroupKFold
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_FOLDER = Path.cwd()
if not (PROJECT_FOLDER / "data").exists():
    PROJECT_FOLDER = PROJECT_FOLDER.parent
sys.path.insert(0, str(PROJECT_FOLDER))

from tools.lyric_cleaning import clean_brackets

DATA_FOLDER = PROJECT_FOLDER / "data" / "processed"
RESULTS_FOLDER = PROJECT_FOLDER / "data" / "benchmark_tests"
CACHE_FOLDER = PROJECT_FOLDER / "data" / "cache" / "benchmark_tests"
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
CACHE_FOLDER.mkdir(parents=True, exist_ok=True)

SEED = 42
JOBS = 3                       # parallel fits; each SVM fit needs a few GB of memory
BOOTSTRAP_ROUNDS = 1000
LOGISTIC_C_VALUES = [3, 10, 30]
LOGISTIC_MAX_ITER = 1000
SAMPLE_SONGS = None            # set to a small number (e.g. 3000) for a quick test run
GENRES = ["country", "misc", "pop", "rap", "rb", "rock"]
start = time.perf_counter()
print(f"Project folder: {PROJECT_FOLDER}")
'''))

cells.append(code('''
# Only the lyrics are used: id links rows, tag is the genre to predict
columns = ["id", "lyrics", "tag"]
train = pd.read_csv(DATA_FOLDER / "clean_train.csv", usecols=columns, encoding="utf-8")
validation = pd.read_csv(DATA_FOLDER / "clean_val.csv", usecols=columns, encoding="utf-8")

if SAMPLE_SONGS is not None:
    train = train.sample(n=SAMPLE_SONGS, random_state=SEED).reset_index(drop=True)
    validation = validation.sample(n=SAMPLE_SONGS // 2, random_state=SEED).reset_index(drop=True)

train["lyrics"] = train["lyrics"].fillna("")
validation["lyrics"] = validation["lyrics"].fillna("")
train_labels = train["tag"]
validation_labels = validation["tag"]
print(f"Training songs:   {len(train):,}")
print(f"Validation songs: {len(validation):,}")
'''))

cells.append(code('''
def clean_song(text):
    """removes performer names in section headers and production credits"""
    return clean_brackets(
        text,
        remove_section_headers=False,
        remove_performer_names=True,
        remove_production_credits=True,
        remove_unknown_markers=False,
        remove_bracket_symbols=False,
        remove_sung_brackets=False,
    )


def clean_songs(songs):
    """cleans a list of lyrics and returns the cleaned list"""
    cleaned = []
    for song in songs:
        cleaned.append(clean_song(song))
    return cleaned


# The cleaning is a scikit-learn step, so it can sit inside any pipeline
cleaning = FunctionTransformer(clean_songs)
train_texts = cleaning.fit_transform(train["lyrics"])
validation_texts = cleaning.transform(validation["lyrics"])
print(f"Cleaned {len(train_texts):,} training and {len(validation_texts):,} validation songs")
'''))

cells.append(code('''
def song_layout(text):
    """measures the eight layout numbers of one song (same as notebook 4)"""
    body = re.sub(r"\\[[^\\]\\n]*\\]", " ", text)
    lines = []
    for line in body.splitlines():
        if line.strip():
            lines.append(line.strip())
    words = body.lower().split()
    number_of_lines = max(1, len(lines))
    number_of_words = max(1, len(words))

    total_length = 0
    punctuated_ends = 0
    for line in lines:
        total_length = total_length + len(line)
        if line[-1] in ".,!?;:":
            punctuated_ends = punctuated_ends + 1

    non_ascii = 0
    for character in body:
        if ord(character) > 127:
            non_ascii = non_ascii + 1

    return {
        "punctuated end": punctuated_ends / number_of_lines,
        "non-ASCII share": non_ascii / max(1, len(body)),
        "blank breaks": text.count("\\n\\n"),
        "characters per line": total_length / number_of_lines,
        "verse markers": text.lower().count("[verse"),
        "words": len(words),
        "repeated line share": (len(lines) - len(set(lines))) / number_of_lines,
        "distinct word share": len(set(words)) / number_of_words,
    }


def layout_table(songs):
    """returns a table with the eight layout numbers of every song"""
    rows = []
    for song in songs:
        rows.append(song_layout(song))
    return pd.DataFrame(rows)


train_layout = layout_table(train_texts)
validation_layout = layout_table(validation_texts)
train_layout.describe().round(2)
'''))

cells.append(markdown(h2(3, "Shared scores of the final model", "shared") + """

Benchmarks A, B and C all start from the same two stages as the final model:

1. The **text model**: character 2-5 TF-IDF and a linear SVM (C = 0.1, balanced classes).
2. Its **out-of-fold scores** on the training songs (three stratified folds), which the second
   model learns from, and its scores on the validation songs from one fit on all training songs.

Computing these takes about half an hour, so the cell saves them and later runs load them.
"""))

cells.append(code('''
def make_text_model():
    """character n-gram TF-IDF followed by the linear SVM of the final model"""
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        lowercase=False,
        sublinear_tf=True,
        min_df=5,
        max_df=0.9,
        max_features=1_500_000,
        dtype=np.float32,
    )
    svm = LinearSVC(C=0.1, class_weight="balanced", random_state=SEED)
    return make_pipeline(vectorizer, svm)


scores_file = CACHE_FOLDER / f"svm_scores_{len(train)}_{len(validation)}.npz"
if scores_file.exists():
    saved = np.load(scores_file, allow_pickle=True)
    train_scores = saved["train_scores"]
    validation_scores = saved["validation_scores"]
    svm_predictions = saved["svm_predictions"]
    print(f"Loaded the saved SVM scores from {scores_file.name}")
else:
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    train_scores = cross_val_predict(make_text_model(), train_texts, train_labels, cv=folds,
                                     method="decision_function", n_jobs=JOBS)
    text_model = make_text_model()
    text_model.fit(train_texts, train_labels)
    validation_scores = text_model.decision_function(validation_texts)
    svm_predictions = text_model.predict(validation_texts)
    np.savez(scores_file, train_scores=train_scores, validation_scores=validation_scores,
             svm_predictions=svm_predictions)

svm_macro = f1_score(validation_labels, svm_predictions, average="macro")
print(f"SVM alone, validation macro F1: {svm_macro:.4f}")
print(f"Minutes so far: {(time.perf_counter() - start) / 60:.1f}")
'''))

cells.append(code('''
def make_inputs(scores, layout):
    """puts the six SVM scores and the eight layout numbers side by side"""
    inputs = pd.DataFrame(scores, columns=[f"svm {genre}" for genre in GENRES])
    for column in layout.columns:
        inputs[column] = layout[column].to_numpy()
    return inputs


def genre_weights(labels, scores):
    """gives each song 1 / (out-of-fold F1 of its genre), so hard genres count more"""
    guesses = np.array(GENRES)[scores.argmax(axis=1)]
    genre_f1 = f1_score(labels, guesses, labels=GENRES, average=None)
    weight_per_genre = {}
    for genre, score in zip(GENRES, genre_f1):
        weight_per_genre[genre] = 1 / max(score, 0.1)
    return compute_sample_weight(weight_per_genre, labels)


def make_trees(settings):
    """the boosted trees of the final model with the chosen settings"""
    return HistGradientBoostingClassifier(
        learning_rate=settings["learning_rate"],
        max_leaf_nodes=settings["max_leaf_nodes"],
        l2_regularization=settings["l2_regularization"],
        min_samples_leaf=settings["min_samples_leaf"],
        max_iter=settings["max_iter"],
        early_stopping=True,
        random_state=SEED,
    )


train_inputs = make_inputs(train_scores, train_layout)
validation_inputs = make_inputs(validation_scores, validation_layout)
train_weights = genre_weights(train_labels, train_scores)

settings_file = PROJECT_FOLDER / "data" / "final_classifier" / "overnight_best.json"
with open(settings_file, encoding="utf-8") as file:
    tree_settings = json.load(file)["settings"]
print("Tree settings of the final model:", tree_settings)

trees = make_trees(tree_settings)
trees.fit(train_inputs, train_labels, sample_weight=train_weights)
final_predictions = trees.predict(validation_inputs)
final_macro = f1_score(validation_labels, final_predictions, average="macro")
print(f"Final model, validation macro F1: {final_macro:.4f}")
'''))

cells.append(code('''
def describe(name, labels, predictions):
    """returns one result row: macro F1, accuracy and F1 of every genre"""
    row = {
        "model": name,
        "macro F1": f1_score(labels, predictions, average="macro"),
        "accuracy": accuracy_score(labels, predictions),
    }
    genre_f1 = f1_score(labels, predictions, labels=GENRES, average=None, zero_division=0)
    for genre, score in zip(GENRES, genre_f1):
        row[f"F1 {genre}"] = score
    return row


svm_row = describe("SVM alone", validation_labels, svm_predictions)
final_row = describe("SVM + layout + boosted trees (final)", validation_labels, final_predictions)
pd.DataFrame([svm_row, final_row]).round(4)
'''))

cells.append(markdown(h2(4, "Benchmark A: guessing baselines", "dummy") + """

A `DummyClassifier` ignores the lyrics completely. It shows the floor that every real model has to
beat:

- **most frequent**: always predicts pop, the largest genre;
- **stratified**: guesses at random with the genre shares of the training songs;
- **uniform**: guesses each of the six genres with the same chance.
"""))

cells.append(code('''
baseline_rows = []
for strategy in ["most_frequent", "stratified", "uniform"]:
    dummy = DummyClassifier(strategy=strategy, random_state=SEED)
    dummy.fit(train_inputs, train_labels)
    guesses = dummy.predict(validation_inputs)
    baseline_rows.append(describe(f"guess: {strategy}", validation_labels, guesses))

baseline_rows.append(svm_row)
baseline_rows.append(final_row)
baseline_table = pd.DataFrame(baseline_rows)
baseline_table.round(4).to_csv(RESULTS_FOLDER / "a_baselines.csv", index=False, encoding="utf-8")
baseline_table.round(4)
'''))

cells.append(code('''
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.barh(baseline_table["model"], baseline_table["macro F1"], color="#4166c4")
ax.invert_yaxis()
ax.set_xlabel("Validation macro F1")
ax.set_title("The model against guessing")
for position, value in enumerate(baseline_table["macro F1"]):
    ax.text(value + 0.005, position, f"{value:.3f}", va="center")
ax.set_xlim(0, 0.75)
plt.show()
'''))

cells.append(markdown(h2(5, "Benchmark B: which second model?", "second") + """

The second model reads 14 numbers per song (six SVM scores and eight layout numbers). We train
four candidates on exactly the same out-of-fold inputs and inverse-F1 weights and score them on the
validation songs:

- **no second model**: the SVM's own answer (the genre with the highest score);
- **logistic regression**: one straight boundary per genre, after scaling the 14 numbers;
- **random forest**: many deep trees on random parts of the data, averaged;
- **boosted trees** (final model): small trees added one after another, each fixing the errors of
  the previous ones.
"""))

cells.append(code('''
second_models = {
    "logistic regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)
    ),
    "random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, n_jobs=8, random_state=SEED
    ),
    "boosted trees (final)": make_trees(tree_settings),
}

second_rows = [svm_row]
for name, second_model in second_models.items():
    fit_start = time.perf_counter()
    if name == "logistic regression":
        second_model.fit(train_inputs, train_labels,
                         logisticregression__sample_weight=train_weights)
    else:
        second_model.fit(train_inputs, train_labels, sample_weight=train_weights)
    predictions = second_model.predict(validation_inputs)
    row = describe(name, validation_labels, predictions)
    row["fit seconds"] = round(time.perf_counter() - fit_start, 1)
    second_rows.append(row)
    print(f"{name}: macro F1 {row['macro F1']:.4f}")

second_table = pd.DataFrame(second_rows)
second_table.round(4).to_csv(RESULTS_FOLDER / "b_second_model.csv", index=False, encoding="utf-8")
second_table.round(4)
'''))

cells.append(code('''
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(second_table["model"], second_table["macro F1"], color="#4166c4")
ax.invert_yaxis()
lowest = second_table["macro F1"].min()
ax.set_xlim(lowest - 0.02, second_table["macro F1"].max() + 0.01)
ax.set_xlabel("Validation macro F1")
ax.set_title("Second model on the same 14 inputs")
plt.show()
'''))

cells.append(markdown(h2(6, "Benchmark C: is the gain of the trees real?", "bootstrap") + """

The validation songs are one sample. With a different sample, both scores would move a little. The
**paired bootstrap** measures how much: we draw 26,937 validation songs with replacement (some
twice, some not at all), score the SVM alone and the final model on **the same** draw, and repeat
this 1,000 times. The middle 95% of the 1,000 differences is the 95% confidence interval of the
gain. If it stays above zero, the gain is not luck of this particular validation set.
"""))

cells.append(code('''
def bootstrap_differences(labels, first_predictions, second_predictions, rounds):
    """macro F1 of both models on the same random redraws of the songs"""
    random_generator = np.random.default_rng(SEED)
    labels = np.asarray(labels)
    rows = []
    for round_number in range(rounds):
        drawn = random_generator.integers(0, len(labels), size=len(labels))
        first = f1_score(labels[drawn], first_predictions[drawn], average="macro")
        second = f1_score(labels[drawn], second_predictions[drawn], average="macro")
        rows.append({"SVM alone": first, "final model": second, "gain": second - first})
    return pd.DataFrame(rows)


bootstrap = bootstrap_differences(validation_labels, np.asarray(svm_predictions),
                                  np.asarray(final_predictions), BOOTSTRAP_ROUNDS)
interval_rows = []
for column in ["SVM alone", "final model", "gain"]:
    interval_rows.append({
        "measure": column,
        "mean": bootstrap[column].mean(),
        "2.5%": bootstrap[column].quantile(0.025),
        "97.5%": bootstrap[column].quantile(0.975),
    })
interval_table = pd.DataFrame(interval_rows)
interval_table.round(4).to_csv(RESULTS_FOLDER / "c_bootstrap.csv", index=False, encoding="utf-8")
share_positive = (bootstrap["gain"] > 0).mean()
print(f"Rounds where the final model beats the SVM: {share_positive:.1%}")
interval_table.round(4)
'''))

cells.append(code('''
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(bootstrap["gain"], bins=40, color="#9babc7")
ax.axvline(0, color="black", linewidth=1, label="no gain")
ax.axvline(interval_table.loc[2, "2.5%"], color="#4166c4", linestyle="--", label="95% interval")
ax.axvline(interval_table.loc[2, "97.5%"], color="#4166c4", linestyle="--")
ax.set_xlabel("Macro F1 gain of the final model over the SVM")
ax.set_ylabel("Bootstrap rounds")
ax.set_title("Paired bootstrap of the gain")
ax.legend()
plt.show()
'''))

cells.append(markdown(h2(7, "Benchmark D: near-duplicate lyrics", "duplicates") + """

Notebook 2 removed exact duplicates, but the same song can appear twice with small differences
(a different header, an extra line at the end). If one copy is used for training and the other for
scoring, the score is too optimistic: the model recognises the song instead of the genre.

We find such songs **from the lyrics alone**. Each song gets a fingerprint: its first 300 letters
and digits, in lower case, without spaces, punctuation or section headers. Songs with the same
fingerprint form a group. We then score the SVM in three folds twice:

- `StratifiedKFold`: the usual folds, where copies can land on both sides;
- `StratifiedGroupKFold`: the same kind of folds, but each group stays on one side.

If the two scores are close, near-duplicates do not inflate our results.
"""))

cells.append(code('''
def lyric_fingerprint(text):
    """first 300 letters and digits of the lyrics, lower case, without headers"""
    body = re.sub(r"\\[[^\\]\\n]*\\]", " ", text.lower())
    letters = re.sub(r"[^a-z0-9]", "", body)
    return letters[:300]


all_texts = train_texts + validation_texts
all_labels = pd.concat([train_labels, validation_labels], ignore_index=True)

fingerprints = []
for text in all_texts:
    fingerprints.append(lyric_fingerprint(text))
fingerprint_counts = pd.Series(fingerprints).value_counts()
group_numbers, unique_fingerprints = pd.factorize(pd.Series(fingerprints))

songs_in_shared_groups = fingerprint_counts[fingerprint_counts > 1].sum()
print(f"Songs:  {len(all_texts):,}")
print(f"Groups: {len(unique_fingerprints):,}")
print(f"Songs that share a fingerprint with another song: {songs_in_shared_groups:,}")
'''))

cells.append(code('''
splitters = {
    "stratified folds (copies may be split)": StratifiedKFold(
        n_splits=3, shuffle=True, random_state=SEED
    ),
    "grouped folds (copies kept together)": StratifiedGroupKFold(
        n_splits=3, shuffle=True, random_state=SEED
    ),
}

duplicate_rows = []
for name, splitter in splitters.items():
    # only the grouped folds need the fingerprint groups
    if isinstance(splitter, StratifiedGroupKFold):
        results = cross_validate(make_text_model(), all_texts, all_labels, groups=group_numbers,
                                 cv=splitter, scoring="f1_macro", n_jobs=JOBS)
    else:
        results = cross_validate(make_text_model(), all_texts, all_labels, cv=splitter,
                                 scoring="f1_macro", n_jobs=JOBS)
    fold_scores = results["test_score"]
    score_texts = []
    for score in fold_scores:
        score_texts.append(f"{score:.4f}")
    duplicate_rows.append({
        "folds": name,
        "mean macro F1": fold_scores.mean(),
        "fold standard deviation": fold_scores.std(),
        "fold scores": ", ".join(score_texts),
    })
    print(f"{name}: {fold_scores.mean():.4f}")

duplicate_table = pd.DataFrame(duplicate_rows)
duplicate_table.to_csv(RESULTS_FOLDER / "d_near_duplicates.csv", index=False, encoding="utf-8")
print(f"Minutes so far: {(time.perf_counter() - start) / 60:.1f}")
duplicate_table.round(4)
'''))

cells.append(markdown(h2(8, "Benchmark E: logistic regression, tuned", "logistic") + """

In the first classifier benchmark logistic regression came second (0.578 against 0.583 for the
SVM), but it stopped before converging and only the SVM had a tuned C. Here we give it a fair
chance: up to 1,000 iterations and three values of C. `GridSearchCV` with a `PredefinedSplit` trains
on the training songs and scores on the validation songs, so it uses exactly the same split as
everything else. This is the slowest benchmark (about one to two hours).
"""))

cells.append(code('''
vectorizer = make_text_model().named_steps["tfidfvectorizer"]
train_matrix = vectorizer.fit_transform(train_texts)
validation_matrix = vectorizer.transform(validation_texts)
both_matrices = vstack([train_matrix, validation_matrix]).tocsr()
both_labels = pd.concat([train_labels, validation_labels], ignore_index=True)

# -1 means "always used for training", 0 means "the one scoring set"
train_marks = np.full(len(train_texts), -1, dtype=int)
validation_marks = np.zeros(len(validation_texts), dtype=int)
split_marks = np.concatenate([train_marks, validation_marks])
train_and_validation = PredefinedSplit(split_marks)

logistic_search = GridSearchCV(
    LogisticRegression(class_weight="balanced", max_iter=LOGISTIC_MAX_ITER, random_state=SEED),
    {"C": LOGISTIC_C_VALUES},
    scoring="f1_macro",
    cv=train_and_validation,
    n_jobs=JOBS,
    refit=False,
)
logistic_search.fit(both_matrices, both_labels)

logistic_rows = []
for index, c_value in enumerate(LOGISTIC_C_VALUES):
    logistic_rows.append({
        "model": f"logistic regression, C = {c_value}",
        "macro F1": logistic_search.cv_results_["mean_test_score"][index],
        "fit minutes": logistic_search.cv_results_["mean_fit_time"][index] / 60,
    })
logistic_rows.append({"model": "linear SVM, C = 0.1 (ours)", "macro F1": svm_row["macro F1"],
                      "fit minutes": None})
logistic_table = pd.DataFrame(logistic_rows)
logistic_table.round(4).to_csv(RESULTS_FOLDER / "e_logistic.csv", index=False, encoding="utf-8")
print(f"Minutes so far: {(time.perf_counter() - start) / 60:.1f}")
logistic_table.round(4)
'''))

cells.append(markdown(h2(9, "Benchmark F: no folds, 3 folds or 5 folds?", "folds") + """

The trees learn from the six SVM scores of every training song. How those scores are made matters:

- **no folds**: one SVM is trained on all training songs and then scores those same songs. It has
  already seen every song, so its scores are far more confident and more often right than they will
  be on new songs;
- **3 folds** (final model): `cross_val_predict` trains the SVM on two thirds of the songs and scores
  the remaining third, three times, so every song is scored by an SVM that never saw it;
- **5 folds**: the same with five parts, so each SVM learns from four fifths of the songs instead of
  two thirds, at the price of five SVM fits instead of three.

In all three versions the trees, their settings and the validation songs stay the same. The
validation songs are always scored by one SVM trained on all training songs, exactly as in the final
model. Only the training scores of the trees change.
"""))

cells.append(markdown("""
First, the scores **without folds**: one SVM trained on all training songs scores the training songs
themselves.
"""))

cells.append(code('''
fold_file = CACHE_FOLDER / f"fold_variants_{len(train)}.npz"
if fold_file.exists():
    saved_variants = np.load(fold_file)
    in_sample_scores = saved_variants["in_sample_scores"]
    five_fold_scores = saved_variants["five_fold_scores"]
    print(f"Loaded the saved scores from {fold_file.name}")
else:
    full_text_model = make_text_model()
    full_text_model.fit(train_texts, train_labels)
    in_sample_scores = full_text_model.decision_function(train_texts)
    five_fold_scores = None

print(f"Scores without folds: {in_sample_scores.shape}")
'''))

cells.append(markdown("""
Next, the **5-fold** out-of-fold scores. The 3-fold scores (`train_scores`) were already computed in
section 3, so only the five new SVM fits run here.
"""))

cells.append(code('''
if five_fold_scores is None:
    five_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    five_fold_scores = cross_val_predict(make_text_model(), train_texts, train_labels,
                                         cv=five_folds, method="decision_function", n_jobs=5)
    np.savez(fold_file, in_sample_scores=in_sample_scores, five_fold_scores=five_fold_scores)

print(f"Scores with five folds: {five_fold_scores.shape}")
print(f"Minutes so far: {(time.perf_counter() - start) / 60:.1f}")
'''))

cells.append(markdown("""
Now we train the same trees on each version and score them on the validation songs. The first
column shows how often the SVM scores the trees learn from point to the right genre (macro F1 on the
training songs). Scores that look much better there than on new songs teach the trees to trust the
SVM too much.
"""))

cells.append(code('''
def train_trees_on(scores):
    inputs = make_inputs(scores, train_layout)
    weights = genre_weights(train_labels, scores)
    fold_trees = make_trees(tree_settings)
    fold_trees.fit(inputs, train_labels, sample_weight=weights)
    return fold_trees.predict(validation_inputs)


score_versions = {
    "no folds": in_sample_scores,
    "3 folds (final model)": train_scores,
    "5 folds": five_fold_scores,
}
svm_fits = {"no folds": 1, "3 folds (final model)": 3, "5 folds": 5}

fold_rows = []
fold_predictions = {}
for name, scores in score_versions.items():
    guesses = np.array(GENRES)[scores.argmax(axis=1)]
    predictions = train_trees_on(scores)
    fold_predictions[name] = predictions
    row = describe(name, validation_labels, predictions)
    row["SVM macro F1 on its training scores"] = f1_score(train_labels, guesses,
                                                          average="macro")
    row["SVM fits"] = svm_fits[name]
    fold_rows.append(row)
    print(f"{name}: validation macro F1 {row['macro F1']:.4f}")

fold_table = pd.DataFrame(fold_rows)
first_columns = ["model", "SVM macro F1 on its training scores", "SVM fits", "macro F1"]
other_columns = []
for column in fold_table.columns:
    if column not in first_columns:
        other_columns.append(column)
fold_table = fold_table[first_columns + other_columns]
fold_table.round(4).to_csv(RESULTS_FOLDER / "f_folds.csv", index=False, encoding="utf-8")
fold_table.round(4)
'''))

cells.append(markdown("""
As in benchmark C, a paired bootstrap tells us whether the differences to the 3-fold model are
larger than the luck of the validation set.
"""))

cells.append(code('''
def paired_gain(labels, base_predictions, other_predictions, rounds):
    random_generator = np.random.default_rng(SEED)
    labels = np.asarray(labels)
    gains = []
    for round_number in range(rounds):
        drawn = random_generator.integers(0, len(labels), size=len(labels))
        base = f1_score(labels[drawn], base_predictions[drawn], average="macro")
        other = f1_score(labels[drawn], other_predictions[drawn], average="macro")
        gains.append(other - base)
    return np.array(gains)


base_predictions = np.asarray(fold_predictions["3 folds (final model)"])
gain_rows = []
for name in ["no folds", "5 folds"]:
    gains = paired_gain(validation_labels, base_predictions,
                        np.asarray(fold_predictions[name]), BOOTSTRAP_ROUNDS)
    gain_rows.append({
        "compared with 3 folds": name,
        "mean change": gains.mean(),
        "2.5%": np.quantile(gains, 0.025),
        "97.5%": np.quantile(gains, 0.975),
        "rounds better than 3 folds": (gains > 0).mean(),
    })

gain_table = pd.DataFrame(gain_rows)
gain_table.round(4).to_csv(RESULTS_FOLDER / "f_folds_bootstrap.csv", index=False,
                           encoding="utf-8")
gain_table.round(4)
'''))

cells.append(code('''
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 3.8))

left.barh(fold_table["model"], fold_table["SVM macro F1 on its training scores"],
          color="#9babc7", label="SVM on the scores the trees learn from")
left.barh(fold_table["model"], fold_table["macro F1"], height=0.4, color="#4166c4",
          label="final model on the validation songs")
left.invert_yaxis()
left.set_xlim(0, 1)
left.set_xlabel("Macro F1")
left.set_title("Training scores against validation result")
left.legend(loc="lower right")

right.bar(fold_table["model"], fold_table["macro F1"], color="#4166c4")
lowest = fold_table["macro F1"].min()
right.set_ylim(lowest - 0.01, fold_table["macro F1"].max() + 0.005)
right.set_ylabel("Validation macro F1")
right.set_title("Final model with each way of making the scores")
plt.tight_layout()
plt.show()
'''))

cells.append(markdown(h2(10, "Summary", "summary") + """

All results are on the 26,937 validation songs unless stated otherwise. The tables are saved in
`data/benchmark_tests/` (one CSV per benchmark).

| Benchmark | Result | What it means |
|---|---|---|
| A. Guessing | best guess 0.167 macro F1; SVM 0.583; final model **0.611** | the lyrics carry a strong genre signal, far above chance |
| B. Second model | boosted trees **0.611** > random forest 0.598 > logistic regression 0.593 > no second model 0.583 | the boosted trees are the best second model, and the best on the hardest genres (country, R&B) |
| C. Bootstrap | gain of the final model over the SVM **+0.027**, 95% interval [+0.021, +0.033]; the final model wins in 100% of 1,000 redraws | the gain of the second stage is real, not luck of this validation set |
| D. Near-duplicate lyrics | 640 of 134,683 songs share a fingerprint; SVM 0.5865 with ordinary folds and 0.5856 with copies kept together | near-identical lyrics do not inflate the scores (the 0.001 difference is smaller than the fold variation) |
| E. Logistic regression, tuned | C = 3: 0.578, C = 10: 0.577, C = 30: 0.570, each fit 31-44 minutes; linear SVM **0.583** in under two minutes | even with more iterations and three values of C, logistic regression stays below the SVM |
| F. No folds, 3 folds or 5 folds | no folds 0.589 (the SVM scores its own training songs at 0.776); **3 folds 0.611**; 5 folds 0.607. Against 3 folds: no folds -0.021 [-0.027, -0.015], 5 folds -0.003 [-0.007, +0.000] | out-of-fold scores are essential, and 3 folds are enough: 5 folds cost two more SVM fits and gain nothing |

Together with `genre_search/classifier_benchmark.py`, these results support each part of the final
model: the linear SVM as the first model (E), boosted trees as the second model (B), a real gain from
the second stage (C), a score that does not come from repeated songs (D), and three out-of-fold folds for the scores the trees learn from (F). Benchmark D groups
songs by their lyrics only. A test that keeps whole artists apart is not possible here, because the
project uses no column other than the lyrics.
"""))

cells.append(code('''
print(f"Total minutes: {(time.perf_counter() - start) / 60:.1f}")
'''))

notebook = nbformat.v4.new_notebook()
notebook.cells = cells
notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                   "language": "python"}
nbformat.write(notebook, NOTEBOOK_FILE)
print(f"Wrote {NOTEBOOK_FILE}")

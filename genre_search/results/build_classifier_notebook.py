import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []


def markdown(text):
    cells.append(new_markdown_cell(text.strip()))


def code(text):
    cells.append(new_code_cell(text.strip()))


def h2(number, title, anchor):
    return f'<h2 style="color: #4166c4; font-weight: 400;">{number}. {title} <a id="{anchor}"></a></h2>'


def h3(number, title, anchor):
    return f'<h3 style="color: #597edb; font-weight: 400;">{number} {title} <a id="{anchor}"></a></h3>'


markdown("""
<h1 style="color: #4166c4; font-weight: 700;">Final Genre Classifier</h1>

## Table of Contents

- [1. Abstract](#abstract)
- [2. Introduction](#introduction)
- [3. Data](#data)
- [4. Cleaning the lyrics](#cleaning)
- [5. Model architecture](#architecture)
- [6. Character n-grams](#ngrams)
- [7. Layout numbers](#layout)
- [8. Linear SVM and out-of-fold scores](#svm)
- [9. Hyperparameter search](#search)
  - [9.1 What the earlier searches already decided](#earlier-searches)
  - [9.2 Grid search of the trees](#grid)
  - [9.3 Loading the chosen settings](#load-settings)
- [10. Boosted trees](#trees)
- [11. Learning and validation curves](#curves)
- [12. Evaluation on the validation songs](#evaluation)
- [13. What the model learned](#learned)
- [14. Final model and submission](#submission)
- [15. Conclusion](#conclusion)
- [References](#references)
""")

markdown(h2(1, "Abstract", "abstract") + """

We predict the genre of a song (country, misc, pop, rap, R&B or rock) from its lyrics alone. Pop has sixteen
times more songs than country, so the metric is the **macro F1**, which gives each genre the same weight.

The final model is a two-step stack. A linear SVM reads the **character n-grams** of the lyrics and gives each
song six genre scores; boosted decision trees read those scores together with eight **layout numbers** (line
length, punctuation, repetition, section headers) and choose the genre. It scored **0.6332 on Kaggle** and trains
on a CPU in minutes.

It is the end point of a sequence of models that started with a word TF-IDF and a linear SVM at about 0.55 macro
F1. Each step below kept the change that clearly helped and dropped the rest. The last searches, over cleaning,
TF-IDF settings, tree settings and extra models, all moved the score by less than the noise: the model has
reached the ceiling of this approach, so this notebook only re-checks the last open choice, the settings of the
trees.
""")

markdown(h2(2, "Introduction", "introduction") + """

**Where we started.** Our first classifier was a word TF-IDF with a linear SVM, the bag-of-words approach of
classes TM03 and TM08. It scored about 0.55 macro F1: rap and misc were easy, but country, R&B and rock were
mostly called pop.

**How the model evolved.**

| Step | Change | Macro F1 (cross-validation) | Kaggle |
|---|---|---|---|
| 1 | word TF-IDF + linear SVM | about 0.55 | |
| 2 | add layout numbers and boosted trees as a second step | 0.613 | 0.62 |
| 3 | a bigger stack: two text views, 56 layout numbers, genre offsets | 0.625 | 0.6348 |
| 4 | back to one view, reading **characters instead of words** | 0.623 | 0.6365 |
| 5 | vote of the character model with the word model | 0.627 | 0.6416 |
| 6 | simplify: one model, 8 layout numbers instead of 16 | 0.619 | 0.6332 |
| 7 | remove artist names and production credits (this notebook) | section 12 | |

The two decisive steps were the second step with layout numbers (step 2) and reading characters (step 4): the
character view alone beat the word view by 0.045 macro F1, and with one view it matched the bigger stack of step 3.

**Lesson learned: the highest score is not the best model.** The vote of step 5 was the best Kaggle score, but it
doubles the model. Other additions, such as NB-SVM, pairwise genre specialists, one-vs-one classifiers, nearest
neighbours and topic features, added nothing measurable. Each extra model made the searches slower and the
architecture harder to reason about, so we went the other way: one model, and only half of its layout numbers,
accepting 0.6332 instead of 0.6365 for a model we can explain step by step.

**We hit the ceiling.** After step 4, every search we ran moved the score by less than about 0.003: twelve
cleaning steps, a grid of TF-IDF settings and C values, thirty settings of the trees, extra feature groups and
extra models. About a quarter of the songs were wrong for every model we tried, characters or words: most of them
country, rock and R&B songs whose lyrics read like pop. Lyrics alone do not carry the instruments, production or
voice that separate those genres, so further tuning of this approach has little left to find.

**Cleaning.** Testing every combination of the twelve cleaning steps of our preprocessing pipeline would take
4,096 runs, about 1,000 hours on our machine. In an overnight search we tested each step on its own instead.
Steps that erase how a song is typed (punctuation, lowercase, section headers) lowered the score, and the others
made no measurable difference. We keep only two steps, and not for the score: **removing the artist names and
the production credits** from the lyrics. The project does not allow the artist column, so letting the model read
the same names inside the lyrics would break that rule. Both steps cost a little on their own (the SVM lost 0.0014
and 0.0001), and we accept that: maximising the score at all costs is not the goal of this project.

**How to run.** *Run All* once. The grid search cell (section 9.2) saves the best tree settings; after the first
run it can be commented out, and section 9.3 loads the saved settings. A full run takes about 35 to 40 minutes on
a CPU, most of it building the TF-IDF matrix and training the SVMs.
""")

code("""
from pathlib import Path
import json
import re
import sys
import time

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, LearningCurveDisplay, StratifiedKFold
from sklearn.model_selection import ValidationCurveDisplay, cross_val_predict
from sklearn.svm import LinearSVC
from wordcloud import WordCloud

start = time.perf_counter()

PROJECT_FOLDER = Path.cwd()
if not (PROJECT_FOLDER / "data").exists():
    PROJECT_FOLDER = PROJECT_FOLDER.parent
sys.path.insert(0, str(PROJECT_FOLDER))

from preprocessing_pipeline import PreprocessingPipeline
from tools.text_quality import normalize_lyrics

DATA_FOLDER = PROJECT_FOLDER / "data" / "processed"
RESULTS_FOLDER = PROJECT_FOLDER / "data" / "final_classifier"
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

SEED = 42
JOBS = 3
MAX_TREES = 500
GENRES = ["country", "misc", "pop", "rap", "rb", "rock"]
print(f"Project folder: {PROJECT_FOLDER}")
""")

markdown(h2(3, "Data", "data") + """

We start from the files written by `2_preprocessing.ipynb`: the training songs, the validation songs (a
stratified 80/20 split of the labelled songs, `random_state=42`) and the Kaggle test songs. The preprocessing
notebook already corrected artist names and years, removed duplicated lyrics and lyrics shared with the test set,
and normalized the unicode of the training and validation lyrics (consistent quotes, dashes and spaces). We only
use the `lyrics` column.

Two notes on comparability. The split is by song, so the same artist can appear in training and validation, as in
the Kaggle test set. And the earlier searches in `genre_search/` used the raw `train.csv` with five folds, so their scores
are close to, but not exactly comparable with, the validation scores of this notebook.
""")

code("""
labelled_columns = ["id", "lyrics", "tag"]
train = pd.read_csv(DATA_FOLDER / "clean_train.csv", usecols=labelled_columns, encoding="utf-8")
validation = pd.read_csv(DATA_FOLDER / "clean_val.csv", usecols=labelled_columns, encoding="utf-8")
test = pd.read_csv(DATA_FOLDER / "clean_test.csv", usecols=["id", "lyrics"], encoding="utf-8")

for table in [train, validation, test]:
    table["lyrics"] = table["lyrics"].fillna("")

print(f"Training songs:   {len(train):,}")
print(f"Validation songs: {len(validation):,}")
print(f"Test songs:       {len(test):,}")

genre_counts = pd.DataFrame({
    "training songs": train["tag"].value_counts(),
    "validation songs": validation["tag"].value_counts(),
})
genre_counts["share"] = (genre_counts["training songs"] / len(train)).round(3)
genre_counts
""")

code("""
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(genre_counts.index, genre_counts["training songs"], color="#4166c4")
ax.set_title("Songs per genre in the training set")
ax.set_xlabel("Genre")
ax.set_ylabel("Songs")
plt.show()
""")

markdown("""
Pop and rap are seven songs in ten, while country, misc and R&B are each under five percent. A model that
predicts pop for every song would reach 41% accuracy but a macro F1 near 0.10, which is why every decision below
is judged with macro F1.
""")

markdown(h2(4, "Cleaning the lyrics", "cleaning") + """

The preprocessing notebook normalized the unicode of the training and validation lyrics, but its saved test file
still holds the original lyrics. We apply the same `normalize_lyrics` function to the test lyrics, so that all
three sets go through the same steps and the model never sees two different kinds of text. On its own, unicode
normalization did not change the score of the full model in our search (it lowered the SVM alone by 0.003), so we
keep it for consistency with the rest of the project.

Then we run the project's `PreprocessingPipeline` with exactly two steps switched on: removing **performer
names** from section headers (`[Verse 1: Drake]` becomes `[Verse 1]`) and removing **production credits**
(`[Produced by ...]`). Every other step stays off, so punctuation, capital letters and section headers remain:
they carry how a song is typed, which is part of the genre signal.
""")

code("""
test["lyrics"] = test["lyrics"].map(normalize_lyrics)

cleaner = PreprocessingPipeline(
    normalize_unicode=False,
    remove_performer_names=True,
    remove_production_credits=True,
    remove_unknown_markers=False,
    remove_unbracketed_headers=False,
    remove_snippet_notice=False,
    lowercase=False,
    n_jobs=1,
)


def clean_songs(songs):
    cleaned = []
    for song in songs:
        cleaned.append(cleaner.clean_text(song))
    return cleaned


train["clean lyrics"] = clean_songs(train["lyrics"])
validation["clean lyrics"] = clean_songs(validation["lyrics"])
test["clean lyrics"] = clean_songs(test["lyrics"])

changed = train["lyrics"] != train["clean lyrics"]
print(f"Training songs changed by the cleaning: {changed.sum():,} ({changed.mean():.1%})")

has_credit = train["lyrics"].str.contains("Produced by")
has_performer = train["lyrics"].str.contains(r"\\[\\w+[^\\]]*: ")
example = train[has_credit & has_performer]
example_song = example.iloc[0]
print("Before:", example_song["lyrics"][:250])
print()
print("After: ", example_song["clean lyrics"][:250])
""")

markdown(h2(5, "Model architecture", "architecture") + """

```mermaid
flowchart LR
    A["Lyrics from the preprocessing notebook"] --> B["Remove artist names<br/>and production credits"]
    B --> C["Character 2-5 n-grams<br/>TF-IDF, sublinear"]
    B --> D["8 layout numbers"]
    C --> E["Linear SVM, one-vs-rest<br/>C = 0.1, balanced classes"]
    E -->|"6 out-of-fold genre scores"| F["Boosted decision trees<br/>inverse-F1 genre weights"]
    D --> F
    F --> G["Genre"]
```

| Step | What it does | What we gain |
|---|---|---|
| Cleaning | removes artist names and production credits | the model cannot use the artist, as the project requires |
| Character n-grams | turns each song into counts of short runs of characters | spelling, slang, punctuation and line-break habits that a word list loses: 0.045 more macro F1 than words for the SVM alone |
| Linear SVM | one weighted sum of n-grams per genre | a fast, strong text model that gives six genre scores |
| Layout numbers | measure the shape of the song | evidence the n-grams do not see well, such as prose-like transcripts (misc) and long dense lines (rap) |
| Boosted trees | combine the six scores and the layout numbers | they learn how to read the six scores together; this step adds about 0.03 macro F1 over the SVM alone |

This is a **stacked** model: the output of the first model (the SVM) is the input of the second (the trees).
Wolpert (1992) called this stacked generalization.
""")

markdown(h2(6, "Character n-grams", "ngrams") + """

A `TfidfVectorizer` with `analyzer="char"` cuts the text into every run of 2 to 5 characters, also across spaces
and line breaks, so `"I'm home!"` gives `I'`, `'m`, `m `, ` h`, `ho` and so on. We keep the 1.5 million most
frequent n-grams that appear in at least 5 songs and in at most 90% of them, and we keep capital letters
(`lowercase=False`).

TF-IDF gives each n-gram a weight: how often it appears in the song times how rare it is across songs. With
**sublinear TF** the count c becomes 1 + log(c), so a chorus repeated eight times does not dominate the song;
switching it off cost 0.008 macro F1 in our search.

The vocabulary and the IDF weights do not use the genres, so we learn them once on all labelled lyrics (training
and validation) and reuse the same matrix everywhere. Only the SVM and the trees see the genres. This follows
Hastie et al. (2009, section 7.10.2): unsupervised steps may come before the data is split.

Running the next cell builds the matrix, the slowest step of the notebook (about 8 to 10 minutes).
""")

code("""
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
print("First n-grams of an example:", vectorizer.build_analyzer()("I'm home!")[:10])

labelled_lyrics = list(train["clean lyrics"]) + list(validation["clean lyrics"])
labelled_matrix = vectorizer.fit_transform(labelled_lyrics)
test_matrix = vectorizer.transform(test["clean lyrics"])

number_of_train_songs = len(train)
train_matrix = labelled_matrix[:number_of_train_songs]
validation_matrix = labelled_matrix[number_of_train_songs:]
print(f"Matrix: {labelled_matrix.shape[0]:,} songs x {labelled_matrix.shape[1]:,} n-grams")
print(f"Minutes so far: {(time.perf_counter() - start) / 60:.1f}")
""")

markdown(h2(7, "Layout numbers", "layout") + """

The n-gram counts lose the shape of the song. We add eight layout numbers, the ones the trees used most among
sixteen we measured (ranked by permutation importance: how much macro F1 drops when one number is shuffled).
Keeping 8 instead of 16 cost 0.003 macro F1 and makes the model simpler to explain; keeping only 4 would have
cost another 0.006.
""")

code("""
def song_layout(text):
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
    rows = []
    for song in songs:
        rows.append(song_layout(song))
    return pd.DataFrame(rows)


train_layout = layout_table(train["clean lyrics"])
validation_layout = layout_table(validation["clean lyrics"])
test_layout = layout_table(test["clean lyrics"])

layout_by_genre = train_layout.groupby(train["tag"].to_numpy()).mean()
layout_by_genre.round(3)
""")

markdown("""
Misc stands out in almost every column: its texts are poems and transcripts, long and punctuated like prose. Rap
has the longest lines and the most verse headers, and pop and R&B repeat lines most often. These contrasts are
what the trees add to the n-gram scores.
""")

markdown(h2(8, "Linear SVM and out-of-fold scores", "svm") + """

A **linear support vector machine** learns one weight per n-gram and draws a boundary between two classes.
`LinearSVC` handles six genres with **one-vs-rest**: six binary SVMs, each separating one genre from all the
others, so every song gets six scores. One-vs-one and output-code schemes scored lower in our tests, in line with
Rifkin and Klautau (2004).

- **C = 0.1** sets how hard the SVM tries to fit the training songs. A large C lets it memorise rare n-grams of
  single artists; a small C keeps the weights small. With a million n-grams and about 108,000 songs, a small C
  works best: it beat 0.05 and 0.2 in every setting of our grid search.
- **`class_weight="balanced"`** gives the rare genres more weight in each one-vs-rest problem, where the "rest"
  side is always much larger.

**Out-of-fold scores.** The trees must learn from scores like the ones the SVM gives to songs it has never seen.
If the SVM scored its own training songs, the scores would be too confident and the trees would trust them too
much. So we split the training songs into three stratified parts and score each part with an SVM trained on the
other two (`cross_val_predict`). Then we train one more SVM on all training songs to score the validation songs.
""")

code("""
def out_of_fold_scores(matrix, labels):
    svm = LinearSVC(C=0.1, class_weight="balanced")
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    return cross_val_predict(svm, matrix, labels, cv=folds, method="decision_function", n_jobs=JOBS)


def make_inputs(scores, layout):
    inputs = pd.DataFrame(scores, columns=[f"svm {genre}" for genre in GENRES])
    for column in layout.columns:
        inputs[column] = layout[column].to_numpy()
    return inputs


def genre_weights(labels, scores):
    guesses = np.array(GENRES)[scores.argmax(axis=1)]
    genre_f1 = f1_score(labels, guesses, labels=GENRES, average=None)
    weight_per_genre = {}
    for genre, score in zip(GENRES, genre_f1):
        weight_per_genre[genre] = 1 / max(score, 0.1)
    return labels.map(weight_per_genre).to_numpy()


train_labels = train["tag"]
validation_labels = validation["tag"]

train_scores = out_of_fold_scores(train_matrix, train_labels)
svm = LinearSVC(C=0.1, class_weight="balanced")
svm.fit(train_matrix, train_labels)
validation_scores = svm.decision_function(validation_matrix)

train_inputs = make_inputs(train_scores, train_layout)
validation_inputs = make_inputs(validation_scores, validation_layout)
train_weights = genre_weights(train_labels, train_scores)

svm_only = svm.predict(validation_matrix)
svm_only_macro = f1_score(validation_labels, svm_only, average="macro")
print(f"SVM alone, validation macro F1: {svm_only_macro:.4f}")
print("Weight of each genre for the trees:")
for genre in GENRES:
    genre_rows = (train_labels == genre).to_numpy()
    print(f"  {genre}: {train_weights[genre_rows][0]:.2f}")
print(f"Minutes so far: {(time.perf_counter() - start) / 60:.1f}")
""")

markdown("""
The genre weights come from the SVM's own out-of-fold F1: each training song counts 1 / F1 of its genre, so
genres the SVM finds hard (R&B, country) count more when the trees learn. In our searches this rule beat equal
weights by 0.03 and scikit-learn's balanced weights by 0.05 macro F1.
""")

markdown(h2(9, "Hyperparameter search", "search") + """

The search in this notebook is small on purpose. Almost every setting was already decided by earlier searches,
which are saved in `genre_search/` and shown without retraining in `genre_search/search_results.ipynb`.
""")

markdown(h3("9.1", "What the earlier searches already decided", "earlier-searches") + """

| Search | What was tried | Runs | Best gain | Decision |
|---|---|---|---|---|
| Text view | words and phrases, within-word characters, characters | 4 | characters, +0.045 for the SVM | characters |
| Cleaning, one step at a time | 12 steps of the preprocessing pipeline, plus one combination | 14 | none survived on Kaggle | raw text, plus the two integrity steps |
| TF-IDF grid | n-gram range (1-5, 2-5, 2-6, 3-6) x sublinear TF x C (0.05, 0.1, 0.2) | 24 | +0.0004 | 2-5, sublinear, C = 0.1 |
| Second step, random search | tree settings, weights, layout, project features | 30 | +0.0004 | inverse-F1 weights, layout numbers |
| Simplification | 16, 8, 4, 2 or 0 layout numbers; default trees | 7 | — | 8 layout numbers |
| Extra models | vote with a word model, NB-SVM, specialists, one-vs-one, neighbours, topics | many | vote: Kaggle +0.005 | rejected: more complexity than gain |

Differences smaller than about 0.0015 macro F1 are noise in our setup: we measured that the trees alone move the
score by that much when nothing else changes.
""")

markdown(h3("9.2", "Grid search of the trees", "grid") + """

With everything before them fixed, only the trees are left. **Boosted trees** (`HistGradientBoostingClassifier`,
part of scikit-learn) add small decision trees one after another, each one correcting the errors of the trees
before it. Four settings control them:

- **learning rate**: how much of each new tree's correction is added; smaller steps need more trees but are
  steadier.
- **max leaf nodes**: how large each tree may grow.
- **L2 regularization**: shrinks the correction of each leaf, most strongly in leaves with few songs.
- **min samples leaf**: the smallest number of songs a leaf may hold.

The number of trees is not searched: with **early stopping**, 10% of the training songs are held back and the
trees stop being added when the loss on them stops improving, up to 500 trees.

`GridSearchCV` tries every combination (3 x 2 x 2 x 3 = 36) with 5-fold stratified cross-validation on the
training songs' SVM scores and layout numbers, about 5 minutes. Running this cell saves the best settings to
`data/final_classifier/best_tree_settings.json`; after the first run it can be commented out.
""")

code("""
tree_grid = {
    "learning_rate": [0.05, 0.08, 0.1],
    "max_leaf_nodes": [15, 31],
    "l2_regularization": [0, 1],
    "min_samples_leaf": [20, 50, 100],
}
search = GridSearchCV(
    HistGradientBoostingClassifier(max_iter=MAX_TREES, early_stopping=True, random_state=SEED),
    tree_grid,
    scoring="f1_macro",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
    n_jobs=5,
)
search.fit(train_inputs, train_labels, sample_weight=train_weights)

with open(RESULTS_FOLDER / "best_tree_settings.json", "w", encoding="utf-8") as file:
    json.dump(search.best_params_, file, indent=2)

grid_columns = ["param_learning_rate", "param_max_leaf_nodes", "param_l2_regularization",
                "param_min_samples_leaf", "mean_test_score", "std_test_score", "rank_test_score"]
grid_results = pd.DataFrame(search.cv_results_)[grid_columns]
grid_results.to_csv(RESULTS_FOLDER / "tree_grid_results.csv", index=False)
print("Best settings:", search.best_params_)
print(f"Best cross-validated macro F1: {search.best_score_:.4f}")
""")

markdown(h3("9.3", "Loading the chosen settings", "load-settings") + """

This cell reads the settings saved by the grid search, so the rest of the notebook runs the same way whether the
search cell was run or commented out.
""")

code("""
with open(RESULTS_FOLDER / "best_tree_settings.json", encoding="utf-8") as file:
    best_trees = json.load(file)
grid_results = pd.read_csv(RESULTS_FOLDER / "tree_grid_results.csv")
print("Tree settings used from here on:", best_trees)

grid_results = grid_results.sort_values("rank_test_score")
display(grid_results.head(8).round(4))

best_per_cell = grid_results.pivot_table(
    index="param_learning_rate",
    columns="param_max_leaf_nodes",
    values="mean_test_score",
    aggfunc="max",
)
fig, ax = plt.subplots(figsize=(5, 3.5))
image = ax.imshow(best_per_cell.to_numpy(), cmap="Blues", aspect="auto")
ax.set_xticks(range(len(best_per_cell.columns)))
ax.set_xticklabels(best_per_cell.columns)
ax.set_yticks(range(len(best_per_cell.index)))
ax.set_yticklabels(best_per_cell.index)
for row in range(best_per_cell.shape[0]):
    for column in range(best_per_cell.shape[1]):
        ax.text(column, row, f"{best_per_cell.iloc[row, column]:.4f}", ha="center", va="center")
ax.set_xlabel("Max leaf nodes")
ax.set_ylabel("Learning rate")
ax.set_title("Best macro F1 per learning rate and tree size")
fig.colorbar(image)
plt.show()

spread = grid_results["mean_test_score"].max() - grid_results["mean_test_score"].min()
print(f"Spread between the best and the worst of the 36 settings: {spread:.4f}")
""")

markdown("""
The whole grid sits within a few thousandths of macro F1. In an earlier run of the same grid, the best setting
looked 0.002 better than our previous trees, but averaged over three random seeds the lead shrank to 0.0005:
the trees are at a flat optimum, and the exact choice matters little.
""")

markdown(h2(10, "Boosted trees", "trees") + """

We now train the trees with the chosen settings on all training songs and look at their **loss**. The trees
minimise the **log loss**, which punishes confident wrong answers: the loss is the average of minus the logarithm
of the probability given to the true genre. The training loss keeps falling as trees are added; the loss on the
10% held back for early stopping flattens, and training stops there. Macro F1 stays our evaluation metric; the
loss only shows how the trees were trained and when they stopped.
""")

code("""
def make_trees(settings):
    return HistGradientBoostingClassifier(
        learning_rate=settings["learning_rate"],
        max_leaf_nodes=settings["max_leaf_nodes"],
        l2_regularization=settings["l2_regularization"],
        min_samples_leaf=settings["min_samples_leaf"],
        max_iter=MAX_TREES,
        early_stopping=True,
        random_state=SEED,
    )


trees = make_trees(best_trees)
trees.fit(train_inputs, train_labels, sample_weight=train_weights)
print(f"Trees added before early stopping: {trees.n_iter_}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(-trees.train_score_, label="training songs")
ax.plot(-trees.validation_score_, label="10% held back for early stopping")
ax.axvline(trees.n_iter_, color="grey", linestyle="--", label="stop")
ax.set_xlabel("Number of trees")
ax.set_ylabel("Log loss")
ax.set_title("Loss of the boosted trees")
ax.legend()
plt.show()
""")

markdown(h2(11, "Learning and validation curves", "curves") + """

A **learning curve** trains the trees on growing parts of the training songs (10% to 100%) and scores each with
5-fold cross-validation. If the training and cross-validation scores are far apart and still converging, more
songs would help; if they have met, the model is limited by its inputs rather than by the amount of data.

A **validation curve** changes one setting at a time and shows the training and cross-validation scores for each
value. Here we vary the learning rate around the chosen value, to see whether the grid's choice sits on a peak or
on a plateau. Both curves train only the trees, on the SVM scores and layout numbers, so they take a few minutes.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

LearningCurveDisplay.from_estimator(
    make_trees(best_trees),
    train_inputs,
    train_labels,
    train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
    scoring="f1_macro",
    n_jobs=5,
    fit_params={"sample_weight": train_weights},
    score_name="Macro F1",
    ax=axes[0],
)
axes[0].set_title("Learning curve of the trees")

ValidationCurveDisplay.from_estimator(
    make_trees(best_trees),
    train_inputs,
    train_labels,
    param_name="learning_rate",
    param_range=[0.02, 0.05, 0.08, 0.1, 0.2, 0.3],
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
    scoring="f1_macro",
    n_jobs=5,
    fit_params={"sample_weight": train_weights},
    score_name="Macro F1",
    ax=axes[1],
)
axes[1].set_title("Validation curve: learning rate")
plt.show()
print(f"Minutes so far: {(time.perf_counter() - start) / 60:.1f}")
""")

markdown(h2(12, "Evaluation on the validation songs", "evaluation") + """

The validation songs were never used to train the SVM or the trees. We compare the SVM alone with the full
model, genre by genre, and look at where the mistakes go.
""")

code("""
predicted = trees.predict(validation_inputs)

svm_macro = f1_score(validation_labels, svm_only, average="macro")
final_macro = f1_score(validation_labels, predicted, average="macro")
print(f"SVM alone:              macro F1 {svm_macro:.4f}")
print(f"SVM + layout + trees:   macro F1 {final_macro:.4f}")
print(f"Accuracy of the final model: {accuracy_score(validation_labels, predicted):.4f}")

genre_table = pd.DataFrame({
    "songs": validation_labels.value_counts().reindex(GENRES),
    "SVM F1": f1_score(validation_labels, svm_only, labels=GENRES, average=None),
    "final F1": f1_score(validation_labels, predicted, labels=GENRES, average=None),
}, index=GENRES)
genre_table["change"] = genre_table["final F1"] - genre_table["SVM F1"]
genre_table.round(3)
""")

code("""
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
positions = np.arange(len(GENRES))
left.barh(positions + 0.2, genre_table["SVM F1"], height=0.4, color="#9babc7",
          label="SVM alone")
left.barh(positions - 0.2, genre_table["final F1"], height=0.4, color="#4166c4",
          label="final model")
left.set_yticks(positions)
left.set_yticklabels(GENRES)
left.invert_yaxis()
left.set_xlim(0, 1)
left.set_xlabel("F1")
left.set_title("F1 per genre")
left.legend(loc="lower right")

ConfusionMatrixDisplay.from_predictions(
    validation_labels, predicted, labels=GENRES, normalize="true", values_format=".0%",
    cmap="Blues", colorbar=False, ax=right,
)
right.set_title("Normalized confusion matrix (rows sum to 100%)")
plt.show()
""")

markdown("""
Read the confusion matrix across each row: the diagonal is the share of each genre that was recognised. Most
mistakes go to pop, the largest genre: country, rock and R&B share much of its vocabulary and themes, and lyrics
cannot show instruments, production or voice.

The same mistakes can be drawn as a network, as in the co-occurrence networks of class TM04: each genre is a
node and the width of a line shows how many validation songs were confused between two genres, in either
direction.
""")

code("""
confusions = confusion_matrix(validation_labels, predicted, labels=GENRES)
graph = nx.Graph()
for index, genre in enumerate(GENRES):
    graph.add_node(genre, songs=confusions[index].sum())
for first in range(len(GENRES)):
    for second in range(first + 1, len(GENRES)):
        mistakes = confusions[first, second] + confusions[second, first]
        if mistakes > 0:
            graph.add_edge(GENRES[first], GENRES[second], weight=mistakes)

layout_positions = nx.circular_layout(graph)
node_sizes = [graph.nodes[genre]["songs"] / 5 for genre in graph.nodes]
largest = max(nx.get_edge_attributes(graph, "weight").values())
edge_widths = [graph.edges[edge]["weight"] / largest * 12 for edge in graph.edges]

fig, ax = plt.subplots(figsize=(7, 6))
nx.draw_networkx_nodes(graph, layout_positions, node_size=node_sizes, node_color="#9babc7", ax=ax)
nx.draw_networkx_edges(graph, layout_positions, width=edge_widths, edge_color="#4166c4", ax=ax)
nx.draw_networkx_labels(graph, layout_positions, font_size=12, ax=ax)
mistake_labels = nx.get_edge_attributes(graph, "weight")
nx.draw_networkx_edge_labels(graph, layout_positions, edge_labels=mistake_labels, font_size=8,
                             ax=ax)
ax.set_title("Confusions between genres (validation songs)")
ax.axis("off")
plt.show()
""")

markdown(h2(13, "What the model learned", "learned") + """

The SVM keeps one weight per n-gram and genre. The n-grams with the largest weights show what each genre's
one-vs-rest SVM looks for; a space is shown as `' '` and a line break as `'\\n'`.
""")

code("""
ngram_names = vectorizer.get_feature_names_out()
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for index, genre in enumerate(GENRES):
    weights = svm.coef_[index]
    strongest = np.argsort(weights)[-10:]
    names = []
    for position in strongest:
        names.append(repr(ngram_names[position]))
    ax = axes.flat[index]
    ax.barh(names, weights[strongest], color="#4166c4")
    ax.set_title(genre)
    ax.set_xlabel("SVM weight")
plt.tight_layout()
plt.show()
""")

markdown("""
Finally, word clouds in the style of class TM04 show the words that weigh most in each genre's lyrics. They are
built with a separate word-level TF-IDF on a sample of 2,000 training songs per genre, with English stop words
removed, so they describe the data rather than the model's character n-grams.
""")

code("""
samples = []
for genre in GENRES:
    genre_songs = train[train["tag"] == genre]
    samples.append(genre_songs.sample(n=min(2000, len(genre_songs)), random_state=SEED))
sample = pd.concat(samples)

word_vectorizer = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\\b[a-zA-Z][a-zA-Z']+\\b",
                                  min_df=10, max_df=0.5)
word_matrix = word_vectorizer.fit_transform(sample["clean lyrics"])
words = word_vectorizer.get_feature_names_out()

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for index, genre in enumerate(GENRES):
    rows = (sample["tag"] == genre).to_numpy()
    mean_weights = np.asarray(word_matrix[rows].mean(axis=0)).ravel()
    strongest = np.argsort(mean_weights)[-100:]
    frequencies = {}
    for position in strongest:
        frequencies[words[position]] = mean_weights[position]
    cloud = WordCloud(width=500, height=350, background_color="white", colormap="Blues",
                      max_words=100, random_state=33).generate_from_frequencies(frequencies)
    ax = axes.flat[index]
    ax.imshow(cloud, interpolation="bilinear")
    ax.set_title(genre)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")

markdown(h2(14, "Final model and submission", "submission") + """

With the settings fixed and checked, we retrain the whole model on **all labelled songs** (training and
validation): new out-of-fold SVM scores, new genre weights, the trees with the chosen settings, and one SVM on all
songs to score the test lyrics. The predictions are written in the order of the sample submission.
""")

code("""
labelled_labels = pd.concat([train_labels, validation_labels]).reset_index(drop=True)
labelled_layout = pd.concat([train_layout, validation_layout]).reset_index(drop=True)

labelled_scores = out_of_fold_scores(labelled_matrix, labelled_labels)
labelled_inputs = make_inputs(labelled_scores, labelled_layout)
labelled_weights = genre_weights(labelled_labels, labelled_scores)

final_trees = make_trees(best_trees)
final_trees.fit(labelled_inputs, labelled_labels, sample_weight=labelled_weights)
final_svm = LinearSVC(C=0.1, class_weight="balanced")
final_svm.fit(labelled_matrix, labelled_labels)

test_inputs = make_inputs(final_svm.decision_function(test_matrix), test_layout)
submission = pd.DataFrame({"id": test["id"], "tag": final_trees.predict(test_inputs)})

sample_file = PROJECT_FOLDER / "data" / "sample_submission.csv"
if sample_file.exists():
    order = pd.read_csv(sample_file, usecols=["id"])
    submission = order.merge(submission, on="id", how="left")

submission.to_csv(RESULTS_FOLDER / "submission.csv", index=False, encoding="utf-8")
print(f"Saved {len(submission):,} predictions to {RESULTS_FOLDER / 'submission.csv'}")
print(submission["tag"].value_counts(normalize=True).round(3))
print(f"Total minutes: {(time.perf_counter() - start) / 60:.1f}")
""")

markdown(h2(15, "Conclusion", "conclusion") + """

- **Findings.** Character n-grams with a linear SVM, combined with eight layout numbers by boosted trees, took us
  from about 0.55 macro F1 with our first word TF-IDF to 0.6332 on Kaggle, with a model that trains on a CPU in
  minutes. The decisive choices were the second step with layout numbers, reading characters instead of words
  (+0.045 for the SVM) and the inverse-F1 genre weights.
- **The ceiling.** After those steps, cleaning, TF-IDF settings, tree settings, extra feature groups and extra
  models all moved the score by less than the noise, and the learning curve shows how much more data would help.
  The remaining mistakes are mostly country, rock and R&B songs called pop, which lyrics alone may not separate.
- **Lesson.** Maximising the score is not the only goal. The one gain that held on Kaggle, a vote with a word
  model (+0.005), doubles the model, so we left it out and chose the simplest architecture we can explain.
- **Limitations.** One label per song hides songs that mix genres; punctuation and headers partly reflect who
  transcribed a song, so a source that formats every song the same way could lower the score; the splits are by
  song, so the same artist can appear in training and validation.
""")

markdown("""
<h2 style="color: #4166c4; font-weight: 400;">References <a id="references"></a></h2>

- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241-259.
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*,
  29(5), 1189-1232.
- Rifkin, R., and Klautau, A. (2004). In defense of one-vs-all classification. *Journal of Machine Learning
  Research*, 5, 101-141.
- Hastie, T., Tibshirani, R., and Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.),
  section 7.10.2. Springer.
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*,
  12, 2825-2830.
""")

notebook = new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
notebook.metadata["language_info"] = {"name": "python"}
nbformat.write(notebook, "notebooks/4_classifier.ipynb")
print("written", len(cells), "cells")

# builds genre_search/search_results.ipynb from markdown and code cells
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []


def markdown(text):
    cells.append(new_markdown_cell(text.strip()))


def code(text):
    cells.append(new_code_cell(text.strip()))


markdown("""
# Genre search: what we tried and why we chose these settings

This notebook **trains nothing**. It reads the results that the search saved, so it runs in a few
seconds and every number can be checked without running the search again (that took a night on
the CPU).

**The model being tuned** (the simple model of `Notebooks/genre_phrases.ipynb`):
1. turn the lyrics into character n-gram TF-IDF,
2. a linear SVM gives every song six genre scores,
3. boosted trees read those six scores plus layout numbers and choose the genre (16 during this search, 8 in the
   final model, see `genre_search/results/FINDINGS.md` section 9).

**How every setting was judged**: 5-fold stratified cross-validation on all 134,967 training
songs, macro F1 (each genre counts one sixth). Two scores are kept for each trial:
- **SVM score**: the SVM alone. The same input always gives the same score.
- **Stack score**: the whole model, which is what goes to Kaggle.

**Where the results are**: `results/text_trials.csv` and `results/stacker_trials.csv` (one row
per trial), one JSON file per trial in `results/text/` and `results/stacker/`, and
`results/noise_check.json`. The search code is `text_search.py` and `stacker_search.py`.
""")

code("""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_FOLDER = Path("results")
NOISE = 0.0015   # the stack score moves this much even when nothing changes (section 1)

text_trials = pd.read_csv(RESULTS_FOLDER / "text_trials.csv")
stacker_trials = pd.read_csv(RESULTS_FOLDER / "stacker_trials.csv")
print(f"Text trials saved: {len(text_trials)}")
print(f"Stacker trials saved: {len(stacker_trials)}")
""")

markdown("""
## 1. How big must a difference be before we believe it?

One cleaning step ("repair Cyrillic e") turned out to change nothing: in the project's pipeline it
only runs when unicode fixing is also on. Its SVM gave the same answer as the raw lyrics for every
song, yet its stack score was different. That difference is pure noise from the trees, so we only
trust stack differences larger than about **0.0015**.
""")

code("""
with open(RESULTS_FOLDER / "noise_check.json", encoding="utf-8") as file:
    noise_check = json.load(file)

noise_table = pd.DataFrame(noise_check).T
noise_table
""")

markdown("""
## 2. Which cleaning steps help? (one step at a time)

Each trial switches on **one** step of the project's `PreprocessingPipeline` and keeps everything
else fixed (character 2-5 n-grams, C = 0.1). The change is measured against the raw lyrics.
""")

code("""
def find_row(trials, name):
    \"\"\"returns the row of one trial, found by its name.\"\"\"
    return trials[trials["trial"] == name].iloc[0]


def verdict(svm_change, stack_change):
    \"\"\"turns the two score changes into a short decision.\"\"\"
    if svm_change > 0 and stack_change > NOISE:
        return "helps: kept"
    if svm_change < -0.001:
        return "hurts: not used"
    return "no real effect: not used"


raw = find_row(text_trials, "baseline_C0.1")
rows = []
for name in text_trials["trial"]:
    if not name.startswith("single_"):
        continue
    trial = find_row(text_trials, name)
    step = name.replace("single_", "").replace("_C0.1", "")
    svm_change = trial["svm_macro_f1"] - raw["svm_macro_f1"]
    stack_change = trial["stack_macro_f1"] - raw["stack_macro_f1"]
    rows.append({"cleaning step": step,
                 "SVM": trial["svm_macro_f1"], "SVM change": round(svm_change, 4),
                 "stack": trial["stack_macro_f1"], "stack change": round(stack_change, 4),
                 "decision": verdict(svm_change, stack_change)})

cleaning_table = pd.DataFrame(rows).sort_values("stack change", ascending=False)
print(f"Raw lyrics: SVM {raw['svm_macro_f1']}, stack {raw['stack_macro_f1']}")
cleaning_table
""")

code("""
fig, ax = plt.subplots(figsize=(8, 4.5))
colors = []
for change in cleaning_table["stack change"]:
    if change > NOISE:
        colors.append("#2a7f62")
    elif change < -NOISE:
        colors.append("#b5473a")
    else:
        colors.append("#9aa5b1")
ax.barh(cleaning_table["cleaning step"], cleaning_table["stack change"], color=colors)
ax.axvspan(-NOISE, NOISE, color="#dddddd", alpha=0.6, label="noise band")
ax.invert_yaxis()
ax.set_xlabel("Change in stack macro F1 against the raw lyrics")
ax.set_title("One cleaning step at a time")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
""")

markdown("""
**What this means.** Only **removing repeated lines** helps: a chorus repeated eight times no longer
dominates the word counts, and the 16 layout numbers still measure how repetitive the song is.
Steps that erase *how a song is typed* hurt: removing punctuation, lowercasing, removing section
headers like `[Chorus]` and fixing unicode. Different genres are transcribed with different
habits, so the typing itself is a genre signal.

Because only one step helped, the random-combination stage (`ParameterSampler`) had nothing to
combine and ended without trials.
""")

markdown("""
## 3. Which TF-IDF settings and which C? (grid search)

On lyrics with repeated lines removed, `ParameterGrid` tried every combination of n-gram range
(1-5, 2-5, 2-6, 3-6), sublinear TF (on/off) and C (0.05, 0.1, 0.2): 24 SVMs.
""")

code("""
grid = text_trials[text_trials["trial"].str.startswith("grid_")].copy()
grid["n-grams"] = (grid["vectorizer.smallest_ngram"].astype(str) + "-"
                   + grid["vectorizer.largest_ngram"].astype(str))
grid["sublinear TF"] = grid["vectorizer.sublinear_tf"]

stack_grid = grid.pivot_table(index=["n-grams", "sublinear TF"], columns="C",
                              values="stack_macro_f1")
svm_grid = grid.pivot_table(index=["n-grams", "sublinear TF"], columns="C",
                            values="svm_macro_f1")
print("Stack score (the whole model):")
display(stack_grid)
print("SVM score (the SVM alone):")
display(svm_grid)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
tables = [stack_grid, svm_grid]
titles = ["Stack macro F1 (what goes to Kaggle)", "SVM macro F1 (the SVM alone)"]
for ax, table, title in zip(axes, tables, titles):
    image = ax.imshow(table.to_numpy(), cmap="Greens", aspect="auto")
    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels([f"C = {c}" for c in table.columns])
    labels = []
    for ngrams, sublinear in table.index:
        labels.append(f"{ngrams}, sublinear {sublinear}")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    # white text on the dark (high) cells, black text on the light ones
    middle = (table.to_numpy().min() + table.to_numpy().max()) / 2
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            value = table.iloc[row, column]
            text_color = "black"
            if value > middle:
                text_color = "white"
            ax.text(column, row, f"{value:.4f}", ha="center", va="center", fontsize=8,
                    color=text_color)
    ax.set_title(title)
plt.tight_layout()
plt.show()
""")

markdown("""
**Why we use these settings and not the others:**

- **Sublinear TF on.** Turning it off loses 0.007-0.008 in every row. Sublinear TF counts a
  repeated n-gram as 1 + log(count), so repetition is tamed, the same idea as removing repeated
  lines.
- **C = 0.1, not 0.2.** C = 0.2 gives the best SVM on its own (right table) but a worse stack (left
  table) in every row: a larger C makes the SVM scores more extreme, and the trees learn less from
  them. Each part of a stack must be tuned by the score of the whole model.
- **C = 0.1, not 0.05.** C = 0.05 is lower in both tables.
- **N-gram range 2-5.** 2-6, 1-5 and 2-5 are within the 0.0015 noise of each other, so we keep the
  one with the smallest vocabulary. 3-6 is clearly lower: the 2-character n-grams (punctuation
  pairs, apostrophes, short words) carry signal.
""")

markdown("""
## 4. The second step: trees, weights and extra numbers (random search)

`ParameterSampler` drew 30 settings of the boosted trees: which SVM scores, whether to use the 16
layout numbers, which groups of the project's song numbers (sentiment, emotions, swearing,
pronouns, ...), the tree sizes and how the genres are weighted. Trial 0 is the setting already
used in `genre_phrases`.
""")

code("""
columns = ["trial", "macro_f1", "layout", "groups", "weights", "trees.learning_rate",
           "trees.max_leaf_nodes", "trees.max_iter"]
best_trials = stacker_trials.sort_values("macro_f1", ascending=False)
best_trials[columns].head(8)
""")

code("""
print("Best stack score with and without the 16 layout numbers:")
print(stacker_trials.groupby("layout")["macro_f1"].max())
print()
print("Best stack score for each way of weighting the genres:")
print(stacker_trials.groupby("weights")["macro_f1"].max().sort_values(ascending=False))
""")

markdown("""
**Why we keep the simple second step:**

- The best of the 30 trials beats the simple setting by only +0.0004 (inside the noise), and it
  needs seven extra groups of numbers and bigger trees.
- **The 16 layout numbers are needed**: without them the best score drops by about 0.012.
- **Inverse-F1 weights are the best weighting** (each genre is weighted by 1 / its SVM F1, so the
  genres the SVM finds hard count more). No weights or "balanced" weights are clearly worse.
- **The project's extra song numbers add nothing** in any combination, so they are left out.
""")

markdown("""
## 5. Final settings

The search above was run on the raw `train.csv`. The final model, `Notebooks/6_final_classifier.ipynb`, keeps its
conclusions with three later changes: it uses the preprocessing notebook's data, it removes artist names and
production credits from the lyrics for project integrity (not for score), and it keeps 8 of the 16 layout
numbers (a simplification that cost 0.003 macro F1, `FINDINGS.md` section 9).

| Part | Setting | Evidence |
|---|---|---|
| Cleaning | remove artist names and production credits only | section 2 and the project rules |
| Text features | character 2-5 n-grams, sublinear TF, min_df 5, max_df 0.9 | section 3 |
| SVM | `LinearSVC`, C = 0.1, balanced classes | section 3 |
| Second step | 6 SVM scores + 8 layout numbers, boosted trees chosen by a small `GridSearchCV`, inverse-F1 weights | section 4 and `FINDINGS.md` sections 9 and 11 |

On Kaggle, the character model scored **0.6365** with 16 layout numbers and **0.6332** with 8. A vote with a
word model reached 0.6416 but doubles the model, so it was not kept.
""")

notebook = new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(notebook, "genre_search/search_results.ipynb")
print("written", len(cells), "cells")

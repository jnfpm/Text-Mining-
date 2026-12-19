# Multiclass comparison on the M13 word branch

From the project root, with the original M13 results and dataset available, run

```powershell
.\.venv\Scripts\python.exe -B -u -m classifier.multiclass
```

The command reuses completed split fits and creates a fresh report in
`classifier/results/multiclass/<timestamp>/`. Use `--workers 1` for lower peak memory.
The NB-SVM experiment and the original classifier remain independent.

## What changes

We keep the same six genres, word unigram and bigram TF-IDF, header removal, balanced
LinearSVC with C = 0.1, and seed 42. Every method sees the same training rows and
training-only vocabulary thresholds and IDF. The binary classifiers differ in their targets.

| Strategy | Binary tasks | Scores passed to the word stack |
|---|---:|---|
| Native LinearSVC | 6 | One margin per genre from the existing multiclass model |
| [OneVsRestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html) | 6 | One margin per genre. The wrapper recomputes balanced weights for each binary target |
| [OneVsOneClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsOneClassifier.html) | 15 | Votes adjusted by pairwise confidence |
| [OutputCodeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OutputCodeClassifier.html) | 12 | Negative Euclidean distance to each genre code |

With the project's genre order and seed, the default 9-bit code gives pop and rb the
same code. We fixed code_size at 2 before scoring. The six codes are distinct and
every bit has both labels. The actual codes are saved in `codes.json`. Results cover
one codebook. Each wrapper's score argmax is checked against its own predict method.

## How to read the comparison

1. The five outer folds and baseline predictions come from
   `20261218_044001_509756_e92924154574610c`. The loader checks the training data hash
   and song order. The holdout stays outside this comparison.
2. The word stage scores the SVM alone. The stack stage trains the same boosted trees as M07
   on three inner folds of unseen-song scores and the 16 original layout features.
   The trees recompute genre weights from those scores. The vote stage keeps the
   saved M08 character predictions at 70% and the word stack at 30%.
3. Rank the final votes by mean validation macro F1 across the five folds. Inspect
   `paired_vs_native.csv` for within-fold changes against the corresponding baseline
   at each stage. The scores for the original vote must reproduce M13.
4. See `report.md`, `comparison.csv`, `figures/folds.png` and the confusion matrices.
   Each JSON report includes per-genre metrics. The raw word scores are uncalibrated.
   Only the tree probabilities enter the final vote. Timing CSVs cover the new
   binary reductions with shared TF-IDF excluded. Timings depend on concurrent work.

This is an exploratory comparison on previously used development folds. It does
not change the production recipe or submit anything to Kaggle.

## Local Kaggle files

Run the word variant and the three character variants from the project root.

```powershell
.\.venv\Scripts\python.exe -B -u -m classifier.multiclass.submissions B
.\.venv\Scripts\python.exe -B -u -m classifier.multiclass.submissions R
```

Both print the output directory under `classifier/results/submissions/`.
Use the default single worker to reduce memory use on character TF-IDF.
Completed split scores in this directory can be reused after interruption.

| File | Recipe |
|---|---|
| M13_OutputCode.csv | 70% original M08 plus 30% word stack with 12-bit OutputCode |
| M08_OneVsRest.csv | M08 alone with per-binary balanced class weights |
| M08_OneVsOne.csv | M08 alone with 15 pairwise classifiers |
| M08_OutputCode.csv | M08 alone with 12-bit OutputCode |

Submission training uses every labelled song. Each stack learns from three internal
folds of unseen-song scores plus the existing layout features. The text stage
is refitted on all labelled songs for test predictions. CSVs follow the Kaggle
template order. Their companion JSON files record label counts and file hashes.

For a separate diagnostic of the M08 variants, pass the printed output directory
to `python -m classifier.multiclass.check_m08`. Each text model has predicted one
third of the labelled songs without training on them. Within that third we
use five stratified folds for the tree layer. All three groups stay separate
so the text model has never seen any tree-validation labels. We remove exact
lyric copies across training and validation boundaries at both levels.
The comparison averages the three block-level macro F1 scores, each computed
from five pooled validation folds. Use the matched native M08 in this table
as the reference. These diagnostics use smaller tree training sets and include
the historical holdout among the labelled songs. They cannot be compared directly
to the earlier five-fold M13 scores. Kaggle test labels are unavailable.

# Comparing versions of our genre classifier

Run commands in PowerShell from the repository root. This package has its own results and cache. It never writes to the original notebooks, searches or Kaggle files.

## Start here

```powershell
.\.venv\Scripts\python.exe -m unittest classifier.test_classifier
.\.venv\Scripts\python.exe -u -m classifier.classifier --experiment comparison --sample 3000 --confirm
```

Omit `--sample 3000` for the whole dataset. The sample is solely a smoke test. Schedule the full run separately from other large searches. Run a single command at a time.

| Command suffix | Purpose |
|---|---|
| `--experiment comparison` | Default. Score the registered versions on the same development songs |
| `--experiment comparison --confirm` | Also evaluate the winner on the reserved 20% |
| `--experiment curves` | Compare versions and plot the character SVM and winning recipe at five training sizes |
| `--experiment grid` | Diagnose specific parameters separately, without changing the registered versions |
| `--experiment comparison --submission best` | Confirm, refit on all labelled songs and create a local CSV in template order |

Add `--note "What changed"` to label an experiment. Repeat the same command with `--resume` after an interruption. If the source, dataset or settings changed, start a new run. Reusable lower-level predictions are cached separately. Run IDs and source snapshots are stored locally. No upload is performed.

## Overnight run

```powershell
.\.venv\Scripts\python.exe -B -u -m classifier.overnight
```

This runs a 15,000-song screening comparison and then the full comparison with holdout and local submission. Use `--wait-pid <number>` at startup to give a known existing search priority before starting the full stage. Use `--resume` after an interruption with the same code. Add `--full-only` to skip screening. Check the latest `results/overnight_*.json` and the run's events before restarting. Avoid launching a second copy.

The worker uses psutil, below-normal priority on Windows and two numerical threads. It checks AC power and available memory before each stage, with 7 GiB for screening and 32 GiB for the full run. It requests temporary idle sleep prevention and leaves the power plan unchanged. Closing the lid, manual sleep, hibernation, loss of power and restarts can still interrupt work.

## Our actual recipes

Choose versions explicitly in `stack_de_svmss.py`. The ranking includes only these models and a majority control. Earlier Kaggle scores and exploratory grid rows are kept separate. The recipes are refitted under the shared protocol, so scores can differ from the original searches.

| ID | Version | Inputs |
|---|---|---|
| M00 | Most frequent genre | No text. Sanity check only |
| M03 | Raw character SVM | Case-sensitive character 2–5 grams, sublinear term frequency |
| M04 | Raw character stack | M03 margins plus 16 raw layout features into histogram gradient boosting |
| M07 | Original genre_phrases notebook | Bracket annotations removed, case-sensitive binary word 1–2 grams, SVM and layout into boosting |
| M08 | single_remove_repeated_lines_C0.1 | M04 with the project's line deduplication before character TF-IDF. Layout stays raw |
| M05 | E03 shared stack | Character and phrase SVM margins plus layout into one boosting classifier |
| M06 | E07 soft vote | 70% M04 and 30% M07 |
| M09 | E10 soft vote | 20% M04, 40% M07 and 40% within-word character 3–5 gram stack |
| M10 | One stack | No-repeat character and phrase margins |
| M11 | One stack | No-repeat and within-word character margins |
| M12 | Smaller trees | M08 with 7 leaves and L2 regularization of 5 |
| M13 | Soft vote | 70% M08 and 30% M07 |
| M14 | Soft vote | Equal parts M04 and M08 |
| M15 | One stack | No-repeat, phrase and within-word character margins |
| M16 | Soft vote | Equal parts M05 and M10 |

The two votes average tree probability estimates. Inverse-F1 sample weighting can affect calibration. The standalone SVM uses the largest decision score. Its saved softmax values preserve the same predicted class and are not calibrated probabilities.

### Adding tomorrow's version

Keep the old ID and add a new one. For example, to evaluate deeper trees on deduplicated lyrics, add these entries after the corresponding dictionaries in `stack_de_svmss.py`.

```python
MODELS["M17"] = "No repeats, deeper trees"
STACK_VIEWS["M17"] = ["R"]
TREE_OVERRIDES["M17"] = {"max_leaf_nodes": 31, "l2_regularization": 5}
```

For a new text view add a new key to `VIEWS`, configure header removal or line deduplication if appropriate, and set any `SVM_OVERRIDES`. Reference it from `SINGLES` or `STACK_VIEWS`. For a vote register its stack IDs and weights in `VOTES`. Keep M04 as the comparison reference. A new cleanup operation needs an implementation in `preprocessing.py` and a matching cache key. The comparison never imports a changing search leaderboard automatically.

## How to explain the comparison

1. Each song has one true genre. Reserve 20% of songs with stratified sampling. Remove exact lyric copies crossing the boundary. Earlier work used this dataset and songs by one artist may occur on both sides.
2. Follow the TM08 solved exercise. Make five shuffled stratified folds on development data with seed 42. Every version predicts the same validation songs once. Remove copies of a fold's validation lyrics from its training rows.
3. Learn TF-IDF separately on the four training folds together, then transform the fifth. Rotate the validation fold five times. Raw counts can be reused because they have no fitted IDF. The absolute minimum count filter can only discard terms that would fail on any smaller training subset. Reapply both document frequency thresholds, feature cap and IDF inside training. Each stack needs three additional inner fits per outer fold to learn from unseen-song scores. Its trees weight each training row by inverse genre F1 of the first inner SVM.
4. Following TM06, compute precision, recall and F1 per genre. Average the six F1 values equally within each fold. Rank by the arithmetic mean of the five macro F1 scores. Fold SD describes variation. Folds share training data, so SD is not a confidence interval. Ties follow model ID order.
5. Subtract the M04 score from each candidate on the same fold. Inspect the signs and magnitudes. Pool the validation predictions to explain genre errors. Pooled F1 may differ from mean fold F1. The paired song bootstrap interval is descriptive and conditional on predictions. It does not account for model selection.
6. Confirm only the selected version on the reserved songs. Use the holdout once after fixing the recipes. Report Kaggle independently.

The main table contains macro precision, macro recall, accuracy, macro F1 and timing. Raw and row-normalized matrices show which genres get confused. Six one-versus-rest matrices in each JSON give TN, FP, FN and TP. Multilabel ranking metrics answer a different question from picking a single genre.

## Reading the files

Open `classifier/results/experiments/<run>/report.md` first. The same directory contains:

- `versions.json` with expanded parameters, `source.json` with source snapshots, and `splits.npz` with row positions into `song_ids.npy`.
- `text_benchmark.csv` with vocabulary size, sparse matrix and coefficient density, TF-IDF and model timings. The shared count time is recorded once per view and repeated in each fold row. `top_features.csv` lists the five largest coefficient times average TF-IDF values per training fold, view and genre. Escapes make whitespace visible. These are associations in the SVM stage.
- `benchmark.png` compares macro F1 with fit and prediction cost. `genre_report.csv` records per-class results and one-versus-rest counts.
- `comparison.csv`, `fold_f1.csv` and `paired_vs_M04.csv` for the summary, each fold and matched differences.
- Per-fold, pooled and holdout JSON reports with corresponding prediction matrices. Column order is country, misc, pop, rap, rb, rock. Pooled rows follow the saved development order.
- `winner.json` with the selection criterion and a paired 95% interval versus M04 when another model wins.
- For curves, `learning_curves.csv` contains training and validation scores across five stratified sample sizes. The validation partition stays fixed within each fold. In-sample scores use the fitted pipeline. The winning version was selected on the same development data.
- For grids, separate `*_cv_results.csv` files. M03 and M08 SVM grids diagnose only the text stage. The M04 tree and M06 vote grids evaluate full stacks. Use validation macro F1 to interpret each grid separately. Never compare their rankings as if they were submitted versions.

Figures are in `classifier/results/figures/<run>/`. Fitting costs exclude feature extraction, include inner fits and retain original cached fit costs. The cumulative CSV mixes stages and sample sizes, so filter by run and stage. Cache files live under `data/cache/classifier/` and are trusted local artifacts.

## Course and documentation references

The model comparison uses TM06 metrics and TM08 training-only vectorization. The following scikit-learn examples informed the extensions.

- [Learning curves](https://scikit-learn.org/stable/modules/learning_curve.html) and [side-by-side classifier comparisons](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html)
- [Scoring rules](https://scikit-learn.org/stable/modules/model_evaluation.html#the-scoring-parameter-defining-model-evaluation-rules) and [ranking metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#multilabel-ranking-metrics)
- [Multi-metric grid search](https://scikit-learn.org/stable/auto_examples/model_selection/plot_multi_metric_evaluation.html) and [paired comparison of grid results](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)

The [text extraction search example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_text_feature_extraction.html) inspired the named `vect` and `clf` pipeline steps. We use explicit small grids for `vect__min_df`, `clf__C` and `clf__class_weight`. Lowering the minimum threshold below the cached count cutoff requires rebuilding the raw counts. The [document classification benchmark](https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html) inspired the score/time plots, vocabulary dimensions and average feature effects.

## Earlier exploratory modes

The previous `baseline`, `voting` and `all` commands remain available. These modes screen on one validation split before checking finalists. Keep their results separate from the five-fold version comparison. Their original model descriptions follow.

| View | Text input | Learner |
|---|---|---|
| A | Raw case-sensitive character 2-5 grams | LinearSVC |
| B | Case-sensitive binary words and word pairs without bracketed annotations | LinearSVC |
| C | Case-sensitive character 3-5 grams within word boundaries | LinearSVC |
| D | Lowercase unigrams without bracketed annotations | MultinomialNB |

The reference uses the raw text settings from the earlier character search. The independent project search is never imported. Its historical Kaggle score of 0.6365 is a reference only. The new fold procedure changes the validation protocol.

| Experiment | Combination |
|---|---|
| E01, E02, C_tree | One SVM plus song layout into one histogram gradient boosting model |
| E03, E04, E05 | A+B, A+C or A+B+C with shared trees |
| E06, E07, E08 | Equal and weighted soft votes between two stacks |
| E09, E10 | Hard and soft votes among three stacks with equal or unequal weights |
| E11, E12 | Add NB probabilities to the A or A+B stack |
| E13, E14 | Soft voting with NB and either E01 or two direct SVMs |
| E15 | If a pair improves macro F1 and corrects errors, adjust one weight for country or R&B |

The six classes are mutually exclusive. Each SVM uses one-vs-rest scores. A stack learns from out-of-fold predictions and the same 16 layout measurements as the earlier notebook. Training rows receive inverse-F1 weights from the first SVM. Direct text voters use temperature scaling fitted on training-only out-of-fold scores. Tree voters use their own probability estimates. Weighted training can distort probabilities. Hard votes are label shares, with ties following class order as in sklearn.

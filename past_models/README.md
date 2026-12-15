# Past models: the 24-hour model selection

> **Heritage folder.** This is an archive of an earlier experiment, kept for reference. Nothing on main imports
> or runs it: the project uses the files at the root (`tools/`, `classification/`, `Notebooks/`). Files here with
> the same names (`config.py`, `tools/`, `models/`, `preprocessing_pipeline.py`) are old copies; do not edit or
> import them.

This folder keeps the 24-hour Optuna study (14–15 December 2026) that compared seven model families for genre
classification. It was run from the `Cicero` branch (`reports/selection_2026-12-14_01-04-07`) on an NVIDIA RTX A5000
(16 GB) with:

```
python -u -m experiments.select_genre --hours 24
```

The study is the one referred to in the abstract of `Notebooks/classification_model.ipynb`: its two best families,
ModernBERT and RoBERTa, are compared again in that notebook, which starts from the settings of the winner.

**How the study worked.** The labelled songs were split 80/10/10 into training, validation and a labelled holdout,
grouped by artist and by copies of the same lyrics (the notebook later uses a single 80/20 split instead). Each family
was first screened with Optuna TPE on a pilot of about 6,750 training songs, then its best settings were trained on all
training songs. The validation songs chose the settings and a per-genre decision rule; the holdout songs were only used
once, at the end, to score every model.

## Results

| Model | Trials (finished) | GPU hours | Validation macro F1 | Holdout macro F1 | Holdout accuracy |
|---|---|---|---|---|---|
| **ModernBERT, seed 73 (winner)** | repeat of the best fit | – | **0.6235** | **0.6166** | 0.7017 |
| ModernBERT | 9 (9) | 6.0 | 0.6175 | 0.6132 | 0.7025 |
| RoBERTa | 9 (9) | 3.1 | 0.6112 | 0.6075 | 0.7023 |
| XLM-R | 8 (8) | 3.5 | 0.5627 | 0.5612 | 0.6992 |
| TF-IDF + linear SVM | 9 (9) | 0.3 | 0.5523 | 0.5592 | 0.6667 |
| DeBERTa-v3 | 9 (7) | 5.1 | 0.5459 | 0.5472 | 0.6554 |
| HAN | 9 (9) | 0.3 | 0.5315 | 0.5369 | 0.6337 |
| TextCNN | 9 (9) | 0.2 | 0.4883 | 0.4915 | 0.6214 |

The winner, ModernBERT with seed 73, scored **0.6368** on Kaggle. The full DeBERTa fit ran out of time, so its best
screening trial (`019_screen_deberta`) is used. A Longformer trial was also tried once and did not finish.

## Folder map

- `code/` – the code that ran the study, exactly as it was. The entry point is `experiments/select_genre.py`, which
  starts `experiments/selection_worker.py` for every trial and `experiments/evaluate_selection.py` at the end.
  `preprocessing_pipeline.py` is the cleaning of the lyrics, `models/` holds the seven model families, `config.py`
  the search space and `experiments/SELECTION.md` the full plan. It is kept here to be read; to run the study
  again, use the `Cicero` branch, where the code sits at the root of the project as it did during the run.
- `results/` – `trials.json` (all 64 trials: settings, time and validation score), `search_summary.json` (trials and
  time per family), `selection.lock.json` (the final trial and decision rule of each family), `holdout.json`
  (holdout accuracy, macro F1, F1 per genre and confusion matrix of every model) and `session.json` (split sizes).
- `models/<model>/` – the settings, epochs and validation report of the final fit of each model.
- `figures/` – `comparison.png` (F1 per genre and macro F1 of all models), `confusion_<model>.png`,
  `errors_<model>.png` (missed and extra songs per genre), `cases.png`, `label_counts.png`, `lengths.png` and
  `training.png` (scores over the 24 hours).
- `explanations/<model>/` – the explainability results of each model: controlled edits, SHAP, integrated gradients,
  word heatmaps, line effects, attention, the UMAP map of the songs and the faithfulness check.

The raw prediction arrays and TensorBoard logs stay on the `Cicero` branch; the trained weights were never stored in
git because of their size.

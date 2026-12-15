# Text-Mining-

Text Mining project 2026/27: genre identification and sentiment analysis of song lyrics.
Each song gets one of six genres (country, misc, pop, rap, rb, rock) **from its lyrics only**.

## Notebooks (read in this order)

```
Notebooks/
  EDA.ipynb                    missing values, duplicates, genre balance, artists, years
  preprocessing.ipynb          artist / year fixes, unicode, duplicates, clustering
  sentiment_analysis.ipynb     sentiment and emotions per genre
  classification_model.ipynb   genre classification: model selection, Optuna, final model, explanations
```

## Genre classification

`Notebooks/classification_model.ipynb` runs everything with **Run All**:

1. the English songs cleaned by `Notebooks/preprocessing.ipynb`, split once into 80% training and 20% validation, balanced by genre (artists and copies of a song never cross the split)
2. ModernBERT vs RoBERTa on a pilot sample: RoBERTa won and is the final model (validation macro F1 0.622, Kaggle 0.6305)
3. an Optuna search of cleaning options and hyperparameters of the winner
4. the final training on all training songs, the evaluation on the validation songs and the explanations
5. the submission in `data/submission.csv`

**Run All works on any computer, on the CPU.** The model selection and the Optuna search took
about 6 hours on our 16 GB NVIDIA GPU, so their training lines are commented and our saved
results (`data/final_model/selection.json`, `search_trials.csv`, `final_settings.json`) are
loaded. The final RoBERTa is trained with our winning settings, written out in their own cell.
`data_percentage`, the first line of the first code cell, sets the share of the songs:
`0.001` (the default) runs the whole notebook in about 15 minutes on a CPU; `1` uses all the
songs. To repeat our full run, set `data_percentage = 1` and remove the `#` signs of the CUDA,
selection and search lines (about 11 hours on a GPU).

The outputs saved in the notebook are from our full GPU run. Running it writes new results
to `data/final_model/` (and replaces the local `weights.pt`, about 500 MB, which is too big for
GitHub).

```
classification/
  config.py                  folders, seeds, genres, the starting settings, the search space, time budgets
  preprocessing_pipeline.py  lyric cleaning options
  classification_model.py    training, prediction, per-genre bias and metrics
  hyperparameter_search.py   comparison of ModernBERT and RoBERTa and the Optuna search
  figures.py                 comparison, errors, confusion matrix and explainable AI plots
  main.py                    the final training without the notebook: python -m classification.main
  model_selection.py         the 24-hour model selection: python -m classification.model_selection --hours 24
  song_reader.py             tokenizer and the passages of each song
  song_network.py            the transformer and its genre layer
tools/                       cleaning, data, Genius API, clustering and sentiment helpers
data/                        train.csv, test.csv, sample_submission.csv, excluded_ids.txt
```

Run the scripts from the project folder. The 24-hour comparison of seven model families is
archived in `past_models/`. The full history of the experiments (old models,
reports of every run) is on the `Cicero` branch, tag `cicero-backup-2026-12-15`.

## Installation

```
python -m pip install -r requirements.txt
```

This installs the CPU build of PyTorch. For an NVIDIA GPU, install the CUDA build first:
`python -m pip install torch --index-url https://download.pytorch.org/whl/cu128`.

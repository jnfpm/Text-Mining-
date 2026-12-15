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

With `RUN_LONG_CELLS = True` the notebook needs about 11 hours on a 16 GB NVIDIA GPU.
After that, set it to `False`: the saved results in `data/final_model/` are loaded and the
notebook runs in minutes. The model weights (`data/final_model/weights.pt`, about 600 MB)
are too big for GitHub and stay on the computer that trained them.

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
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

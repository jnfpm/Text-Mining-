# Music genre classification from lyrics

Text Mining project 2026/27. Each song gets one of six genres
(country, misc, pop, rap, rb, rock) **from its lyrics only**.
Artist, year, title and features are never given to a model, and performer
names and production credits are removed from the lyrics during cleaning.

The assignment brief is `Text Mining Project 26_27.pdf`.

## Final model

`notebooks/6_final_classifier.ipynb` is the final classifier. It uses no neural network:

```
lyrics -> remove artist names and production credits -> character 2-5 n-gram TF-IDF -> linear SVM (6 scores)
lyrics -> 8 layout numbers --------------------------------------------------------> boosted trees -> genre
```

It scored 0.6332 on Kaggle (0.6365 with 16 layout numbers), at the level of the fine-tuned transformers
(RoBERTa 0.6305, ModernBERT 0.6368), and trains on a CPU in about 35-40 minutes. The search behind its settings
is in `genre_search/` (`genre_search/search_results.ipynb`, `genre_search/results/FINDINGS.md`). The transformer
route is kept in `notebooks/5_classification_model.ipynb` as the comparison.

## 24-hour GPU model selection

From PowerShell in the project directory, with the CUDA environment installed, run

```powershell
.\.venv\Scripts\python.exe -u -m experiments.select_genre --hours 24
```

The terminal prints the local TensorBoard link and the dated report folder.
See [the experiment plan](experiments/SELECTION.md) for the grouped holdout,
Optuna trials, model choices, saved files and recovery command. This separate
entry point leaves the original commands below unchanged.

## Folder map (read in this order)

```
notebooks/                 1. understand the data
  1_EDA.ipynb                  missing values, duplicates, genre balance, artists, years
  2_preprocessing.ipynb        artist / year fixes, unicode, duplicates -> data/processed/
  3_sentiment_analysis.ipynb   VADER / TextBlob sentiment and NRC emotions per genre
  4_explain_roberta.ipynb      explanations of the transformer comparison model
  5_classification_model.ipynb transformer route (RoBERTa / ModernBERT), the comparison
  6_final_classifier.ipynb     FINAL MODEL: character n-grams + SVM + layout numbers + boosted trees
genre_search/              search behind the final model's settings (results, logs, findings)

config.py                  2. every setting of the project in one place
main.py                    3. the one command that trains any model
classification_model.py       load data -> pipeline -> score -> submission
preprocessing_pipeline.py     pipeline step 1: lyric cleaning options
lyric_features.py             song statistics, genre word shares, embeddings
hyperparameter_search.py      Optuna search (Hyperband or TPE)

models/                    4. one file per model
  tfidf.py                     linear SVM on TF-IDF words
  complement_nb.py             Complement Naive Bayes
  multinomial_nb.py            Multinomial Naive Bayes
  features.py                  word count / TF-IDF / Word2Vec settings they share
  mlp.py                       small neural network on an embedding (TF-IDF, Word2Vec or RoBERTa)
  transformer.py               fine-tuned RoBERTa / DeBERTa, reads the song in 256-token pieces
  transformer_module.py        the PyTorch network used by transformer.py
  stack.py                     supervised + clustering voters combined, per-genre bias

experiments/               5. scripts that each answer one question
  run_gpu.py                   overnight plans: several searches one after another
  average_and_bias.py          average of 4 RoBERTa runs + per-genre bias (best submission)
  overnight_experiments.py     first RoBERTa experiments (list in experiments_queue.json)
  ensemble.py                  first ensemble of those runs + a TF-IDF logistic regression
  stack_experiments.py         which clustering algorithm and which combiner (needs the two above)
  check_stack.py               the stack with the best RoBERTa, every combiner
  find_mislabels.py            list of suspicious training songs -> data/excluded_ids.txt
  compare_lyric_style.py       lyrics baseline vs a classifier on its scores + lyric features

tools/                     cleaning and data helpers (used by the pipeline and the notebooks)
tests/                     unit tests:  python -m pytest tests
data/                      train.csv, test.csv, sample_submission.csv, excluded_ids.txt
  processed/                   cleaned CSVs written by 2_preprocessing.ipynb
  submissions/                 every submission CSV
reports/                   results of every run (JSON with seed, settings, metrics; npz with probabilities)
```

## How the pipeline works

```
lyrics -> 1. preprocessing         -> 2. features              -> 3. classifier
          (preprocessing_pipeline)    (TF-IDF, Word2Vec,          (models/)
          cleaning options, optional   RoBERTa embedding,
          song-number columns          + number columns)
```

`classification_model.py` builds these three steps as one scikit-learn pipeline.
The data is split 80 / 20 into training and validation songs (stratified, seed 39).
The model is scored on validation, trained again on all songs and then predicts the test set.

In a search, the cleaning options and the model options are tried **together**
(for example stemming on/off and the learning rate in the same trial).
Every search maximizes **F1 macro**, the metric that matches the Kaggle score
(every genre counts the same, so small genres like country matter).

## How to run

Install (Python 3.12):

```
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU models only
python -m pip install -r requirements-gpu.txt                                      # GPU models only
```

Train one model with the settings in `config.py`, or search its settings:

```
python main.py --model tfidf --search none
python main.py --model mlp --search hyperband
python main.py --model roberta --search tpe --timeout-hours 3
python main.py --model stack --search none
```

Run an experiment script (always from the project folder):

```
python -m experiments.average_and_bias
python -m experiments.run_gpu overnight3
```

## Results (validation songs)

| Model | Accuracy | F1 macro | Report |
|---|---|---|---|
| Multinomial Naive Bayes | 0.514 | 0.446 | `reports/runs/submission_multinomial_nb.json` |
| Complement Naive Bayes | 0.636 | 0.377 | `reports/runs/submission_complement_nb.json` |
| TF-IDF + linear SVM (search) | 0.672 | 0.498 | `reports/search/tfidf_tpe.json` |
| MLP on RoBERTa embedding (search) | 0.708 | 0.568 | `reports/search/neural_network_tpe.json` |
| Fine-tuned RoBERTa, best single run | 0.728 | 0.613 | `reports/search_2026-12-05/roberta_hyperband.json` |
| Stack (RoBERTa + TF-IDF + k-means, confidence + bias) | 0.728 | 0.606 | `reports/runs/submission_stack.json` (Kaggle: 0.6195) |
| **Average of 4 RoBERTa runs + per-genre bias** | 0.720 | **0.647** | `reports/average_and_bias.json` |

The last row is scored with 5-fold cross-validation on the validation songs, because
the bias is tuned on them. Its submission is `data/submissions/submission_average_bias.csv`.

**What helped:** fine-tuning RoBERTa on the whole song (in pieces), averaging several runs,
and the per-genre bias. The models predict pop too often, and the bias moves predictions back
to rb, country and rock (F1 rb 0.26 -> 0.40, country 0.42 -> 0.47, rock 0.54 -> 0.56).

**What did not help** (reports kept to show it):
- DeBERTa-v3 instead of RoBERTa: same F1, twice the training time (`reports/search/trials/`)
- oversampling rb, country and rock, and class weights: no gain once the bias is used
- a pop-vs-genre TF-IDF model per rare genre: no gain (`reports/rare_genres.json`)

Note: reports made before the rename call the MLP `neural_network`
(for example `reports/search/neural_network_tpe.json`); the model is now called `mlp`.

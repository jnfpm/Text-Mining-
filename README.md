# Text-Mining-

Text Mining project 2026/27: genre identification and sentiment analysis of song lyrics.
Each song gets one of six genres (country, misc, pop, rap, rb, rock) **from its lyrics only**.

## Course submission

[Group_12.zip](Group_12.zip) is the current compact submission. It includes the
updated preprocessing and sentiment notebooks and two modelling notebooks.
Extract it into a writable folder and follow its own README. For live training,
place the original competition train.csv in the extracted data folder and
choose Run All in Notebooks/classification_professor.ipynb. The first run
requires access to the public RoBERTa-base checkpoint unless it is cached.
The original full-study notebook can be reviewed offline using aggregate results.
The earlier group_12_project_v3.zip predates the latest team updates.

## Research checkout (read in this order)

```
Notebooks/
  EDA.ipynb                    missing values, duplicates, genre balance, artists, years
  preprocessing.ipynb          artist / year fixes, unicode, duplicates, clustering
  sentiment_analysis.ipynb     sentiment and emotions per genre
  classification_model.ipynb   genre classification: model selection, Optuna, final model, explanations
```

## Replaying the full research checkpoint

This section concerns the research checkout with the separate full model bundle.
The compact course submission omits datasets and weights. Open a terminal in the project folder. Use a clean Python 3.12 environment and install the dependencies
with internet access.

```text
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open **Notebooks/classification_model.ipynb**, select the installed environment and
choose **Run All**. Leave `RUN_LONG_CELLS = False` and `data_percentage = 1`.
The supplied inputs are ready to use. The other notebooks can be reviewed independently.
The default classifier runs on CPU and works offline after installation. The live
explanations can take several minutes. No API credentials are required.

The notebook loads the historical pilot scores and Optuna trials. It verifies
the submitted checkpoint and saved predictions, recomputes validation metrics and
reconstructs the submission in template order. It runs the model on lyrics and edited
versions for the explanation plots. To reproduce the scores and submission without
generating the notebook figures, run `python -m classification.main`.

The separate full model bundle includes data/final_model with the fine-tuned weights, the local RoBERTa
tokenizer and encoder configuration, score arrays, reference IDs, split and settings.
The backbone is [RoBERTa base](https://huggingface.co/FacebookAI/roberta-base).
Git alone omits the weights, tokenizer bundle and probability arrays.
For a Git checkout, materialize the Git LFS data and copy the supplied final_model
directory from the full model bundle into data/. Keep the original data files
with that model. A failed integrity check means the supplied files are missing
or differ from the reference run. Extract a fresh copy before replaying.

## Interpretation

The historical seven-family comparison used an 80/10/10 grouped split.
ModernBERT reached 0.6166 holdout macro F1 and a reported 0.6368 on Kaggle.
The original experiment and archived code are in past_models/.

This notebook uses a different 80/20 split grouped by artist and lyric similarity.
The two pilot models nearly tied. The selected RoBERTa trained on 107,601 songs
and scored 0.6221 macro F1 and 0.7160 accuracy on 26,908 validation songs.
The reported Kaggle result was 0.6305. The validation data guided model selection.
The proposed genre adjustment lowered macro F1, so plain argmax was retained.

Each run writes to a new directory under outputs/. The submitted predictions
are in data/submission.csv. Full replay should reproduce all 33,742 labels.
EDA and sentiment have their own dependencies in requirements.txt.
Sentiment may download NLTK resources. Preprocessing uses saved Genius responses
when the API key is absent. Rerun preprocessing in a separate extracted copy
because it regenerates the prepared CSV files.

## What each approach contributes

Section 11 of both classification notebooks compares every modelling step on the same
26,908 validation songs: always predicting pop (0.097 macro F1), word and character TF-IDF
linear models (0.539), the submitted RoBERTa (0.622, a gain of 0.083 with a paired 95% interval
of 0.072 to 0.093) and a stack of both (0.629, exploratory). It also gives an evidence ledger
that says which split and which songs each reported number comes from. Nothing is retrained:

```text
python -m classification.tfidf_baseline     # refit the two TF-IDF baselines (CPU, about 4 minutes)
python -m classification.contributions      # recompute data/final_model/contributions.json
```

`REVIEW_NOTES.md` lists the review's points on the preprocessing, sentiment and EDA notebooks
for their authors.

## Optional training demonstration

Open Notebooks/classification_experimental.ipynb for a three-epoch demonstration.
Its first cell enables training with `data_percentage = 0.01` (1%).
This uses the original settings, sampled rows and a separate output folder.
It requires the public pretrained checkpoint in the local Hugging Face cache or
internet access on first use. Demo results and sampled submissions are for testing.
The equivalent command is `python -m classification.main --demo 0.01`.

The demonstration reuses the saved selection and search. Future experiments in
classification/search.py use a narrower space. Only complete trials can win.
Training budgets are checked between stages and batches. Model downloads,
preparation, a running batch, writing files and plots can extend elapsed time.
Keep the machine connected to power and awake during training.

## Code and checks

The notebook and CLI share preparation, loading, scoring and export in
classification/main.py. The remaining modules separate dataset grouping,
lyric preprocessing, passage reading, the neural network, fitting, search,
evaluation and plotting. Tests use synthetic inputs and a mocked interrupted trial.

```text
python -m unittest discover -s tests -v
```

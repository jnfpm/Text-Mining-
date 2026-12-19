# Group 12: lyrics, genre and emotion

The project predicts one of six recorded genres from lyrics and studies sentiment in a reproducible English-language sample. Four executed notebooks form the main report; a fifth contains optional theory and commented experiments.

## Run the project

Use Python 3.12. From the extracted project folder:

```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```

Place the competition files in `data/train.csv`, `data/test.csv` and `data/sample_submission.csv`. Keep the extracted folder structure. Run **Restart Kernel and Run All** in this order:

1. `notebooks/1_EDA.ipynb`: project abstract, research questions and exploration.
2. `notebooks/2_preprocessing.ipynb`: text repair, duplicate checks, recorded metadata corrections and train/validation exports.
3. `notebooks/3_sentiment_analysis.ipynb`: lexicon-based analysis, aggregation checks and descriptive comparisons.
4. `notebooks/4_classifier.ipynb`: the complete classifier, evaluation, independent final refit and submission.

`notebooks/5_appendix.ipynb` contains additional explanations and historical experiment code. Its experimental cells are commented and do not run by default.

## Classifier

The complete model is defined inside notebook 4: character TF-IDF, a linear SVM and boosted trees using six SVM scores and eight lyric-layout measurements. Its only imported preprocessing utilities are shared Unicode and annotation-cleaning functions. The classifiers receive lyrics only; genre is the target and ID only associates predictions with rows. Artist, title, year and views are not classifier inputs or grouping variables.

The prediction pipeline embeds normalization and removal of recognized performer headers and production credits, including standalone credit lines. Calling `fit` and `predict` applies those steps automatically. It reads entire lyrics and requires no GPU or distributed model weights.

The chosen hyperparameters are a literal dictionary in the notebook. The preceding GridSearchCV cell is fully commented and preserves the 36 tree combinations, including the parameters frozen for the deadline run. Run All has no dependency on a search-session variable or parameter JSON. Only an explicit decision to uncomment that cell starts a new search, which can take hours; the ordinary Run All uses the recorded configuration immediately.

The final classification execution completed both fits and the submission in 41.5 minutes on our machine. This is a full training notebook; runtime depends on the computer. Its final refit trains on the retained labelled songs and writes `data/final_classifier/submission.csv`. Historical complete-fold search results are included as CSV evidence; they used the preceding cleaning version and do not replace the revised validation result. The revised cleaning was evaluated with parameters fixed before viewing validation results.

## Sentiment and metadata

Sentiment analysis is a separate project objective. VADER, TextBlob and NRC are exploratory lexical signals, not human sentiment ground truth. The main sample contains 2% of each training genre before English-language filtering. The song arc preserves original line positions; the sensitivity analysis compares repeated and deduplicated lines. Primary temporal summaries exclude imputed years.

Metadata corrections are supplied as a small recorded lookup table, so preprocessing requires no Genius API key. English tokenizer tables and WordNet are included under `resources/`; after package installation, notebook execution needs no additional downloads.

## Delivery

The ZIP includes notebooks with outputs, required utilities, Python requirements, language resources, concise experiment evidence and the submission CSV. It excludes song datasets, fitted genre weights, virtual environments, caches and historical classifier/search scripts.

Macro F1 is the primary selection and evaluation metric. Accuracy, per-genre precision/recall/F1 and normalized confusion matrices provide context. Bootstrap intervals describe sampling variation conditional on the fitted predictions; they do not undo previous exploration or establish universal superiority.

The wider Cicero branch contains additional historical work outside this delivery. Its old experiment scripts are not dependencies of the submitted notebooks.

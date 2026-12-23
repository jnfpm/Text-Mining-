# Group 12: lyrics, genre and emotion

**Group 12:** Joana Martins (20241676), Maiara Almada (20241723), Mariana Martins (20241791), Cícero Santos (20221995)

The project predicts one of six recorded genres from lyrics and studies sentiment in all English-language training songs. Four executed notebooks form the main report; a fifth contains optional theory and commented experiments.

## Run the project

Use Python 3.12. From the extracted project folder:

```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```

Place the competition files in `data/train.csv`, `data/test.csv` and `data/sample_submission.csv`. Keep the extracted folder structure. Run **Restart Kernel and Run All** in this order:

1. `notebooks/1_EDA.ipynb`: project abstract, research questions and exploration.
2. `notebooks/2_preprocessing.ipynb`: text repair, duplicate checks, metadata corrections and the train/validation/test exports in `data/clean_train.csv`, `data/clean_val.csv` and `data/clean_test.csv`.
3. `notebooks/3_sentiment_analysis.ipynb`: lexicon-based analysis, aggregation checks and descriptive comparisons.
4. `notebooks/4_classifier.ipynb`: the complete classifier, evaluation, independent final refit and submission.

`notebooks/5_appendix.ipynb` contains additional explanations and historical experiment code. Its experimental cells are commented and do not run by default.

## Classifier

The complete model is defined inside notebook 4: character TF-IDF, a linear SVM and boosted trees using six SVM scores and eight lyric-layout measurements. Its only imported preprocessing utilities are shared Unicode and annotation-cleaning functions. The classifiers receive lyrics only; genre is the target and ID only associates predictions with rows. Artist, title, year and views are not classifier inputs or grouping variables.

The recorded validation macro F1 is **0.6085** on 26,937 held-out songs; the submitted predictions scored **0.6281** on the Kaggle competition test set. These are different evaluation sets.

The prediction pipeline embeds normalization and removal of recognized performer headers and production credits, including standalone credit lines. 

The chosen hyperparameters are a dictionary in the notebook. The preceding GridSearchCV cell is fully commented and preserves the 36 tree combinations, including the ones we use. Run All has no dependency on a search-session variable or parameter JSON. 

The final classification execution completed both fits and the submission in 41.5 minutes on our machine. This is a full training notebook; runtime depends on the computer. Its final refit trains on the retained labelled songs and writes `data/final_classifier/submission.csv`. Historical complete-fold search results are included as CSV evidence; they used the preceding cleaning version and do not replace the revised validation result. The revised cleaning was evaluated with parameters fixed before viewing validation results.

## Sentiment and metadata

Sentiment analysis is a separate project objective. VADER, TextBlob and NRC are exploratory lexical signals, not human sentiment ground truth. The analysis scores all 107,436 training songs that pass the English-language filter. Song scores and the song arc use each song's distinct lines; a sensitivity check compares them with scores that keep repeated lines. Temporal summaries use the corrected and imputed release years, and uneven coverage across decades limits how far they can be read.

Metadata corrections use the saved Genius answers in `data/genius_cache.csv`, so preprocessing requires no Genius API key. The sentiment notebook reads the NLTK `punkt_tab` and `wordnet` files from `resources/nltk_data`, so it runs without an internet connection.

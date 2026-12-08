# Find mislabels - makes a list of training songs that may be wrong, for a person to review
#
# How to run (from the project folder):
#     Windows: .venv\Scripts\python.exe -m experiments.find_mislabels
#     macOS:   .venv/bin/python -m experiments.find_mislabels
#
# Two different problems, two detectors:
#   1. Not a song at all (adverts, articles, book chapters): the "prose score".
#      Lyrics are short lines that rarely end with a full stop; prose is long
#      sentences with full stops, links and words like "however".
#   2. A song with the wrong genre: "confident learning". A model that never saw the
#      song (5-fold cross-validation) is very sure it belongs to another genre.
#
# Nothing is removed here. Someone reads reports/mislabels/candidates.csv and writes the
# confirmed ids in data/excluded_ids.txt. Only those are left out of training.
# Real songs that are just hard to classify must stay, or the scores become too optimistic.

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline

from preprocessing_pipeline import PreprocessingPipeline

DATA_FOLDER = Path('data')
OUTPUT_FOLDER = Path('reports') / 'mislabels'
NUMBER_OF_FOLDS = 5
SONGS_PER_LIST = 150              # how many candidates of each kind go in the csv
MAX_PROBABILITY_OF_LABEL = 0.05   # the model gives the song's own genre less than 5%...
MIN_PROBABILITY_OF_OTHER = 0.80   # ...and another genre more than 80%
PROSE_WORDS = {'however', 'therefore', 'which', 'whereas', 'furthermore', 'moreover',
               'thus', 'hereby', 'pursuant', 'chapter', 'click', 'subscribe', 'website',
               'contact', 'services', 'treatment', 'call'}
MAX_WORDS_PER_LINE = 30         # lines longer than this all count the same
LINK = re.compile(r'https?://|www\.|\.com\b|@\w+\.\w+', re.IGNORECASE)
WORD = re.compile(r"[a-z']+")


def prose_score(text):
    """Returns a number that is high for text that looks like prose instead of lyrics.

    text: the lyrics of one song
    """
    lines = []
    for line in text.split('\n'):
        if line.strip():
            lines.append(line.strip())
    if len(lines) == 0:
        return 0.0

    words = WORD.findall(text.lower())
    number_of_words = max(len(words), 1)

    # Prose has many full stops; lyrics have few, even when written on one long line
    full_stops = len(re.findall(r'\.(?:\s|$)', text))
    full_stops_per_word = full_stops / number_of_words

    # Long lines are typical for articles (capped, so one-line songs do not dominate)
    words_per_line = min(number_of_words / len(lines), MAX_WORDS_PER_LINE)

    # Words that appear in essays and adverts but almost never in songs
    prose_words = 0
    for word in words:
        if word in PROSE_WORDS:
            prose_words = prose_words + 1
    share_prose_words = prose_words / number_of_words

    has_link = 0
    if LINK.search(text):
        has_link = 1

    return (words_per_line / MAX_WORDS_PER_LINE + 10 * full_stops_per_word
            + 2 * has_link + 20 * share_prose_words)


def preview(text):
    """Returns the first 200 characters of a song on one line, to read it quickly."""
    return ' / '.join(text.split('\n'))[:200]


if __name__ == '__main__':
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Load the training songs and clean them lightly ---
    train = pd.read_csv(DATA_FOLDER / 'train.csv', encoding='utf-8')
    train = train.dropna(subset=['lyrics']).reset_index(drop=True)
    print(f'Training songs: {len(train):,}')
    cleaner = PreprocessingPipeline(n_jobs=-1)
    texts = cleaner.fit_transform(train[['lyrics']])['lyrics_processed'].tolist()

    # --- Step 2: Prose score (is it a song at all?) ---
    scores = []
    for text in train['lyrics'].tolist():
        scores.append(prose_score(text))
    train['prose_score'] = scores

    # --- Step 3: Confident learning (is the genre wrong?) ---
    # cross_val_predict trains 5 models; each song is scored by the model that did not see it
    print(f'Training {NUMBER_OF_FOLDS} TF-IDF models for out-of-fold probabilities...')
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True),
        LogisticRegression(max_iter=1000, C=2.0),
    )
    probabilities = cross_val_predict(model, texts, train['tag'], cv=NUMBER_OF_FOLDS,
                                      method='predict_proba', n_jobs=NUMBER_OF_FOLDS)
    genres = np.array(sorted(train['tag'].unique()))     # sklearn orders the classes like this
    label_position = np.searchsorted(genres, train['tag'].to_numpy())
    train['probability_of_label'] = probabilities[np.arange(len(train)), label_position]
    train['predicted'] = genres[probabilities.argmax(axis=1)]
    train['probability_of_predicted'] = probabilities.max(axis=1)
    accuracy = (train['predicted'] == train['tag']).mean()
    print(f'Out-of-fold accuracy: {accuracy:.4f}')

    # --- Step 4: Pick the candidates ---
    # misc is left out of the prose list: novels and scripts may really belong to misc
    songs_not_misc = train[train['tag'] != 'misc']
    prose_candidates = songs_not_misc.sort_values('prose_score', ascending=False).head(SONGS_PER_LIST)
    prose_candidates = prose_candidates.assign(reason='looks like prose')

    is_suspicious = ((train['probability_of_label'] < MAX_PROBABILITY_OF_LABEL)
                     & (train['probability_of_predicted'] > MIN_PROBABILITY_OF_OTHER))
    label_candidates = train[is_suspicious].sort_values('probability_of_label').head(SONGS_PER_LIST)
    label_candidates = label_candidates.assign(reason='genre may be wrong')
    print(f'Songs the model strongly disagrees with: {is_suspicious.sum():,}')

    # --- Step 5: Save the list for review ---
    candidates = pd.concat([prose_candidates, label_candidates])
    candidates = candidates.drop_duplicates(subset='id')
    candidates['preview'] = candidates['lyrics'].map(preview)
    columns = ['id', 'tag', 'reason', 'predicted', 'probability_of_label',
               'probability_of_predicted', 'prose_score', 'preview']
    output_file = OUTPUT_FOLDER / 'candidates.csv'
    candidates[columns].round(3).to_csv(output_file, index=False, encoding='utf-8')
    print(f'Saved {len(candidates)} candidates to {output_file}')

    print('\nGenres of the songs the model disagrees with:')
    print(label_candidates['tag'].value_counts())

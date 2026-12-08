# Rare genres - helps rb, country and rock with pop-vs-genre models and a per-genre bias
#
# How to run (from the project folder):
#     Windows: .venv\Scripts\python.exe -m experiments.rare_genres
#     macOS:   .venv/bin/python -m experiments.rare_genres
#
# Starts from the probabilities the search models already saved (reports/search*/*_best.npz),
# so nothing has to be retrained on the GPU.
#   1. The probabilities of the chosen models are averaged.
#   2. Pop-vs-genre models: most rb, country and rock mistakes are predicted as pop.
#      One TF-IDF logistic regression per rare genre is trained only on pop songs and
#      songs of that genre. Its answer splits again the probability the main model gives
#      to "pop or that genre". How much it is trusted (a weight from 0 to 1) is tuned.
#   3. Per-genre bias: one number per genre added to the log-probabilities, tuned for F1 macro.
# The weights and the bias are tuned on validation songs, so the scores are measured with
# 5-fold cross-validation: tune on 4 folds, score on the 5th, repeat for every fold.
# Saves reports/rare_genres.json and data/submission_rare_genres.csv.

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from classification_model import ClassificationModel
from config import PREPROCESSING, RUN
from models.stack import tune_genre_bias
from preprocessing_pipeline import PreprocessingPipeline

# Saved probabilities to average (the 4 RoBERTa searches gave the best average)
MODEL_FILES = [
    Path('reports') / 'search_2026-12-05' / 'roberta_tpe_best.npz',
    Path('reports') / 'search_2026-12-05' / 'roberta_hyperband_best.npz',
    Path('reports') / 'search_2026-12-06' / 'roberta_tpe_best.npz',
    Path('reports') / 'search_2026-12-06' / 'roberta_hyperband_best.npz',
]
RARE_GENRES = ['rb', 'country', 'rock']
WEIGHTS_TO_TRY = [0.0, 0.25, 0.5, 0.75, 1.0]   # 0 = ignore the pop-vs-genre model
NUMBER_OF_FOLDS = 5
REPORT_FILE = Path('reports') / 'rare_genres.json'
SUBMISSION_FILE = Path('data') / 'submission_rare_genres.csv'


def load_average_probabilities(model_files):
    """Returns the classes, ids and averaged probabilities (validation and test) of the saved models."""
    validation_list = []
    test_list = []
    for model_file in model_files:
        saved = np.load(model_file, allow_pickle=True)
        validation_list.append(saved['validation_probabilities'])
        test_list.append(saved['test_probabilities'])
        print(f'Loaded {model_file}')
    # All files come from the same split, so the ids and classes are the same
    return (saved['classes'], saved['validation_ids'], np.mean(validation_list, axis=0),
            saved['test_ids'], np.mean(test_list, axis=0))


def clean_lyrics(frame):
    """Returns the cleaned lyrics of a table of songs (default cleaning of config.py)."""
    cleaner = PreprocessingPipeline(**PREPROCESSING)
    return cleaner.fit_transform(frame[['lyrics']])['lyrics_processed'].tolist()


def train_pair_models(training_texts, training_tags, other_texts):
    """Trains one pop-vs-genre model per rare genre.

    other_texts: dict of name -> texts to score (e.g. validation and test songs)
    returns a dict genre -> dict name -> probability that each song is that genre (not pop)
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000,
                                 sublinear_tf=True)
    X_training = vectorizer.fit_transform(training_texts)
    X_other = {}
    for name, texts in other_texts.items():
        X_other[name] = vectorizer.transform(texts)

    pair_probabilities = {}
    for genre in RARE_GENRES:
        # Only pop songs and songs of this genre: the model learns just this one boundary
        is_pair = (training_tags == 'pop') | (training_tags == genre)
        model = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000)
        model.fit(X_training[is_pair], training_tags[is_pair] == genre)
        pair_probabilities[genre] = {}
        for name in X_other:
            pair_probabilities[genre][name] = model.predict_proba(X_other[name])[:, 1]
        print(f'Trained pop vs {genre} on {is_pair.sum():,} songs')
    return pair_probabilities


def apply_pair_models(probabilities, pair_probabilities, weights, classes):
    """Returns new probabilities where each pop-vs-genre model re-splits "pop or genre".

    weights: dict genre -> how much the pop-vs-genre model is trusted (0 to 1)
    pair_probabilities: dict genre -> probability of the genre for these same songs
    """
    new_probabilities = probabilities.copy()
    pop = list(classes).index('pop')
    for genre in RARE_GENRES:
        column = list(classes).index(genre)
        pop_or_genre = new_probabilities[:, pop] + new_probabilities[:, column]
        main_share = new_probabilities[:, column] / (pop_or_genre + 1e-12)
        share = (1 - weights[genre]) * main_share + weights[genre] * pair_probabilities[genre]
        new_probabilities[:, column] = pop_or_genre * share
        new_probabilities[:, pop] = pop_or_genre * (1 - share)
    return new_probabilities


def biased_prediction(probabilities, bias, classes):
    """Returns the genre with the highest log-probability + bias for each song."""
    return classes[(np.log(probabilities + 1e-9) + bias).argmax(axis=1)]


def tune_weights_and_bias(probabilities, pair_probabilities, y, classes):
    """Tunes the pop-vs-genre weights (one genre at a time) and then the bias, for F1 macro.

    returns the weights dict and the bias array
    """
    weights = {}
    for genre in RARE_GENRES:
        weights[genre] = 0.0
    for genre in RARE_GENRES:
        best_score = -1.0
        best_weight = 0.0
        for weight in WEIGHTS_TO_TRY:
            weights[genre] = weight
            new_probabilities = apply_pair_models(probabilities, pair_probabilities, weights, classes)
            bias = tune_genre_bias(new_probabilities, y, classes, rounds=1)
            score = f1_score(y, biased_prediction(new_probabilities, bias, classes), average='macro')
            if score > best_score:
                best_score = score
                best_weight = weight
        weights[genre] = best_weight
    new_probabilities = apply_pair_models(probabilities, pair_probabilities, weights, classes)
    bias = tune_genre_bias(new_probabilities, y, classes)
    return weights, bias


def take_rows(pair_probabilities, rows):
    """Returns the pop-vs-genre probabilities of only some songs."""
    part = {}
    for genre in pair_probabilities:
        part[genre] = pair_probabilities[genre][rows]
    return part


def score(y, prediction, classes):
    """Returns accuracy, F1 macro and F1 of each genre."""
    per_genre = f1_score(y, prediction, labels=classes, average=None)
    return {'accuracy': float(accuracy_score(y, prediction)),
            'f1_macro': float(f1_score(y, prediction, average='macro')),
            'f1_per_genre': dict(zip(classes.tolist(), per_genre.round(4).tolist()))}


if __name__ == '__main__':
    # --- Step 1: Saved probabilities, averaged over the models ---
    classes, validation_ids, validation_probabilities, test_ids, test_probabilities = \
        load_average_probabilities(MODEL_FILES)

    # --- Step 2: The same training / validation split as the searches ---
    experiment = ClassificationModel(model=None, validation_size=RUN['validation_size'],
                                     random_state=RUN['random_state'])
    train, training, validation, test, template = experiment.load_data(RUN['data_dir'])
    validation = validation.set_index('id').loc[validation_ids]    # same order as the probabilities
    test = test.set_index('id').loc[test_ids]
    y = validation['tag'].to_numpy()

    # --- Step 3: Pop-vs-genre models (trained on the training songs only) ---
    print('Cleaning the lyrics...')
    pair_probabilities_by_set = train_pair_models(
        clean_lyrics(training), training['tag'].to_numpy(),
        {'validation': clean_lyrics(validation), 'test': clean_lyrics(test)})
    validation_pairs = {}
    test_pairs = {}
    for genre in RARE_GENRES:
        validation_pairs[genre] = pair_probabilities_by_set[genre]['validation']
        test_pairs[genre] = pair_probabilities_by_set[genre]['test']

    # --- Step 4: Honest scores with 5-fold cross-validation on the validation songs ---
    no_bias = np.zeros(len(classes))
    prediction_plain = biased_prediction(validation_probabilities, no_bias, classes)
    prediction_bias = np.empty(len(y), dtype=object)
    prediction_pairs = np.empty(len(y), dtype=object)
    folds = StratifiedKFold(n_splits=NUMBER_OF_FOLDS, shuffle=True, random_state=RUN['random_state'])
    for fold_number, (tune_rows, score_rows) in enumerate(folds.split(validation_probabilities, y)):
        # Bias only
        bias = tune_genre_bias(validation_probabilities[tune_rows], y[tune_rows], classes)
        prediction_bias[score_rows] = biased_prediction(validation_probabilities[score_rows], bias, classes)
        # Pop-vs-genre models + bias
        weights, bias = tune_weights_and_bias(validation_probabilities[tune_rows],
                                              take_rows(validation_pairs, tune_rows),
                                              y[tune_rows], classes)
        new_probabilities = apply_pair_models(validation_probabilities[score_rows],
                                              take_rows(validation_pairs, score_rows), weights, classes)
        prediction_pairs[score_rows] = biased_prediction(new_probabilities, bias, classes)
        print(f'Fold {fold_number + 1}: weights {weights}', flush=True)

    results = {'average': score(y, prediction_plain, classes),
               'average + bias': score(y, prediction_bias, classes),
               'average + pop-vs-genre + bias': score(y, prediction_pairs, classes)}
    print(f'\n{"method":32s} accuracy  f1_macro  rb      country  rock')
    for name, metrics in results.items():
        genres = metrics['f1_per_genre']
        print(f'{name:32s} {metrics["accuracy"]:.4f}    {metrics["f1_macro"]:.4f}    '
              f'{genres["rb"]:.3f}   {genres["country"]:.3f}    {genres["rock"]:.3f}')

    # --- Step 5: Final weights and bias on all validation songs, then the submission ---
    weights, bias = tune_weights_and_bias(validation_probabilities, validation_pairs, y, classes)
    final_probabilities = apply_pair_models(test_probabilities, test_pairs, weights, classes)
    test['tag'] = biased_prediction(final_probabilities, bias, classes)
    submission = template[['id']].merge(test['tag'].reset_index(), on='id', how='left')
    assert submission['tag'].notna().all(), 'some test songs have no prediction'
    submission.to_csv(SUBMISSION_FILE, index=False, encoding='utf-8')
    print(f'\nFinal weights: {weights}')
    print(f'Final bias: {dict(zip(classes.tolist(), bias.round(2).tolist()))}')
    print(f'Predicted genres in the test set: {submission["tag"].value_counts(normalize=True).round(3).to_dict()}')

    report = {'seed': RUN['random_state'], 'model_files': [str(f) for f in MODEL_FILES],
              'folds': NUMBER_OF_FOLDS, 'results': results, 'final_weights': weights,
              'final_bias': dict(zip(classes.tolist(), bias.round(2).tolist())),
              'submission': str(SUBMISSION_FILE)}
    with open(REPORT_FILE, 'w', encoding='utf-8') as report_file:
        json.dump(report, report_file, indent=2)
    print(f'Saved {REPORT_FILE} and {SUBMISSION_FILE}')

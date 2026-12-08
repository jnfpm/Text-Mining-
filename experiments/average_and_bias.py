# Average and bias - averages the saved RoBERTa runs and adds a per-genre bias (best submission)
#
# How to run (from the project folder):
#     Windows: .venv\Scripts\python.exe -m experiments.average_and_bias
#     macOS:   .venv/bin/python -m experiments.average_and_bias
#
# Starts from the probabilities the searches already saved (reports/search*/*_best.npz),
# so nothing has to be retrained on the GPU.
#   1. The probabilities of the chosen RoBERTa runs are averaged.
#   2. Per-genre bias: one number per genre added to the log-probabilities, tuned for
#      F1 macro. The models predict pop too often, so the bias helps rb, country and rock.
# The bias is tuned on validation songs, so its score is measured with 5-fold
# cross-validation: tune on 4 folds, score on the 5th, repeat for every fold.
# (A pop-vs-genre TF-IDF model per rare genre was also tried here: no gain, see
# reports/rare_genres.json.)
# Saves reports/average_and_bias.json and data/submissions/submission_average_bias.csv.

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from classification_model import ClassificationModel
from config import RUN
from models.stack import tune_genre_bias

# Saved probabilities to average (the 4 RoBERTa searches gave the best average)
MODEL_FILES = [
    Path('reports') / 'search_2026-12-05' / 'roberta_tpe_best.npz',
    Path('reports') / 'search_2026-12-05' / 'roberta_hyperband_best.npz',
    Path('reports') / 'search_2026-12-06' / 'roberta_tpe_best.npz',
    Path('reports') / 'search_2026-12-06' / 'roberta_hyperband_best.npz',
]
NUMBER_OF_FOLDS = 5
REPORT_FILE = Path('reports') / 'average_and_bias.json'
SUBMISSION_FILE = Path('data') / 'submissions' / 'submission_average_bias.csv'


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


def biased_prediction(probabilities, bias, classes):
    """Returns the genre with the highest log-probability + bias for each song."""
    return classes[(np.log(probabilities + 1e-9) + bias).argmax(axis=1)]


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

    # --- Step 2: The true genres of the validation songs (same split as the searches) ---
    experiment = ClassificationModel(model=None, validation_size=RUN['validation_size'],
                                     random_state=RUN['random_state'])
    train, training, validation, test, template = experiment.load_data(RUN['data_dir'])
    validation = validation.set_index('id').loc[validation_ids]    # same order as the probabilities
    test = test.set_index('id').loc[test_ids]
    y = validation['tag'].to_numpy()

    # --- Step 3: Honest score of the bias with 5-fold cross-validation ---
    no_bias = np.zeros(len(classes))
    prediction_plain = biased_prediction(validation_probabilities, no_bias, classes)
    prediction_bias = np.empty(len(y), dtype=object)
    folds = StratifiedKFold(n_splits=NUMBER_OF_FOLDS, shuffle=True, random_state=RUN['random_state'])
    for tune_rows, score_rows in folds.split(validation_probabilities, y):
        bias = tune_genre_bias(validation_probabilities[tune_rows], y[tune_rows], classes)
        prediction_bias[score_rows] = biased_prediction(validation_probabilities[score_rows], bias, classes)

    results = {'average': score(y, prediction_plain, classes),
               'average + bias': score(y, prediction_bias, classes)}
    print(f'\n{"method":16s} accuracy  f1_macro  rb      country  rock')
    for name, metrics in results.items():
        genres = metrics['f1_per_genre']
        print(f'{name:16s} {metrics["accuracy"]:.4f}    {metrics["f1_macro"]:.4f}    '
              f'{genres["rb"]:.3f}   {genres["country"]:.3f}    {genres["rock"]:.3f}')

    # --- Step 4: Final bias tuned on all validation songs, then the submission ---
    bias = tune_genre_bias(validation_probabilities, y, classes)
    test['tag'] = biased_prediction(test_probabilities, bias, classes)
    submission = template[['id']].merge(test['tag'].reset_index(), on='id', how='left')
    assert submission['tag'].notna().all(), 'some test songs have no prediction'
    submission.to_csv(SUBMISSION_FILE, index=False, encoding='utf-8')
    final_bias = dict(zip(classes.tolist(), bias.round(2).tolist()))
    print(f'\nFinal bias: {final_bias}')
    print(f'Predicted genres in the test set: {submission["tag"].value_counts(normalize=True).round(3).to_dict()}')

    report = {'seed': RUN['random_state'], 'model_files': [str(f) for f in MODEL_FILES],
              'folds': NUMBER_OF_FOLDS, 'results': results, 'final_bias': final_bias,
              'submission': str(SUBMISSION_FILE)}
    with open(REPORT_FILE, 'w', encoding='utf-8') as report_file:
        json.dump(report, report_file, indent=2)
    print(f'Saved {REPORT_FILE} and {SUBMISSION_FILE}')

# Ensemble - combines the saved model probabilities into one final prediction
#
# How to run (from the project folder, after overnight_experiments.py has saved some .npz files):
#     python -m experiments.ensemble
#
# Step 1: train a TF-IDF + logistic regression model on the CPU (it catches
#         genre words like slang or swear words that are typical for rap).
# Step 2: load the probabilities of every model in reports/overnight.
# Step 3: find the best weight for each model and a small bonus per genre
#         (so small genres like country are not always beaten by pop).
#         We tune on one half of the validation songs and check on the other
#         half, so the score we report is not tuned on the songs it is measured on.
# Step 4: save data/submission_ensemble.csv and a report.

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report

from classification_model import compute_metrics

RESULTS_FOLDER = Path('reports') / 'overnight'
CACHE_FILE = Path('data') / 'cache' / 'lyrics_only_cleaned.pkl'
SUBMISSION_FILE = Path('data') / 'submission_ensemble.csv'
RANDOM_STATE = 39
WEIGHT_STEPS = [0.0, 0.5, 1.0, 1.5, 2.0]        # weights tried for each model
BONUS_STEPS = np.linspace(-1.0, 1.0, 21)        # log-probability bonus tried per genre


def train_tfidf_model(data):
    """Trains TF-IDF (words + letter groups) with logistic regression and saves its probabilities."""
    output_file = RESULTS_FOLDER / 'tfidf_logistic.npz'
    if output_file.exists():
        print('TF-IDF model already saved, skipping training.')
        return

    training = data['training']
    validation = data['validation']
    test = data['test']

    # Word pairs catch phrases ("oh baby"), letter groups catch slang spellings ("nothin'")
    word_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000,
                                      sublinear_tf=True, lowercase=True, dtype=np.float32)
    letter_vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=5,
                                        max_features=200_000, sublinear_tf=True,
                                        lowercase=True, dtype=np.float32)
    print('Building TF-IDF features...')
    X_train = hstack([word_vectorizer.fit_transform(training['lyrics_processed']),
                      letter_vectorizer.fit_transform(training['lyrics_processed'])]).tocsr()
    X_valid = hstack([word_vectorizer.transform(validation['lyrics_processed']),
                      letter_vectorizer.transform(validation['lyrics_processed'])]).tocsr()
    X_test = hstack([word_vectorizer.transform(test['lyrics_processed']),
                     letter_vectorizer.transform(test['lyrics_processed'])]).tocsr()
    print(f'Features per song: {X_train.shape[1]:,}')

    print('Training logistic regression...')
    model = LogisticRegression(C=4.0, max_iter=300, class_weight='balanced')
    model.fit(X_train, training['tag'])

    validation_probabilities = model.predict_proba(X_valid)
    prediction = model.classes_[validation_probabilities.argmax(axis=1)]
    metrics = compute_metrics(validation['tag'], prediction)
    print(f"TF-IDF logistic regression: accuracy {metrics['accuracy']:.4f} "
          f"| f1_macro {metrics['f1_macro']:.4f}")

    np.savez_compressed(output_file,
                        classes=model.classes_,
                        validation_ids=validation['id'].to_numpy(),
                        validation_probabilities=validation_probabilities,
                        test_ids=test['id'].to_numpy(),
                        test_probabilities=model.predict_proba(X_test))


def load_all_models():
    """Loads every saved .npz file. Returns model names, validation and test probabilities."""
    names = []
    validation_list = []
    test_list = []
    classes = None
    for npz_file in sorted(RESULTS_FOLDER.glob('*.npz')):
        if npz_file.stem.startswith('smoke'):
            continue   # quick test runs are not real models
        saved = np.load(npz_file, allow_pickle=True)
        if classes is None:
            classes = saved['classes']
        # Every model must use the same genre order, or the averages would be wrong
        if list(saved['classes']) != list(classes):
            print(f'Skipping {npz_file.stem}: different genre order')
            continue
        names.append(npz_file.stem)
        validation_list.append(saved['validation_probabilities'])
        test_list.append(saved['test_probabilities'])
        print(f'Loaded {npz_file.stem}')
    return names, classes, validation_list, test_list


def combine(probabilities_list, weights, bonus):
    """Weighted average of log-probabilities plus a bonus per genre. Returns scores per genre."""
    total = np.zeros_like(probabilities_list[0])
    for probabilities, weight in zip(probabilities_list, weights):
        total = total + weight * np.log(probabilities + 1e-9)
    return total / max(sum(weights), 1e-9) + bonus


def score(y_true, scores, classes):
    """Average of accuracy and balanced accuracy: we want both high and genres balanced."""
    prediction = classes[scores.argmax(axis=1)]
    accuracy = (prediction == y_true).mean()
    balanced = balanced_accuracy_score(y_true, prediction)
    return (accuracy + balanced) / 2


def tune(probabilities_list, y_true, classes):
    """Finds model weights, then a bonus per genre, by trying values one at a time."""
    weights = [1.0] * len(probabilities_list)
    bonus = np.zeros(len(classes))
    best = score(y_true, combine(probabilities_list, weights, bonus), classes)

    # Two passes: change one weight (or bonus) at a time and keep it if the score improves
    for repeat in range(2):
        for model_number in range(len(weights)):
            for weight in WEIGHT_STEPS:
                trial_weights = list(weights)
                trial_weights[model_number] = weight
                if sum(trial_weights) == 0:
                    continue
                trial = score(y_true, combine(probabilities_list, trial_weights, bonus), classes)
                if trial > best:
                    best = trial
                    weights = trial_weights
        for genre_number in range(len(classes)):
            for value in BONUS_STEPS:
                trial_bonus = bonus.copy()
                trial_bonus[genre_number] = value
                trial = score(y_true, combine(probabilities_list, weights, trial_bonus), classes)
                if trial > best:
                    best = trial
                    bonus = trial_bonus
    return weights, bonus


def main():
    data = pd.read_pickle(CACHE_FILE)
    validation = data['validation']
    y_valid = validation['tag'].to_numpy()

    # --- Step 1: CPU model ---
    train_tfidf_model(data)

    # --- Step 2: Load every model ---
    names, classes, validation_list, test_list = load_all_models()
    for name, probabilities in zip(names, validation_list):
        prediction = classes[probabilities.argmax(axis=1)]
        print(f'{name:35s} accuracy {(prediction == y_valid).mean():.4f} '
              f'| balanced {balanced_accuracy_score(y_valid, prediction):.4f}')

    # --- Step 3: Tune on half A of validation, check on half B ---
    random_generator = np.random.default_rng(RANDOM_STATE)
    in_half_a = random_generator.random(len(y_valid)) < 0.5
    half_a = []
    half_b = []
    for probabilities in validation_list:
        half_a.append(probabilities[in_half_a])
        half_b.append(probabilities[~in_half_a])
    weights, bonus = tune(half_a, y_valid[in_half_a], classes)
    check_scores = combine(half_b, weights, bonus)
    check_prediction = classes[check_scores.argmax(axis=1)]
    honest_metrics = compute_metrics(y_valid[~in_half_a], check_prediction)
    honest_metrics['balanced_accuracy'] = float(
        balanced_accuracy_score(y_valid[~in_half_a], check_prediction))
    print('Ensemble on the half it was NOT tuned on:')
    print(json.dumps(honest_metrics, indent=2))
    print(classification_report(y_valid[~in_half_a], check_prediction, zero_division=0))

    # --- Step 4: Tune again on all validation songs and predict the test songs ---
    weights, bonus = tune(validation_list, y_valid, classes)
    test_prediction = classes[combine(test_list, weights, bonus).argmax(axis=1)]
    test_ids = np.load(RESULTS_FOLDER / f'{names[0]}.npz', allow_pickle=True)['test_ids']
    submission = pd.DataFrame({'id': test_ids, 'tag': test_prediction})
    submission.to_csv(SUBMISSION_FILE, index=False)
    print(f'Saved {len(submission):,} predictions to {SUBMISSION_FILE}')

    report = {
        'models': names,
        'weights': dict(zip(names, weights)),
        'genre_bonus': dict(zip([str(genre) for genre in classes], bonus.tolist())),
        'metrics_on_untuned_half': honest_metrics,
        'test_genre_counts': submission['tag'].value_counts().to_dict(),
    }
    with open(RESULTS_FOLDER / 'ensemble.json', 'w', encoding='utf-8') as report_file:
        json.dump(report, report_file, indent=2)


if __name__ == '__main__':
    main()

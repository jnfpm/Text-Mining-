# Overnight experiments - fine-tunes RoBERTa models on the GPU, one after another
#
# How to run (from the project folder):
#     Windows: .venv\Scripts\python.exe overnight_experiments.py
#     macOS:   .venv/bin/python overnight_experiments.py
#
# The list of experiments is read from experiments_queue.json before each new
# experiment, so experiments can be added or changed while the script runs.
# For every experiment we save:
#     reports/overnight/<name>.json  -> settings, accuracy, F1 per genre
#     reports/overnight/<name>.npz   -> predicted probabilities (validation + test),
#                                       used later by ensemble.py to combine models
# Only the lyrics are used: artist, year, title and features are never given to the models.

import ctypes
import json
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report

from classification_model import ClassificationModel, compute_metrics
from config import PREPROCESSING, RUN
from models.neural_network import NeuralNetworkClassifier
from preprocessing_pipeline import PreprocessingPipeline
from tools.datasets import training_keep_mask

# --- Settings ---
QUEUE_FILE = Path('experiments_queue.json')
RESULTS_FOLDER = Path('reports') / 'overnight'
CACHE_FILE = Path('data') / 'cache' / 'lyrics_only_cleaned.pkl'
STOP_HOUR = 6            # do not start an experiment that would end after 06:00

# Best cleaning options found by the earlier search (lyrics only)
CLEANING = dict(PREPROCESSING)
CLEANING['lowercase'] = False             # RoBERTa knows upper and lower case
CLEANING['remove_repeated_lines'] = True  # repeated chorus lines waste tokens
CLEANING['remove_section_headers'] = False


def keep_computer_awake():
    """Asks Windows not to sleep while this script runs (does nothing on macOS)."""
    if sys.platform != 'win32':
        return
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    print('Windows will not go to sleep while the experiments run.')


def hours_until_stop():
    """Returns how many hours are left until STOP_HOUR (the next morning)."""
    now = datetime.now()
    stop = now.replace(hour=STOP_HOUR, minute=0, second=0, microsecond=0)
    if stop < now:
        stop = stop + timedelta(days=1)   # 06:00 has passed today, so use tomorrow
    return (stop - now).total_seconds() / 3600


def load_clean_data():
    """Loads the songs, makes the train/validation split and cleans the lyrics.

    Cleaning takes a few minutes, so the result is saved to CACHE_FILE
    and loaded from there the next time.
    """
    if CACHE_FILE.exists():
        print(f'Loading cleaned lyrics from {CACHE_FILE}')
        return pd.read_pickle(CACHE_FILE)

    experiment = ClassificationModel(model=None,
                                     validation_size=RUN['validation_size'],
                                     random_state=RUN['random_state'])
    train, training, validation, test, template = experiment.load_data(RUN['data_dir'])

    cleaner = PreprocessingPipeline(**CLEANING)
    data = {}
    data['training'] = cleaner.transform(training[['id', 'lyrics', 'tag']])
    data['validation'] = cleaner.transform(validation[['id', 'lyrics', 'tag']])
    data['test'] = cleaner.transform(test[['id', 'lyrics']])

    # Drop repeated songs from the training rows only (same idea as remove_duplicates)
    keep = training_keep_mask(data['training'], data['training']['tag'])
    data['training'] = data['training'][keep]
    print(f"Training songs after removing duplicates: {len(data['training']):,}")

    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(data, CACHE_FILE)
    return data


def read_queue():
    """Reads the list of experiments from QUEUE_FILE."""
    with open(QUEUE_FILE, encoding='utf-8') as queue_file:
        return json.load(queue_file)


def run_experiment(experiment, data):
    """Trains one model, prints its scores and saves the results."""
    name = experiment['name']
    started = time.time()
    print(f'\n=== {name} ({datetime.now():%H:%M}) ===', flush=True)
    print(json.dumps(experiment['parameters'], indent=2))

    training = data['training']
    validation = data['validation']
    test = data['test']
    model = NeuralNetworkClassifier(**experiment['parameters'])
    model.fit(training['lyrics_processed'], training['tag'].to_numpy())

    # Probabilities for every genre, so models can be averaged later
    validation_probabilities = model.predict_proba(validation['lyrics_processed'])
    test_probabilities = model.predict_proba(test['lyrics_processed'])
    classes = np.array(model.classes_)
    validation_prediction = classes[validation_probabilities.argmax(axis=1)]

    metrics = compute_metrics(validation['tag'], validation_prediction)
    metrics['balanced_accuracy'] = float(
        balanced_accuracy_score(validation['tag'], validation_prediction))
    report = classification_report(validation['tag'], validation_prediction,
                                   output_dict=True, zero_division=0)
    print(classification_report(validation['tag'], validation_prediction, zero_division=0))

    result = {
        'name': name,
        'parameters': experiment['parameters'],
        'metrics': metrics,
        'f1_per_genre': {genre: report[genre]['f1-score'] for genre in classes},
        'training_songs': len(training),
        'validation_songs': len(validation),
        'hours': round((time.time() - started) / 3600, 2),
        'finished_at': f'{datetime.now():%Y-%m-%d %H:%M}',
    }
    result['history'] = model.history_

    with open(RESULTS_FOLDER / f'{name}.json', 'w', encoding='utf-8') as result_file:
        json.dump(result, result_file, indent=2)
    np.savez_compressed(RESULTS_FOLDER / f'{name}.npz',
                        classes=classes,
                        validation_ids=validation['id'].to_numpy(),
                        validation_probabilities=validation_probabilities,
                        test_ids=test['id'].to_numpy(),
                        test_probabilities=test_probabilities)
    print(f"{name}: accuracy {metrics['accuracy']:.4f} | f1_macro {metrics['f1_macro']:.4f} "
          f"| balanced accuracy {metrics['balanced_accuracy']:.4f} | {result['hours']} h", flush=True)


def main():
    keep_computer_awake()
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    data = load_clean_data()
    print(f"Training: {len(data['training']):,} | validation: {len(data['validation']):,} "
          f"| test: {len(data['test']):,}")

    # Keep going until every experiment in the queue is done (or skipped)
    while True:
        next_experiment = None
        for experiment in read_queue():
            already_done = (RESULTS_FOLDER / f"{experiment['name']}.json").exists()
            failed_before = (RESULTS_FOLDER / f"{experiment['name']}.error.txt").exists()
            if already_done or failed_before:
                continue
            if experiment['hours'] > hours_until_stop():
                print(f"Skipping {experiment['name']}: needs {experiment['hours']} h, "
                      f"only {hours_until_stop():.1f} h left before {STOP_HOUR}:00")
                continue
            next_experiment = experiment
            break

        if next_experiment is None:
            print('No more experiments to run.')
            break

        # One failed experiment (for example out of GPU memory) must not stop the night
        try:
            run_experiment(next_experiment, data)
        except Exception:
            error_text = traceback.format_exc()
            print(error_text, flush=True)
            error_file = RESULTS_FOLDER / f"{next_experiment['name']}.error.txt"
            error_file.write_text(error_text, encoding='utf-8')


if __name__ == '__main__':
    main()

# Hyperparameter search - finds the best settings with Optuna
#
# Two search methods, so their results can be compared:
#   hyperband: random settings, but bad trials are stopped early (pruned).
#              Every trial first trains on 1/9 of the training songs, then on 1/3,
#              then on all of them. After each step Optuna compares the trial with
#              the others and stops the weak ones, so the time goes to promising settings.
#   tpe:       Tree-structured Parzen Estimator. Learns from the finished trials which
#              settings look good and picks the next settings near them. No early stopping.
#
# The settings that can be searched (cleaning options + model options) are in
# config.SEARCH_SPACES. Every trial, the best settings, the seed, the metrics and the
# probabilities of the best model are saved in reports/search/.

import json
import shutil
import time
from pathlib import Path

import numpy as np
import optuna
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from classification_model import compute_metrics, save_submission
from config import NATURAL_TEXT, SEARCH
from overnight_experiments import keep_computer_awake

SEARCH_FOLDER = Path('reports') / 'search'
TRIALS_FOLDER = SEARCH_FOLDER / 'trials'   # probabilities of every finished trial (to average later)
DATA_FRACTIONS = [1 / 9, 1 / 3, 1.0]   # Hyperband steps: share of training songs used
SEARCH_METRIC = SEARCH['metric']       # accuracy would favour the big genres (pop, rap)


def score_model(pipeline, X, y):
    """Returns the metrics dictionary (accuracy, F1 scores, balanced accuracy) of a fitted pipeline."""
    prediction = pipeline.predict(X)
    metrics = compute_metrics(y, prediction)
    metrics['balanced_accuracy'] = float(balanced_accuracy_score(y, prediction))
    return metrics


def take_fraction(X, y, fraction, random_state):
    """Returns a smaller training set with the same share of each genre."""
    if fraction >= 1.0:
        return X, y
    X_part, _, y_part, _ = train_test_split(X, y, train_size=fraction, stratify=y,
                                            random_state=random_state)
    return X_part, y_part


def choose_settings(trial, search_space):
    """Asks Optuna to pick one value for every setting in the search space.

    Optuna can only store simple values, so it picks the position of the value in the list.
    """
    settings = {}
    for name, values in search_space.items():
        position = trial.suggest_categorical(name, list(range(len(values))))
        settings[name] = values[position]

    # RoBERTa embeddings need natural text: no stopword removal, punctuation removal or stemming
    if settings.get('features__text__embedding') == 'roberta':
        settings.update(NATURAL_TEXT)
    return settings


class Search:
    """Runs one Optuna study and saves everything about it."""

    def __init__(self, experiment, model_name, method, search_space, data, random_state=39):
        self.experiment = experiment
        self.model_name = model_name
        self.method = method                # 'hyperband' or 'tpe'
        self.search_space = search_space
        self.data = data                    # (train, training, validation, test, template)
        self.random_state = random_state
        self.trials = []                    # one record per trial, saved to the json file
        self.best_score = -1.0
        self.best = None
        self.started = time.time()
        self.file_name = f'{model_name}_{method}'
        SEARCH_FOLDER.mkdir(parents=True, exist_ok=True)

    def objective(self, trial):
        """Trains one set of settings and returns its validation score (SEARCH_METRIC)."""
        train, training, validation, test, template = self.data
        X_train = training.drop(columns='tag')
        y_train = training['tag'].to_numpy()
        X_valid = validation.drop(columns='tag')
        y_valid = validation['tag'].to_numpy()

        settings = choose_settings(trial, self.search_space)
        record = {'trial': trial.number, 'settings': settings, 'steps': [], 'state': 'complete'}
        print(f'\n--- Trial {trial.number}: {settings}', flush=True)
        trial_started = time.time()

        # TPE trains once on all songs; Hyperband trains on 1/9, 1/3, then all songs
        if self.method == 'hyperband':
            fractions = DATA_FRACTIONS
        else:
            fractions = [1.0]

        for step, fraction in enumerate(fractions):
            X_part, y_part = take_fraction(X_train, y_train, fraction, self.random_state)
            pipeline = self.experiment.build_pipeline()
            pipeline.set_params(**settings)
            pipeline.fit(X_part, y_part)
            metrics = score_model(pipeline, X_valid, y_valid)
            record['steps'].append({'training_songs': len(y_part), 'metrics': metrics})
            print(f"    step {step + 1}/{len(fractions)} | {len(y_part):,} songs | "
                  f"accuracy {metrics['accuracy']:.4f} | f1_macro {metrics['f1_macro']:.4f}",
                  flush=True)

            trial.report(metrics[SEARCH_METRIC], step)
            if trial.should_prune():
                record['state'] = 'pruned'
                record['seconds'] = round(time.time() - trial_started)
                self.trials.append(record)
                self.save_report()
                raise optuna.TrialPruned()

        trial_file = self.save_probabilities(trial.number, pipeline)
        record['seconds'] = round(time.time() - trial_started)
        self.trials.append(record)
        if metrics[SEARCH_METRIC] > self.best_score:
            self.best_score = metrics[SEARCH_METRIC]
            self.save_best(trial.number, settings, pipeline, metrics, trial_file)
        self.save_report()
        return metrics[SEARCH_METRIC]

    def save_probabilities(self, trial_number, pipeline):
        """Saves the validation and test probabilities of one finished trial.

        returns the file name, or None if the model has no probabilities
        """
        if not hasattr(pipeline, 'predict_proba'):
            return None
        train, training, validation, test, template = self.data
        TRIALS_FOLDER.mkdir(parents=True, exist_ok=True)
        trial_file = TRIALS_FOLDER / f'{self.file_name}_trial{trial_number}.npz'
        np.savez_compressed(trial_file,
                            classes=pipeline.classes_,
                            validation_ids=validation['id'].to_numpy(),
                            validation_probabilities=pipeline.predict_proba(validation.drop(columns='tag')),
                            test_ids=test['id'].to_numpy(),
                            test_probabilities=pipeline.predict_proba(test))
        return trial_file

    def save_best(self, trial_number, settings, pipeline, metrics, trial_file):
        """Saves the probabilities and the submission of the best model so far."""
        train, training, validation, test, template = self.data
        X_valid = validation.drop(columns='tag')
        prediction = pipeline.predict(X_valid)
        self.best = {
            'trial': trial_number,
            'settings': settings,
            'metrics': metrics,
            'classification_report': classification_report(
                validation['tag'], prediction, output_dict=True, zero_division=0),
            'preprocessing': pipeline.named_steps['preprocessing'].get_params(),
            'features': pipeline.named_steps['features'].get_params(),
            'classifier': pipeline.named_steps['classifier'].get_params(),
        }
        # The trial's probabilities are already saved: copy them instead of predicting again
        if trial_file is not None:
            shutil.copy(trial_file, SEARCH_FOLDER / f'{self.file_name}_best.npz')
        save_submission(pipeline, test, template,
                        SEARCH_FOLDER / f'{self.file_name}_submission.csv', 'data')

    def save_report(self):
        """Writes every trial and the best settings to reports/search/<model>_<method>.json."""
        report = {
            'model': self.model_name,
            'method': self.method,
            'seed': self.random_state,
            'metric': SEARCH_METRIC,
            'search_space': self.search_space,
            'hours': round((time.time() - self.started) / 3600, 2),
            'number_of_trials': len(self.trials),
            'best': self.best,
            'trials': self.trials,
        }
        with open(SEARCH_FOLDER / f'{self.file_name}.json', 'w', encoding='utf-8') as report_file:
            json.dump(report, report_file, indent=2, default=str)


def run_search(experiment, model_name, method, search_space, data_dir,
               number_of_trials, timeout_hours, sample_size=None):
    """Runs a Hyperband or TPE search and returns the best settings."""
    keep_computer_awake()     # long searches run unattended: Windows must not sleep
    data = experiment.load_data(data_dir, sample_size)
    seed = experiment.random_state

    if method == 'hyperband':
        # Hyperband picks settings at random and prunes with 3 steps (1/9, 1/3, all songs)
        sampler = optuna.samplers.RandomSampler(seed=seed)
        pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=len(DATA_FRACTIONS),
                                                reduction_factor=3)
    elif method == 'tpe':
        # Other seed than Hyperband, or its first random trials copy Hyperband's ones.
        # TPE starts learning after 5 random trials (10 is too many for slow RoBERTa trials).
        sampler = optuna.samplers.TPESampler(seed=seed + 1, n_startup_trials=5)
        pruner = optuna.pruners.NopPruner()     # TPE: no early stopping
    else:
        raise ValueError("method must be 'hyperband' or 'tpe'.")

    search = Search(experiment, model_name, method, search_space, data, seed)
    study = optuna.create_study(direction='maximize', sampler=sampler, pruner=pruner)
    timeout_seconds = None
    if timeout_hours:
        timeout_seconds = timeout_hours * 3600
    # catch=RuntimeError: one trial running out of GPU memory must not stop the whole search
    study.optimize(search.objective, n_trials=number_of_trials, timeout=timeout_seconds,
                   catch=(RuntimeError,))

    if search.best is None:
        print('No trial finished, so there is no best model.')
        return None
    print(f'\nBest trial: {search.best["trial"]} | {SEARCH_METRIC} {search.best_score:.4f}')
    print(f'Best settings: {search.best["settings"]}')
    print(f'Saved everything to {SEARCH_FOLDER / search.file_name}.json')
    return search.best

# Check stack - one stack with the best RoBERTa, scored with every combiner
#
# How to run (from the project folder):
#     Windows: .venv\Scripts\python.exe -m experiments.check_stack
#     macOS:   .venv/bin/python -m experiments.check_stack
#     (add 'quick' at the end for a 2-minute test on 1,500 songs)
#
# The main voter is the best RoBERTa of the searches (reports/search/roberta_*.json).
# The voters are trained once; then every combiner (confidence, stacker, balanced
# stacker, ...) is fitted on the same voter outputs and scored on the validation songs,
# without and with the per-genre bias (tuned for F1 macro on the combiner's songs).
# There is no retrain on all songs and no submission: this run only checks the scores.

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from classification_model import ClassificationModel
from config import MODEL_PARAMETERS, PREPROCESSING, RUN, SEARCH
from models import get_model
from models.neural_network import split_table
from models.stack import COMBINERS, tune_genre_bias
from tools.keep_awake import keep_computer_awake
from preprocessing_pipeline import PreprocessingPipeline
from experiments.run_gpu import load_best_roberta_settings
from experiments.stack_experiments import all_metrics

OUTPUT_FOLDER = Path('reports') / 'search'
VOTER_NAMES = ['roberta', 'tfidf', 'knn', 'clusters']


def build_experiment(is_quick):
    """Returns the ClassificationModel with the balanced stack and the best cleaning settings."""
    preprocessing_settings = dict(PREPROCESSING)
    roberta_settings = dict(MODEL_PARAMETERS['roberta'])
    remove_duplicates = RUN['remove_duplicates']
    # Search settings look like 'preprocessing__lowercase' or 'classifier__learning_rate'
    for name, value in load_best_roberta_settings().items():
        if name.startswith('preprocessing__'):
            preprocessing_settings[name.replace('preprocessing__', '')] = value
        elif name.startswith('classifier__'):
            roberta_settings[name.replace('classifier__', '')] = value
        elif name == 'remove_duplicates':
            remove_duplicates = value
    if is_quick:
        roberta_settings.update({'model_name': 'distilroberta-base', 'max_length': 64,
                                 'max_epochs': 1})
    print(f'RoBERTa settings: {roberta_settings}', flush=True)

    stack_settings = dict(MODEL_PARAMETERS['stack'])
    stack_settings['main_model'] = 'roberta'
    stack_settings['main_parameters'] = roberta_settings
    experiment = ClassificationModel(
        model=get_model('stack', **stack_settings),
        preprocessing=PreprocessingPipeline(**preprocessing_settings),
        remove_duplicates=remove_duplicates,
        validation_size=RUN['validation_size'],
        random_state=RUN['random_state'],
    )
    return experiment, roberta_settings, preprocessing_settings, stack_settings


def run_stack_check(is_quick=False):
    """Trains the stack once and saves the scores of every combiner, without and with bias."""
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Load the data and train the stack once ---
    experiment, roberta_settings, preprocessing_settings, stack_settings = build_experiment(is_quick)
    sample_size = None
    if is_quick:
        sample_size = 1500
    _, training, validation, _, _ = experiment.load_data(RUN['data_dir'], sample_size)
    pipeline = experiment.build_pipeline()
    pipeline.fit(training.drop(columns='tag'), training['tag'])
    stack = pipeline.named_steps['classifier']

    # --- Step 2: Voter outputs for the validation songs ---
    model_input = validation.drop(columns='tag')
    for step_name, step in pipeline.steps[:-1]:
        model_input = step.transform(model_input)
    texts, numbers = split_table(model_input)
    validation_probabilities = stack.voter_outputs(np.array(texts, dtype=object))
    y_valid = validation['tag'].to_numpy()

    # --- Step 3: Score each voter alone and every combiner ---
    results = {}
    for voter_number, voter_name in enumerate(VOTER_NAMES):
        prediction = stack.classes_[validation_probabilities[voter_number].argmax(axis=1)]
        results[f'{voter_name} alone'] = all_metrics(y_valid, prediction)
    combiner_probabilities, combiner_numbers, combiner_y = stack.combiner_inputs_
    for combiner_name, combiner_class in COMBINERS.items():
        combiner = combiner_class().fit(combiner_probabilities, combiner_numbers,
                                        combiner_y, stack.classes_)
        prediction = combiner.predict(validation_probabilities, numbers)
        results[combiner_name] = all_metrics(y_valid, prediction)
        if not hasattr(combiner, 'predict_proba'):
            continue
        # The same combiner, with the per-genre bias tuned on the combiner's songs
        bias = tune_genre_bias(combiner.predict_proba(combiner_probabilities, combiner_numbers),
                               combiner_y, stack.classes_)
        probabilities = combiner.predict_proba(validation_probabilities, numbers)
        prediction = stack.classes_[(np.log(probabilities + 1e-9) + bias).argmax(axis=1)]
        results[f'{combiner_name} + bias'] = all_metrics(y_valid, prediction)
        results[f'{combiner_name} + bias']['bias'] = dict(zip(stack.classes_, bias.round(2)))
        if combiner_name == stack_settings['combiner']:
            chosen_prediction = prediction

    print(f'\n{"method":20s} accuracy  f1_macro  rock    rb      country', flush=True)
    for method_name, metrics in results.items():
        genres = metrics['f1_per_genre']
        print(f'{method_name:20s} {metrics["accuracy"]:.4f}    {metrics["f1_macro"]:.4f}    '
              f'{genres["rock"]:.3f}   {genres["rb"]:.3f}   {genres["country"]:.3f}', flush=True)

    # --- Step 4: Save settings, scores, confusion matrix and probabilities ---
    best_method = 'roberta alone'
    for method_name in results:
        if results[method_name][SEARCH['metric']] > results[best_method][SEARCH['metric']]:
            best_method = method_name
    print(f"Best {SEARCH['metric']}: {best_method}", flush=True)
    matrix = confusion_matrix(y_valid, chosen_prediction, labels=stack.classes_)
    report = {
        'seed': RUN['random_state'],
        'stack_settings': stack_settings,
        'roberta_settings': roberta_settings,
        'preprocessing': preprocessing_settings,
        'results': results,
        'best_by_accuracy': best_method,
        'confusion_matrix_chosen_combiner_with_bias': {'genres': list(stack.classes_),
                                        'rows_true_columns_predicted': matrix.tolist()},
    }
    file_name = 'stack_check'
    if is_quick:
        file_name = 'stack_check_quick'
    with open(OUTPUT_FOLDER / f'{file_name}.json', 'w', encoding='utf-8') as json_file:
        json.dump(report, json_file, indent=2, default=str)
    arrays = {'classes': stack.classes_, 'validation_ids': validation['id'].to_numpy(),
              'y_valid': y_valid}
    for voter_number, voter_name in enumerate(VOTER_NAMES):
        arrays[voter_name] = validation_probabilities[voter_number]
    np.savez_compressed(OUTPUT_FOLDER / f'{file_name}.npz', **arrays)
    print(f'Saved everything to {OUTPUT_FOLDER / file_name}.json', flush=True)


if __name__ == '__main__':
    keep_computer_awake()
    run_stack_check(len(sys.argv) > 1 and sys.argv[1] == 'quick')

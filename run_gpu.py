# Run GPU - runs a list of long searches one after another (e.g. over a weekend)
#
# How to run (from the project folder):
#     Windows: .venv\Scripts\python.exe run_gpu.py weekend
#     macOS:   .venv/bin/python run_gpu.py weekend
#     (or 'afternoon' instead of 'weekend' for the short plan)
#
# Each line of a plan is one search: (model, method, hours).
# The hours are a time limit: the search stops starting new trials after it.
# The trial that is running at that moment still finishes, so leave some spare time.
# Results go to reports/search/<model>_<method>.json (+ probabilities and submission).
#
# A ('stack', ...) line trains the stack once, with the best RoBERTa settings the
# searches before it found as its main voter (report in reports/runs/).

import json
import os
import sys
import traceback
from pathlib import Path

# Quiet, offline-safe Hugging Face setup (the models are already downloaded)
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

# Progress bars use block characters: never let the console encoding crash the run
for stream in [sys.stdout, sys.stderr]:
    try:
        stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

from classification_model import ClassificationModel, main
from config import MODEL_PARAMETERS, PREPROCESSING, RUN
from models import get_model
from overnight_experiments import keep_computer_awake
from preprocessing_pipeline import PreprocessingPipeline

SEARCH_FOLDER = Path('reports') / 'search'

# Hyperband and TPE always get the same time, so they can be compared
PLANS = {
    # About 3 h 10 min: only the MLP, because one RoBERTa trial takes 1-1.5 h.
    # 2 h 24 min of searching + up to ~45 min for the last trials to finish.
    'afternoon': [
        ('neural_network', 'hyperband', 1.2),
        ('neural_network', 'tpe', 1.2),
    ],
    # About 16 hours: fine-tuned RoBERTa, every combination of whole song / start+end,
    # 256 / 512 tokens, number columns on/off, cleaning and model settings
    # (4 h + 4 h, ~1 h each for the last trial), then the stack with the best RoBERTa
    # (it trains RoBERTa twice: once to score it, once on all songs, ~4-6 h).
    'overnight': [
        ('roberta', 'hyperband', 4),
        ('roberta', 'tpe', 4),
        ('stack', 'none', 0),
    ],
    # About 44 hours, ends with one stack run using the winners in config.py
    'weekend': [
        ('neural_network', 'hyperband', 4),
        ('neural_network', 'tpe', 4),
        ('roberta', 'hyperband', 16),
        ('roberta', 'tpe', 16),
        ('stack', 'none', 0),
    ],
}
TRIALS_LIMIT = 1000     # high on purpose: the hours decide when each search stops


def load_best_roberta_settings():
    """Returns the settings of the best RoBERTa trial of the Hyperband and TPE searches.

    returns an empty dict if no RoBERTa search has finished a trial yet
    """
    best_settings = {}
    best_accuracy = -1.0
    for method in ['hyperband', 'tpe']:
        report_file = SEARCH_FOLDER / f'roberta_{method}.json'
        if not report_file.exists():
            continue
        with open(report_file, encoding='utf-8') as json_file:
            report = json.load(json_file)
        if report['best'] is None:
            continue
        accuracy = report['best']['metrics']['accuracy']
        print(f'Best RoBERTa with {method}: accuracy {accuracy:.4f}', flush=True)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_settings = report['best']['settings']
    return best_settings


def run_stack_with_best_roberta():
    """Trains the stack once, with the best RoBERTa found so far as its main voter."""
    settings = load_best_roberta_settings()
    preprocessing_settings = dict(PREPROCESSING)
    roberta_settings = dict(MODEL_PARAMETERS['roberta'])
    remove_duplicates = RUN['remove_duplicates']

    # Search settings look like 'preprocessing__lowercase' or 'classifier__learning_rate'
    for name, value in settings.items():
        if name.startswith('preprocessing__'):
            preprocessing_settings[name.replace('preprocessing__', '')] = value
        elif name.startswith('classifier__'):
            roberta_settings[name.replace('classifier__', '')] = value
        elif name == 'remove_duplicates':
            remove_duplicates = value
    print(f'Stack main voter (RoBERTa) settings: {roberta_settings}', flush=True)
    print(f'Stack preprocessing: {preprocessing_settings}', flush=True)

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
    experiment.run(RUN['data_dir'], 'data/submission_stack.csv', None, RUN['report_dir'])


if __name__ == '__main__':
    import torch

    if not torch.cuda.is_available():
        sys.exit('CUDA is not available. Run this with .venv\\Scripts\\python.exe '
                 '(PyTorch CUDA build), not the system Python.')
    print(f'Using GPU: {torch.cuda.get_device_name(0)}', flush=True)
    keep_computer_awake()     # the whole plan runs unattended: Windows must not sleep

    # Pick the plan from the command line (weekend if nothing is given)
    plan_name = 'weekend'
    if len(sys.argv) > 1:
        plan_name = sys.argv[1]
    if plan_name not in PLANS:
        sys.exit(f'Unknown plan {plan_name}. Choose one of: {list(PLANS)}')
    print(f'Plan: {plan_name}', flush=True)

    for model_name, method, hours in PLANS[plan_name]:
        print(f'\n========== {model_name} | {method} | {hours} h ==========', flush=True)
        # One search crashing must not stop the rest of the weekend
        try:
            if model_name == 'stack':
                run_stack_with_best_roberta()
            else:
                main(['--model', model_name, '--search', method, '--trials', str(TRIALS_LIMIT),
                      '--timeout-hours', str(hours)])
        except Exception:
            traceback.print_exc()
            print(f'{model_name} {method} failed, going on with the next search.', flush=True)

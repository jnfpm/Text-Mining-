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

import os
import sys
import traceback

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

from classification_model import main

# Hyperband and TPE always get the same time, so they can be compared
PLANS = {
    # About 3 h 10 min: only the MLP, because one RoBERTa trial takes 1-1.5 h.
    # 2 h 24 min of searching + up to ~45 min for the last trials to finish.
    'afternoon': [
        ('neural_network', 'hyperband', 1.2),
        ('neural_network', 'tpe', 1.2),
    ],
    # About 11 hours: fine-tuned RoBERTa, every combination of whole song / start+end,
    # 256 / 512 tokens, number columns on/off, cleaning and model settings.
    # One RoBERTa trial takes 1-3 h, so leave ~1 h for the last trial of each search.
    'overnight': [
        ('roberta', 'hyperband', 5),
        ('roberta', 'tpe', 5),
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


if __name__ == '__main__':
    import torch

    if not torch.cuda.is_available():
        sys.exit('CUDA is not available. Run this with .venv\\Scripts\\python.exe '
                 '(PyTorch CUDA build), not the system Python.')
    print(f'Using GPU: {torch.cuda.get_device_name(0)}', flush=True)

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
            main(['--model', model_name, '--search', method, '--trials', str(TRIALS_LIMIT),
                  '--timeout-hours', str(hours)])
        except Exception:
            traceback.print_exc()
            print(f'{model_name} {method} failed, going on with the next search.', flush=True)

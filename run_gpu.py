# Run GPU - runs a list of long searches one after another (e.g. over a weekend)
#
# How to run (from the project folder):
#     Windows: .venv\Scripts\python.exe run_gpu.py
#     macOS:   .venv/bin/python run_gpu.py
#
# Each line of SEARCH_PLAN is one search: (model, method, hours).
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

# Weekend plan (about 44 hours): Hyperband and TPE get the same time, so they can be compared
SEARCH_PLAN = [
    ('neural_network', 'hyperband', 4),
    ('neural_network', 'tpe', 4),
    ('roberta', 'hyperband', 16),
    ('roberta', 'tpe', 16),
]
TRIALS_LIMIT = 1000     # high on purpose: the hours decide when each search stops


if __name__ == '__main__':
    import torch

    if not torch.cuda.is_available():
        sys.exit('CUDA is not available. Run this with .venv\\Scripts\\python.exe '
                 '(PyTorch CUDA build), not the system Python.')
    print(f'Using GPU: {torch.cuda.get_device_name(0)}', flush=True)

    for model_name, method, hours in SEARCH_PLAN:
        print(f'\n========== {model_name} | {method} | {hours} h ==========', flush=True)
        # One search crashing must not stop the rest of the weekend
        try:
            main(['--model', model_name, '--search', method, '--trials', str(TRIALS_LIMIT),
                  '--timeout-hours', str(hours)])
        except Exception:
            traceback.print_exc()
            print(f'{model_name} {method} failed, going on with the next search.', flush=True)

    # Finally one stack run with the winners already in config.py
    print('\n========== stack ==========', flush=True)
    main(['--model', 'stack', '--search', 'none', '--output', 'data/submission_stack.csv'])

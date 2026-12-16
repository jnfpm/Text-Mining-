# Final submission checklist

Branch `cicero_mudancas_finais` from 077bd77. Deadline 17:00 Lisbon.
Keep the original weights, submission and previous ZIP intact. No full retraining or new search.

## Protect the experiment
- [x] Branch from updated main and record the plan
- [x] Freeze reference IDs, classes, input hashes, checkpoint, settings and decision rule
- [x] Validate split, cached scores and ID alignment, including negative tests
- [x] Isolate demo and evaluation output from full artifacts
- [x] Support offline inference and document supplied assets
- [x] Save best checkpoints, track incomplete trials and share deadlines

## Classification and presentation
- [x] Separate historical ModernBERT, current RoBERTa, pilot and validation claims
- [x] Correct comments, Markdown, conclusions and genre adjustment reporting
- [x] Remove micro and weighted F1, add normalized confusion and grouped 95% intervals
- [x] Report recorded training loss, final validation loss and comparable demo curves
- [x] Explain both genuine songs with attention, Shapley and deletion, audit edit exposure
- [x] Report token coverage and performance by truncation

## Architecture
- [x] Share data, preprocessing, training, search and evaluation across CLI and notebook
- [x] Test explicit annotation strategies and preserve fitted cleaner
- [x] Narrow future search and preserve historical trials
- [x] Remove obsolete helpers and dependencies, preserve sentiment and archive
- [x] Untrack .venv and verify local Python

## Release
- [x] Experimental Run All on 0.0001 (0.01%) and 0.01 (1%)
- [x] Synchronize professor copy and execute full saved-model Run All
- [x] Verify checkpoint hash, 0.622055 macro F1 and all 33,742 submission labels
- [ ] Build and verify a separate ZIP
- [ ] Commit branch changes

Defer further TF-IDF experiments until after acceptance.

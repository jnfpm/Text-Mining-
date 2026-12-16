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
- [x] Build and verify a separate ZIP
- [x] Commit branch changes

Defer further TF-IDF experiments until after acceptance.

## Verification on 16 December 2026

- Both experimental notebook runs completed from fresh kernels. The 0.01% smoke test used only three validation rows and skipped unsupported diagnostics. The 1% demonstration used 1,076 training songs, 269 validation songs and 337 test songs.
- The full professor notebook ran on CPU with an empty Hugging Face cache in about 7.5 minutes. The original weights were unchanged. All 26,908 cleaned validation texts matched the old cleaner.
- Full macro F1 was 0.622055 with a grouped 95% interval of 0.610748 to 0.632880. The attempted rule scored 0.621923. Only epoch 3 validation loss was recoverable (1.08414).
- Both genuine cases matched their saved predictions. All 33,742 labels matched the original submission by ID.
- Preprocessing reproduced all table values without a Genius key. Windows CSV line endings are accepted. EDA and sentiment retained the team's outputs and were not re-executed.
- The separate reports/Text-Mining-Final.zip contains 250 files. Extracted replay, live inference for both cases and eight unit tests passed using the local environment. A clean dependency installation was not tested.
- No new full training or hyperparameter search was launched. An interrupted future trial was tested with a mock.
- Branch commits 2dc639b and 0a43c0d contain the environment cleanup and implementation respectively.

## Contribution analysis (16 December, after the review summary)

- [x] Same-split TF-IDF baseline ported to `classification/tfidf_baseline.py`; rerun reproduced the saved predictions exactly (word 0.5345, character 0.5212)
- [x] `classification/contributions.py` recomputes every comparison from saved predictions into `data/final_model/contributions.json` (RoBERTa vs TF-IDF +0.0829, paired 95% interval 0.0723 to 0.0931; stack +0.0066)
- [x] Section 11 "What each approach contributes" (evidence ledger, component table with reasons and limits, figure) in both classification notebooks; conclusion renumbered to 12
- [x] `REVIEW_NOTES.md` for the preprocessing, sentiment and EDA authors; their notebooks unchanged
- [x] Professor Run All from a fresh kernel: 0 errors, macro F1 0.622055, all 33,742 labels match, weights hash unchanged
- [x] New `reports/Text-Mining-Final-v2.zip` (255 files); the previous ZIP is kept unchanged

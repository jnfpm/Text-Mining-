# Genre search: findings and where each number comes from

Goal (17 Dec 2026): a model **without neural networks**, simple enough to explain and defend, as
close as possible to 0.65 macro F1 on Kaggle. Starting point: `Notebooks/genre_phrases.ipynb`
(phrases TF-IDF + linear SVM + 16 layout numbers + boosted trees, Kaggle 0.62).

All CV scores below use the same 5-fold stratified split of the 134,967 training songs
(seed 42), so they can be compared with each other. The folds split by song, not by
artist. Kaggle has scored about 0.013 above this CV.

> **Status (18 Dec 2026).** The final model is `notebooks/4_classifier.ipynb`: the preprocessing
> notebook's data, artist names and production credits removed from the lyrics (project integrity, not score),
> character 2-5 TF-IDF, LinearSVC (C=0.1), 8 layout numbers and boosted trees tuned by a small `GridSearchCV`
> (Kaggle 0.6332 for the version without the two cleaning steps). Sections below are the history of how we got
> there: where they call M13 "the best model" (section 8) or say "raw lyrics" or "16 layout numbers", that was
> true at the time; M13 (Kaggle 0.6416) was later rejected as too complex, and the layout numbers went from 16
> to 8 (section 9). All scores here use the raw `train.csv`, so they are close to, but not exactly comparable
> with, the validation scores of the final notebook (`clean_train.csv` / `clean_val.csv`). In section 11 the
> reference trees used 200 trees and the grid 500; with early stopping both stop well before that.

## 1. How to read the numbers

- **SVM score**: macro F1 of the linear SVM alone, on out-of-fold predictions (each song is
  scored by an SVM that never saw it). The same input always gives the same score.
- **Stack score**: macro F1 of the full simple model (SVM scores + 16 layout numbers ->
  boosted trees with inverse-F1 weights). This is the model that goes to Kaggle.
- **Features** (e.g. 1,040,010): the number of different character n-grams the TF-IDF kept,
  which is the number of columns of the matrix. With 2-5 character n-grams, "love you"
  gives "lo", "lov", "love", "love ", "ov", ... Only n-grams found in at least 5 songs
  (`min_df=5`) and in at most 90% of songs (`max_df=0.9`) are kept, up to 1,500,000. When a
  cleaning step changes the text, the count changes (fixing unicode merges variants of the
  same character, so it drops to 988,047). When it stays exactly 1,040,010, the step
  barely changed the text.
- **Noise**: the stack score moves by up to about 0.0015 even when the input does not
  change (section 4). Differences smaller than that are not evidence.

## 2. Which text view? (early research, before the search)

Scripts and logs: `early_research/` (rough exploration code, kept for traceability).
Stack scores were printed by `early_research/stack.py`.

| Text view (alone, linear SVM) | SVM CV macro F1 | Log |
|---|---|---|
| Words + phrases, as in genre_phrases (P) | 0.5490 | log_P.txt |
| Lower-case word 1-2 grams, binary (A) | 0.5436 | log_A.txt |
| Raw case-sensitive tokens (B) | 0.5548 | log_B.txt |
| Text inside [brackets] only (T) | 0.3196 | (console) |
| Character 1-5 n-grams inside words (`char_wb`) | 0.5661-0.5681 | log_cwb.txt |
| **Character 2-5 n-grams on the raw lyrics (C)** | **0.5946** | log_C.txt |

| Stack (5-fold CV) | Plain | With offsets |
|---|---|---|
| genre_phrases recipe: P + 16 layout + trees, inverse-F1 | 0.6132 | 0.6143 |
| Over-engineered original: A + B + 56 features + trees | 0.5936 | 0.6249 |
| **C + 16 layout + trees, inverse-F1 (new model)** | **0.6230** | 0.6260 |
| C + 56 features | 0.5963 | 0.6270 |
| C + 16 layout + all 29 project numbers | 0.6210 | 0.6251 |
| A + B + nearest-neighbour genre votes | 0.5946 | 0.6253 |
| A + B + 40 NMF topics | 0.5931 | 0.6254 |

Conclusion: swapping the word view for character n-grams is the only large gain (+0.010 in the
stack, +0.045 for the SVM) and keeps the model as simple as before.

**Kaggle check**: C + 16 layout + trees scored **0.6365** (plain) and 0.6364 (with offsets).
The over-engineered model scored 0.6348 and genre_phrases 0.62. Offsets were dropped:
no gain on Kaggle.

## 3. Stacker search (30 trials, scikit-learn ParameterSampler)

Log: `stacker_trials.csv`, one JSON per trial in `stacker/`, console output in
`logs/log_stacker_search.txt`. The 7 trials drawn before switching to ParameterSampler are
kept in `stacker/archive_python_random/`.

| Question | Best CV (plain) | Answer |
|---|---|---|
| Reference (16 layout, inverse-F1, 15 leaves, 200 rounds) | 0.6230 | |
| Best trial (+7 project number groups, slower and bigger trees) | 0.6234 | +0.0004, within noise |
| Without the 16 layout numbers | 0.6111 | they matter (-0.012) |
| Weights: inverse-F1 / square-root balanced / none / balanced | 0.6234 / 0.6209 / 0.5923 / 0.5737 | inverse-F1 is best |
| Project numbers (sentiment, emotions, swearing, pronouns, ...) | no gain in any combination | leave them out |

Conclusion: the stacker of genre_phrases is already the right one.

## 4. Noise check

Script: `genre_search/noise_check.py`, output `noise_check.json`.

The "repair Cyrillic e" trial did not change the text (in the project pipeline this step only
runs when unicode fixing is also on). Its SVM scores differ from the raw lyrics by at most
0.000003 and give the same answer on 100% of songs, yet its stack score is 0.6244 instead
of 0.6230. So the stack score alone can move by about 0.0015. From the random and grid
stages on, cleaning steps are judged by the SVM score, which does not have this noise.

## 5. Text search, stage 1: one cleaning step at a time

Log: `text_trials.csv`, one JSON per trial in `text/`, console output in
`logs/log_text_search.txt`. The TF-IDF and SVM settings are fixed (char 2-5, C=0.1); each
trial switches on a single step of the project's `PreprocessingPipeline`.

| Cleaning step alone | Features | SVM | Stack | Same SVM answer as raw | Verdict |
|---|---|---|---|---|---|
| none (raw lyrics) | 1,040,010 | 0.5946 | 0.6230 | 100% | reference |
| fix unicode | 988,047 | 0.5914 | 0.6230 | 95.4% | hurts the SVM: typing habits are a genre signal |
| repair Cyrillic "е" | 1,040,010 | 0.5946 | 0.6244 | 100% | did nothing (needs unicode fixing on) |
| remove snippet notices | 1,039,986 | 0.5946 | 0.6227 | 99.9% | no effect |
| remove [?] markers | 1,038,544 | 0.5943 | 0.6238 | 99.6% | no effect |
| remove section headers | 1,042,434 | 0.5810 | 0.6219 | 88.7% | hurts: [Chorus], [Hook] carry genre information |
| remove performer names | | 0.5932 | 0.6233 | | slightly hurts |
| remove production credits | | 0.5945 | 0.6238 | | no effect |
| remove headers without brackets | | 0.5946 | 0.6233 | | no effect |
| **remove repeated lines** | | **0.5956** | **0.6255** | | **helps (+0.0010 SVM, +0.0025 stack)** |
| lowercase | | 0.5880 | 0.6197 | | hurts: capitalisation habits are a signal |
| shorten elongations | | 0.5946 | 0.6229 | | no effect |
| remove punctuation | | 0.5724 | 0.6150 | | hurts most: punctuation is a strong signal |

Conclusion: only **removing repeated lines** helps. A chorus repeated eight times no longer
dominates the TF-IDF, and the repetition itself is still measured by the 16 layout numbers.
Steps that erase how a song is typed (unicode, case, punctuation, headers) hurt.
Kaggle file for this model: `Downloads/sub_char_no_repeats.csv` (94% of predictions equal to
the 0.6365 file).

## 6. Text search, stage 2: random combinations (ParameterSampler)

Only one step beat the raw lyrics on the SVM score, so there were no combinations of two
or more helpful steps to try; the stage ended without trials.

## 7. Text search, stage 3: grid (ParameterGrid)

On lyrics with repeated lines removed: n-gram range x sublinear TF x C = 24 SVMs.
Stack score (SVM score in brackets):

| N-grams | Sublinear TF | C = 0.05 | C = 0.1 | C = 0.2 |
|---|---|---|---|---|
| 1-5 | on | 0.6245 (0.5899) | 0.6257 (0.5963) | 0.6225 (0.5983) |
| 1-5 | off | 0.6176 (0.5798) | 0.6177 (0.5860) | 0.6179 (0.5886) |
| 2-5 | on | 0.6238 (0.5897) | 0.6251 (0.5956) | 0.6217 (0.5975) |
| 2-5 | off | 0.6172 (0.5799) | 0.6180 (0.5860) | 0.6171 (0.5886) |
| **2-6** | **on** | 0.6248 (0.5906) | **0.6259 (0.5976)** | 0.6232 (0.5993) |
| 2-6 | off | 0.6177 (0.5826) | 0.6187 (0.5891) | 0.6168 (0.5908) |
| 3-6 | on | 0.6228 (0.5885) | 0.6236 (0.5956) | 0.6212 (0.5966) |
| 3-6 | off | 0.6171 (0.5799) | 0.6177 (0.5868) | 0.6165 (0.5889) |

- **Sublinear TF must stay on**: off loses 0.007-0.008 in every row.
- **C = 0.1 is best for the stack** in every row. C = 0.2 gives a better SVM but a worse
  stack, so the SVM score is a good guide for cleaning steps but not for C.
- **N-gram range barely matters** with sublinear on and C = 0.1: 2-6 (0.6259), 1-5 (0.6257)
  and 2-5 (0.6251, repeated: 0.6255 in stage 1) are within the 0.0015 noise. 3-6 is lower
  (0.6236): the 2-character n-grams help.
- The 2-5 / C = 0.1 row repeats the stage 1 trial: the SVM score is identical (0.5956), the
  stack differs by 0.0004, consistent with the noise check.

## 8. Overall conclusion (with Kaggle results, 18 Dec 2026)

| Model | CV stack | Kaggle |
|---|---|---|
| genre_phrases (words + phrases), M07 | 0.6132 | 0.62 |
| Over-engineered stack (2 SVMs + 56 features + offsets) | 0.6249 | 0.6348 |
| Character 2-5, raw lyrics (M04) | 0.6230 | 0.6365 |
| Character 2-5, repeated lines removed (M08) | 0.6255 | 0.6361 |
| Character 2-6, repeated lines removed (best M08) | 0.6259 | not submitted |
| **M13: 70% M08 + 30% genre_phrases (soft vote)** | 0.6268 (classifier/ CV) | **0.6416** |

- Removing repeated lines gained +0.0025 in CV but nothing on Kaggle (-0.0004): a CV gain of
  this size is not reliable on its own.
- **M13 is the best model**: +0.0051 on Kaggle over M04, matching the classifier/ CV, where it
  beat M04 by +0.0057 and won all 5 folds. The character model and the word model make different
  mistakes, so averaging their probabilities helps, while extra views of the same kind
  (NB-SVM, kNN, more bag-of-words models) did not.
- M13 run time: about 15 minutes to train on all songs and write the submission.

## 9. Simplification for the final model (18 Dec 2026, 12:50-13:10)

Goal: remove as much of the model as possible while staying in the 0.63s on Kaggle (about CV 0.617 or more).
Scripts: `genre_search/simplify_stack.py` (results `simplify_stack.csv`, `layout_importance.csv`). Scores are
5-fold CV macro F1, mean of 3 tree seeds, on the raw character 2-5 SVM scores.

| Change | CV macro F1 | Decision |
|---|---|---|
| Raw lyrics instead of removing repeated lines | 0.6224 (Kaggle 0.6365 vs 0.6361) | kept: one step less |
| Default trees instead of 4 tuned settings | 0.6196 (-0.003) | rejected |
| 16 -> 8 layout numbers (ranked by permutation importance), tuned trees | **0.6194 (-0.003)** | **kept** |
| 8 -> 4 layout numbers (default trees) | 0.6114 (-0.006 more) | rejected: would fall below 0.63 on Kaggle |
| 2 / 0 layout numbers (default trees) | 0.6039 / 0.6010 | rejected |
| Smaller character vocabulary (2-4 or 300k n-grams) | not finished | dropped: kept the 2-5 view already confirmed on Kaggle |

The 8 kept layout numbers: punctuated end, non-ASCII share, blank breaks, characters per line, verse markers,
words, repeated line share, distinct word share.

**Final model** (`Notebooks/genre_phrases.ipynb`): raw lyrics -> character 2-5 TF-IDF (sublinear, 1.5M n-grams)
-> LinearSVC (C=0.1, balanced), 3-fold out-of-fold scores -> 6 scores + 8 layout numbers -> boosted trees
(15 leaves, 200 rounds, learning rate 0.08, L2 1) with inverse-F1 weights. Expected Kaggle about 0.633-0.634.

Final run of `Notebooks/genre_phrases.ipynb` (18 Dec, 13:09-13:41, 32.5 minutes; the TF-IDF matrix took 24
minutes because another training job shared the CPU): holdout macro F1 **0.6302** (character SVM alone 0.5999;
the old words-and-phrases notebook scored 0.6212 on the same holdout). Kaggle file `Notebooks/genre_phrases.csv`
(copy: `Downloads/sub_final_simple_8layout.csv`), 95% of its predictions equal to the 0.6365 file.

## 10. Combined cleaning: fix unicode + repair Cyrillic "е" + remove performer names (18 Dec, 14:34-15:00)

Script `genre_search/combo_trial.py`; same final model (character 2-5, C=0.1, 8 layout numbers, tuned trees).
The Cyrillic repair only runs inside the unicode fix, so this is its first real test.

| Input lyrics | SVM alone | Final model (8 layout, 3 seeds) |
|---|---|---|
| Raw (final model) | 0.5946 | **0.6194** |
| Fix unicode + repair Cyrillic + remove performer names | 0.5896 (-0.005) | 0.6183 +- 0.0003 (-0.0011) |

The cleaning lowers the SVM and does not help the final model, so the final model keeps the raw lyrics.
Kaggle file: `Downloads/sub_combo_unicode_cyrillic_performers.csv` (not needed for the decision).

## 11. Tree grid on the final model (18 Dec, `genre_search/tree_grid.py`)

Everything before the trees frozen (raw lyrics, character 2-5, C=0.1 squared hinge L2, 8 layout numbers,
inverse-F1 weights). `ParameterGrid` over learning rate (0.05, 0.08, 0.1) x leaves (15, 31) x L2 (0, 1) x
min_samples_leaf (20, 50, 100) = 36 settings, max_iter 500 with early stopping, 5-fold CV, one seed:
7.5 minutes (`tree_grid.csv`). All 36 scored 0.6175-0.6220 against 0.6198 for the current trees.

The top 3 were re-scored with 3 seeds (`tree_grid_confirm.csv`):

| Trees | One seed | 3 seeds |
|---|---|---|
| Current: 0.08, 15 leaves, L2 1, min_samples_leaf 20 | 0.6198 | **0.6194 +- 0.0004** |
| Grid best: 0.05, 31 leaves, L2 1, min_samples_leaf 100 | 0.6220 | 0.6199 +- 0.0003 |
| 0.05, 31 leaves, L2 1, min_samples_leaf 50 | 0.6215 | 0.6196 +- 0.0001 |
| 0.05, 15 leaves, L2 1, min_samples_leaf 100 | 0.6210 | 0.6199 +- 0.0005 |

The one-seed lead of +0.0021 shrinks to +0.0005 with 3 seeds: a lucky seed, not a better setting. The
current trees stay. Learning rate 0.1 with 31 leaves and small leaves was the only clear loser (-0.0024).

## 12. Classifier benchmark: is the linear SVM the best first model? (18-19 Dec)

Script `genre_search/classifier_benchmark.py`, results `data/final_classifier/classifier_benchmark.csv`, log
`logs/log_classifier_benchmark.txt`. Every classifier reads the same input as the final notebook: performer
names and production credits removed, character 2-5 TF-IDF (sublinear, min_df 5, max_df 0.9), which gives
867,614 n-grams. Each is trained on `clean_train` (107,746 songs) and scored on `clean_val` (26,937 songs).

| Classifier | Macro F1 | Accuracy | Fit time | Converged |
|---|---|---|---|---|
| **LinearSVC (C=0.1, balanced)** | **0.5833** | **0.676** | 83 s | yes |
| LogisticRegression (C=10, balanced) | 0.5781 | 0.659 | 1,703 s | no (300 iterations) |
| RidgeClassifier (balanced) | 0.5656 | 0.636 | 451 s | yes |
| SGDClassifier (hinge, balanced, default alpha) | 0.4791 | 0.566 | 17 s | yes |
| ComplementNB (alpha 0.1) | 0.3949 | 0.647 | 4 s | yes |

The linear SVM has the best macro F1 and is the fastest of the models that come close. Logistic regression is
0.005 lower and 20 times slower, and it had not converged. Ridge is 0.018 lower. SGD would need its alpha tuned.
Complement Naive Bayes has no class weights and almost never predicts country (F1 0.009) or R&B (0.000). Only
the SVM has tuned settings (C from the grid in section 7), so the comparison slightly favours it.

**Decision: the linear SVM stays as the first model.**

## 13. Benchmark tests of the final model (19 Dec, 05:43-07:09)

Notebook `notebooks/benchmark_tests.ipynb` (built by `results/build_benchmark_notebook.py`, run by
`genre_search/run_benchmark_tests.py`), tables in `data/benchmark_tests/`. Validation songs, lyrics only.

| Benchmark | Result |
|---|---|
| A. Guessing | best guess 0.167; SVM 0.583; final model 0.611 |
| B. Second model | boosted trees 0.611 > random forest 0.598 > logistic regression 0.593 > SVM alone 0.583 |
| C. Paired bootstrap (1,000) | gain +0.027, 95% interval [+0.021, +0.033] |
| D. Near-duplicate lyrics | 640 songs share a fingerprint; 0.5865 ordinary folds vs 0.5856 grouped |
| E. Logistic regression, C = 3/10/30 | 0.578 / 0.577 / 0.570 (31-44 min each) vs SVM 0.583 |
| F. Out-of-fold scores | no folds 0.589; 3 folds 0.611; 5 folds 0.607 (-0.003 [-0.007, +0.000] vs 3 folds) |

## 14. Vocabulary size (21 Dec)

Script `genre_search/vocabulary_size_test.py`, results `data/final_classifier/vocabulary_size.csv`, log
`logs/log_vocabulary_size.txt`. Same cleaning, character 2-5 TF-IDF (sublinear, min_df 5, max_df 0.9) and
LinearSVC (C = 0.1, balanced) as notebook 4; train on `clean_train`, score on `clean_val`; only the number of
most frequent n-grams kept changes.

| max_features | n-grams per song | SVM macro F1 | vs all | seconds |
|---|---|---|---|---|
| 25,000 | 1,892 | 0.5695 | -0.0138 | 164 |
| 100,000 | 2,330 | 0.5781 | -0.0052 | 195 |
| 300,000 | 2,495 | 0.5813 | -0.0020 | 70 |
| 600,000 | 2,544 | 0.5826 | -0.0007 | 78 |
| all (867,342) | 2,561 | **0.5833** | - | 75 |

The 1.5 million cap is never reached: `min_df` and `max_df` decide the vocabulary. Keeping all of it is best and
not slower; returns diminish above about 300,000 n-grams.

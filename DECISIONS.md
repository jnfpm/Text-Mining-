# Decisions log — Text Mining 2026/27, Group 12 (branch `Cicero`)

Every decision and task in the genre-classification and delivery work, in the order it happened. Each entry
says what was decided, why, and where the evidence lives. Numbers are macro F1 unless stated otherwise.

## Standing rules (apply to every task below)

| Rule | Why |
|---|---|
| The models learn from the `lyrics` column only. `id` only links rows and `tag` is the target. Artist, title, year, views and features are never used, not even to group folds. | Project integrity: the genre must come from the lyrics. |
| Performer names (`[Hook: Mike Golden]` → `[Hook]`) and production credits are removed from the lyrics. | The artist must not reach the model through the text. |
| No LazyPredict, AutoML (FeatureTools, TSFresh), XGBoost, CatBoost or LightGBM. `HistGradientBoostingClassifier` is used because it is part of vanilla scikit-learn. | The project brief gives a 1-point penalty per attempt with those libraries. |
| Code follows a 3rd-year student style: small functions, plain loops, no lambdas, nested comprehensions, walrus or `**kwargs` tricks; lines of about 100 characters at most. The final notebooks have no code comments; the markdown tells the story. | The code must be readable and defensible in the oral discussion. |
| Prefer scikit-learn functions to hand-written steps (`make_pipeline`, `FunctionTransformer`, `compute_sample_weight`, `GridSearchCV`, `cross_val_predict`). | Standard, documented tools are easier to explain and to trust. |
| Never commit model weights or other heavy files; `data/cache/` is ignored. Large CSVs go through Git LFS. | Repository size and the 50 MB delivery limit. |
| Cícero is the only author of every commit (no co-author lines). Push only when asked explicitly. | The user's instruction. |
| Do not change colleagues' work unless asked. | The user's instruction. |

## 1. From the first TF-IDF to the final model (17–18 December 2026)

| # | Decision | Reason / evidence |
|---|---|---|
| 1.1 | Focus on a non-neural model that is simple to explain, even if slightly weaker. | The over-engineered stack (Kaggle 0.6348) was hard to defend; the user preferred "a little bit worse but much easier to understand". |
| 1.2 | Replace word-and-phrase TF-IDF with **character 2–5-gram TF-IDF on the raw lyrics**. | Text-view search: character n-grams gave the SVM +0.045 (0.5490 → 0.5946) and the stack +0.010; Kaggle 0.6365. `genre_search/results/FINDINGS.md` §2. |
| 1.3 | Keep a **linear SVM** (`LinearSVC`, C = 0.1, balanced classes) as the first model. | Fast on 1.5 million sparse columns; C = 0.1 won the TF-IDF grid. Confirmed later by the classifier benchmark (§4). |
| 1.4 | Train the second model on **out-of-fold SVM scores** (`cross_val_predict`, 3 stratified folds). | The SVM scores its own training songs at 0.79 but unseen songs at 0.58; trees trained on in-sample scores trust it too much. Confirmed by benchmark F (§4). |
| 1.5 | Use **boosted trees** (`HistGradientBoostingClassifier`) with **inverse-F1 genre weights** (`1 / max(F1, 0.1)`). | Weights: inverse-F1 0.6234, square-root balanced 0.6209, none 0.5923, balanced 0.5737 (`FINDINGS.md` §3). |
| 1.6 | Drop genre offsets. | Kaggle 0.6364 with offsets vs 0.6365 without. |
| 1.7 | Do not remove repeated lines (M08). | CV +0.0025 but Kaggle 0.6361 vs 0.6365: no real gain. |
| 1.8 | Reject the M13 vote (70% character model + 30% word model) although it scored Kaggle 0.6416. | It needs two text models; the user chose simplicity. |
| 1.9 | Reduce the layout features from 16 to **8** (punctuated end, non-ASCII share, blank breaks, characters per line, verse markers, words, repeated line share, distinct word share). | 16 → 8 cost 0.003, 8 → 4 another 0.006 (permutation importance, `simplify_stack.csv`). Kaggle 0.6332. |
| 1.10 | Keep the n-gram range 2–5 (not 2–6) and sublinear TF. | The 2–6 range was not better; without sublinear TF −0.008. |
| 1.11 | Use only scikit-learn for the searches (`ParameterGrid`, `ParameterSampler`, `GridSearchCV`); no Optuna, no skorch. | The user's choice; keeps the toolbox small. |
| 1.12 | Stop the NB-SVM experiment and delete it. | Dead plan, no gain, used memory. |
| 1.13 | Cleaning: keep punctuation, section headers, original case and Unicode; remove **only performer names and production credits**. | Each other cleaning step tested alone gave no Kaggle gain; removing punctuation, lower-casing, removing headers and fixing Unicode hurt. The combined Unicode + Cyrillic + performer cleaning: −0.0011. |
| 1.14 | Do not grid-search the cleaning steps. | A full grid would be 4,096 runs (about 1,000 hours) and single steps already showed no gain. |
| 1.15 | Freeze the SVM settings (C = 0.1, squared hinge, no L1, `max_iter` fixed) and search only the trees. | C and the TF-IDF settings were already settled; tree grid of 36 settings ran in minutes. |
| 1.16 | Keep the current tree settings after the 36-setting grid. | The one-seed lead of +0.0021 shrank to +0.0005 with 3 seeds (`FINDINGS.md` §11). |
| 1.17 | Use one seed for the final model. | Seed noise is about ±0.0015 and the SVM is deterministic. |

## 2. The final notebook (18 December)

| # | Decision | Reason |
|---|---|---|
| 2.1 | Build the final classifier notebook as `notebooks/4_classifier.ipynb`; remove notebooks 4 (`4_explain_roberta`) and 5 (`5_classification_model`). | The final model is the character model; no RoBERTa comparison is needed. |
| 2.2 | The narrative tells the evolution from the first TF-IDF to the ceiling, without comparing to RoBERTa. | The user's choice. |
| 2.3 | The grid search runs in its own cell; after one run it is commented out and the next cell loads the saved settings. | Run All must not repeat the search. |
| 2.4 | Plots: learning and validation curves, normalized confusion matrix, boosted-tree loss, per-genre F1, confusion network, SVM top n-grams, word clouds. No `PredictionErrorDisplay` (regression only) and no precision-recall curves (the project uses macro F1, not recall). | The user's requests. |
| 2.5 | Normalize the test lyrics with `normalize_lyrics`, as preprocessing does for train and validation. | `clean_test.csv` held raw lyrics while train/validation were normalized. |
| 2.6 | Fix the Run All bug in `2_preprocessing.ipynb` (the first `remove_duplicated_lyrics` shifted the `y_train` index) and export the normalized test set. | A Run All would have mislabelled songs. Fixed on the user's request. |
| 2.7 | Student-style pass over all `genre_search/` scripts. | Rule above. |

## 3. Taking over the interrupted delivery work (18–19 December)

| # | Decision | Reason |
|---|---|---|
| 3.1 | Let the other session's nested search (`final_search.py`) and notebook run finish, then continue its plan. | The user's instruction ("let it finish and automatically continue"). |
| 3.2 | Use `make_pipeline` and `FunctionTransformer` for the cleaning and the text model; use `compute_sample_weight` for the genre weights and `text_model.predict` for the SVM-only answer. | scikit-learn functions instead of `.map` and hand-written steps; identical results checked on 3,000 songs. |
| 3.3 | Keep our own stacking code instead of `StackingClassifier`. | `StackingClassifier` cannot pass the layout numbers (passthrough would give the trees raw text) or compute weights between the stages; without them: −0.031 (no weights), −0.012 (no layout). |
| 3.4 | Do not add `sklearn.callback.ProgressBar` / `ScoringMonitor`. | In scikit-learn 1.9.1 only six classes support callbacks (not `LinearSVC` or the trees); `ScoringMonitor` recorded nothing and the trees already expose their loss. |
| 3.5 | Both test normalizations kept harmless: a second `normalize_lyrics` changes 0 of 33,742 test songs. | Checked. |

## 4. Benchmarks (18–19 December)

| # | Decision | Evidence |
|---|---|---|
| 4.1 | **Keep `LinearSVC`** as the first model. | Same character TF-IDF, train → validation: LinearSVC 0.5833 (83 s) > LogisticRegression 0.5781 (28 min, not converged) > Ridge 0.5656 > SGD 0.4791 > ComplementNB 0.3949. `genre_search/classifier_benchmark.py`, `data/final_classifier/classifier_benchmark.csv`, `FINDINGS.md` §12. |
| 4.2 | Run benchmarks A–F in `notebooks/benchmark_tests.ipynb`, automatically after the other jobs, while the user slept. | The user's request; a background watcher waited until no other job ran for five minutes. |
| 4.3 | Replace the artist-grouped test with a **lyrics-only near-duplicate test**. | The rule forbids using the artist even for grouping; songs are grouped by a fingerprint of their first 300 letters. |
| 4.4 | Results: A guessing 0.167 vs final 0.611; B boosted trees 0.611 > random forest 0.598 > logistic regression 0.593 > SVM alone 0.583; C gain +0.027 [0.021, 0.033]; D near-duplicates 0.5865 vs 0.5856 (no inflation); E tuned logistic regression ≤ 0.578; F no folds 0.589, **3 folds 0.611**, 5 folds 0.607. | `data/benchmark_tests/`, `FINDINGS.md` §13. |
| 4.5 | **Keep 3 folds**: no folds −0.021 [−0.027, −0.015]; 5 folds −0.003 [−0.007, +0.000] and two more SVM fits. | Benchmark F. |
| 4.6 | The benchmark notebook code has no comments or docstrings; each benchmark has its own cells and explanation. | The user's request. |

## 5. Simplifying and self-containing the classifier (19 December)

| # | Decision | Reason |
|---|---|---|
| 5.1 | The fold-preparation diagram (`genre_search/results/fold_preparation.png`) shows that the model's own stacking is minimal; the complexity was in the nested search. | All 36 tree settings land within 0.004, smaller than the fold noise (±0.003); the settings in use ranked 5th of 36. |
| 5.2 | Replace the duplicate filter of `make_folds` / `split_rows` with plain `StratifiedKFold(3)`. | The filter removed 0 songs in every fold. |
| 5.3 | Keep `GenreStack` as a class (the user likes it), but **define it inside the classifier notebook**, with explicit tree arguments instead of `**settings`. | The classifier notebook may depend only on the data produced by the notebooks and on the text-cleaning functions in `tools/`. |
| 5.4 | Replace the `subprocess` call to `final_search.py` with a `GridSearchCV` over the 36 tree settings on the stack's out-of-fold inputs. | A visible scikit-learn search is easier to explain; the nested search stays as a record in `final_search.py`. |
| 5.5 | Stop the grid search and Run All when the user asked. | The user's instruction; the other session finished the self-contained notebook that is delivered. |
| 5.6 | Commit the run outputs on `Cicero` without changing code (`10eab3b`); fast-forward local `main` to `origin/main`. | The user's request to clear the uncommitted outputs. |

## 6. Independent review (19 December)

| # | Decision | Result |
|---|---|---|
| 6.1 | Ask a fresh reviewer, with no context, to grade `Group_12.zip` against the guidelines. | About 13.5/20 (range 12.5–14.5). Main weaknesses: thin sentiment conclusions, evidence outside the notebooks, notebook 4 not from one clean Run All. |

## 7. Merging the final versions into Cicero, cicero_last_model and main (21 December, this task)

| # | Decision | Reason / check |
|---|---|---|
| 7.1 | Source of truth: classifier, appendix, results, README and resources from `Downloads/Group_12.zip` (19 Dec); EDA, preprocessing and sentiment notebooks from `Downloads/Group_12_RoBERTa.zip` (16 Dec). | The user: the 19 Dec EDA, preprocessing and sentiment notebooks contain errors; the 16 Dec ones are the updated versions. |
| 7.2 | `tools/`: `lyric_cleaning.py`, `text_quality.py` and `utils.py` come from `Group_12.zip`; `preprocessing.py`, `sentiment_analysis.py` and `clustering.py` stay at the 16 Dec versions that notebooks 1-3 need. | Tested, not assumed: the two cleaning modules give identical output (20,000 songs); `utils.py` gives identical results offline (`get_info_batch` reads `data/genius_cache.csv` in both versions, `artist_from_title` matches on 30,000 titles, same `checking_duplicates` and `median_years`). The other three break the 16 Dec notebooks: `remove_duplicated_lyrics` takes different arguments, and `sentiment_analysis` needs a `year_source` column and changes the song arc and topics. An earlier version of this decision kept the 16 Dec `utils.py` on the wrong belief that the 19 Dec `get_info_batch` could not run offline; it was corrected after the user asked. |
| 7.3 | The classifier reads `data/clean_*.csv` (was `data/processed/`). | The 16 Dec preprocessing writes there. Its files contain the same songs, order, genres and lyrics as the ones the classifier was run on (checked on all three splits). |
| 7.4 | Ship `data/genius_cache.csv`. | The 16 Dec preprocessing reads the saved Genius answers when there is no API key, so it runs offline. |
| 7.5 | Rewrite the sentiment conclusion with the actual numbers from the notebook's outputs (tool agreement, genre, NRC emotions, topics, time, popularity, vocabulary, song arc, subjectivity, genre prediction). | The reviewer's top weakness. The 16 Dec notebook scores all 107,436 English songs, not a 2% sample. |
| 7.6 | Add `tqdm` and `unidecode` to `requirements.txt`; update the README (data paths, full sentiment sample, Genius cache, NLTK downloads). | Imported by the 16 Dec notebooks and tools. |
| 7.7 | Update `Cicero`, `cicero_last_model` and `main` by adding and replacing files only; nothing historical is deleted. Each branch keeps its own folder spelling (`notebooks/` or `Notebooks/`). | The user's instruction. |
| 7.8 | Record every decision in this file (`DECISIONS.md`). | The user's request. |
| 7.9 | Check every markdown cell of notebooks 1-3 against their outputs and code (one independent reviewer per notebook) and fix the mismatches: 3 in EDA, 8 in preprocessing, 5 in sentiment. Only markdown changed; code and outputs are untouched. | The user asked whether the markdown matches. Examples: the preprocessing notebook pointed to `classification_model.ipynb` and said the classifier keeps an artist's songs on one side of the split (it does not use the artist at all); "Genius confirmed most old dates" was about two fifths; the NRC annex described the emotion shares wrongly; the sentiment conclusion said "most" of the tool disagreement comes from the neutral label, which the outputs do not show. |

## 8. Kaggle score of the delivered model (21 December)

| # | Decision | Evidence |
|---|---|---|
| 8.1 | The delivered `data/final_classifier/submission.csv` (notebook 4, identical to the file in `Group_12.zip` and on all branches) was submitted to Kaggle: **0.6281**. | Consistent with the validation macro F1 of 0.6085-0.6090 (Kaggle has run about 0.013-0.02 above our held-out scores). 0.005 below the earlier 8-layout version (0.6332), which used raw lyrics without the integrity cleaning, the duplicate removal and the search-chosen trees; the share of each change is not measured. The integrity cleaning (performer names and production credits removed) is kept on purpose. |
| 8.2 | Keep the full character vocabulary (every 2-5-gram in at least 5 songs and at most 90% of them; 867,342 on the training songs). The `max_features=1_500_000` cap is never reached. | Vocabulary size test (`genre_search/vocabulary_size_test.py`, `data/final_classifier/vocabulary_size.csv`), SVM alone, train → validation: 25,000 n-grams 0.5695, 100,000 0.5781, 300,000 0.5813, 600,000 0.5826, all 0.5833. Smaller vocabularies are never better and not faster (75 s for all vs 164 s for 25,000). One split, SVM only. |
| 8.3 | Add the vocabulary size test to `5_appendix.ipynb` on all three branches: a row in the "Historical benchmark results" table, a markdown section with the results table and a commented code cell that reproduces it. Push `Cicero`, `cicero_last_model` and `main`. | The user's request. The appendix was built from the committed version; another tool (a Codex session) was editing the notebooks in the working folder at the same time, and its uncommitted changes were not included. |

## 9. Finishing the notebook-improvement plan (21 December)

The plan is `improvements.md` (written by a Codex session, which stopped after running EDA and preprocessing). The colleague-facing summary is `befor_and_after.md`.

| # | Decision | Evidence |
|---|---|---|
| 9.1 | Continue the plan in `improvements.md` from where Codex stopped, with student-style code and notebooks no longer than before. | The user's request. Codex had rewritten notebooks 1-5, the README and three tools files, executed EDA and preprocessing, and left the sentiment notebook unexecuted. Nothing of it was committed. |
| 9.2 | Keep Codex's EDA and preprocessing narrative: abstract, research questions and related work in EDA; artist titles behind the translation-account fix; year-1 and 19th-century examples; a conflicting-duplicate example; a `misc` structure table; an evidence → decision table; artist before/after table and coverage (590 of 606); the corrected year count (244 unchanged, 21 changed, instead of "260 confirmed"); a dataset-flow table; clustering moved to the appendix. | Every number in the new text was checked against the executed outputs (genre shares, duplicate counts, 555 credits, 590/606 and 117/122, 5 and 1 unresolved, 244/21, 97 missing test years, 134,683 / 284 / 107,746 / 26,937 / 33,742). |
| 9.3 | Rewrite the active code of notebooks 1 and 2 in student style: no `lambda`, no `next(...)` generator, no set/dict comprehensions, loops written out, lines of about 100 characters, no blank lines left where comments were removed. | Both notebooks rerun from a fresh kernel in a separate copy of the project (no Genius API key): EDA 43 s, preprocessing 125 s, no errors. Every text output is identical to before the rewrite (25 and 22 code cells). |
| 9.4 | The sentiment notebook stays as committed (`a52037e`), and so does `tools/sentiment_analysis.py`. Codex's sentiment changes were reverted: selective bracket cleaning, an arc from all lines, an NRC heatmap, threshold and repetition checks, and NMF, subjectivity and TTR moved to the appendix. A rerun with these changes was started and stopped. | The user: it is another colleague's work. The EDA abstract, the EDA plan table and the preprocessing text were changed to describe the notebook as it is (section-tag lines removed; lyrics scored with and without repeated lines). The appendix no longer carries a copy of the sentiment analyses. |
| 9.5 | Year handling is unchanged everywhere. | The user's amendment to the plan. Only the preprocessing wording about accepted dates changed (9.2). |
| 9.6 | Appendix: keep the committed opening text, the benchmark table (with the vocabulary row), the vocabulary-size section and the complete-fold search record; add the EDA supporting descriptions and the structure-clustering experiment after them. | Codex had shortened the opening text and duplicated the vocabulary section. The committed text had been reviewed and pushed. 42 cells; the added code is commented, with its saved outputs. Two commented cells were also put in student style. |
| 9.7 | Notebook 4: code and outputs untouched; keep Codex's text fixes (two typos, and a conclusion that states validation 0.6085 and Kaggle 0.6281 instead of the unmeasured "10% of the time of a neural network"). | A full classifier rerun on the regenerated CSVs (started by Codex) printed the same validation outputs (262 boosting rounds, same report), and its final refit wrote a `submission.csv` byte-identical to the committed one (same MD5). |
| 9.8 | The exported CSVs do not change. | `clean_train`, `clean_val` and `clean_test` from the rerun are identical to the committed files (all rows and columns). |
| 9.9 | `tools/preprocessing.py` no longer downloads NLTK data when it is imported. | The preprocessing notebook uses no NLTK function; it ran without the download. The sentiment notebook still downloads what it needs itself. |
| 9.10 | Delivery: include `data/genius_cache.csv`; keep the lowercase `notebooks/` paths that git tracks on `Cicero`. Do not ship `improvements.md`, `befor_and_after.md` or `DECISIONS.md` to the professor. | Codex had changed the paths to `Notebooks/` and added the three internal files. The ZIP builds and checks cleanly: 34 files, 13.7 MB. |
| 9.11 | Tests: keep Codex's artist and year rule tests (`tests/test_preprocessing_rules.py`); drop its sentiment tests, which test the reverted code. | 64 tests pass. |
| 9.12 | README: only a line with the validation and Kaggle scores is added; the sentiment paragraphs stay as committed. | The other README edits described the reverted sentiment changes. |
| 9.13 | Not committed: `final_improvements.md` (a 7.3 MB Codex conversation log) and `reports/notebook_improvements/` (Codex's baseline and test copy, ignored by git). | Working records, not project files. |
| 9.14 | Commit on `Cicero` only; no push, and `cicero_last_model` and `main` are not updated yet. | Pushing and the other branches wait for the user's request. |
| 9.15 | Make `befor_and_after.md` visual without removing any of its text. Add a size chart, two Mermaid diagrams (what moved where; the dataset flow) and 16 before/after screenshot pairs of the changed EDA, preprocessing and code cells. The images are in `docs/before_after/`. | The user's request. The screenshots are rendered from the real notebooks: "before" from the versions committed on 21 December, "after" from the current ones (headless Chrome, `markdown` for the text cells). Only two figures changed (the genre pie became a bar chart, and the structure violins got a log scale and labels); the other seven figures look the same. A script checked that every line of the previous text is still there. |
| 9.16 | Set `max_features=None` in notebook 4 (it was `1_500_000`) and rerun it. The appendix vocabulary text and the TF-IDF explanation in notebook 4 now say that every n-gram passing `min_df` and `max_df` is kept. | The user's request. The cap was never reached (867,342 n-grams on the training songs), so nothing changes. The rerun (done in the repo on 21 December, about 19:10-20:10) printed the same validation report, and `submission.csv` is byte-identical (MD5 `fbd2852a…`). `evaluation.json` came back with only its keys in a different order, so the committed copy was kept. The commented historical code in the appendix keeps `1_500_000`, because that is what was run then. |
| 9.17 | Make every chart in the delivered project use the classifier's blue palette: `#4166C4` main, `#597EDB` titles and h3 headings, `#9BABC7` light, `#1F3A7A` dark. This covers notebooks 1-3, the headings of notebooks 1-3, `tools/sentiment_analysis.py`, `tools/clustering.py` and `tools/analyze_unicode.py`. The sentiment label bars (green/grey/red) become blue (positive), pale blue (neutral) and grey-blue (negative). The appendix elbow chart was redrawn. | The user's request, which includes the sentiment notebook. Only colour values changed (plus the colour map's name `word_pinks` → `word_blues`). EDA was rerun and its text outputs are identical. The elbow chart was redrawn from the same code, and its silhouette table matches the stored one exactly. The before/after screenshots and the size chart were re-rendered in blue; the "before" screenshots still show the old pink figures. The old research folders (`classifier/`, `experiments/`, `genre_search/` search notebook) keep their own colours; they are not part of the delivery. |
| 9.18 | Put several EDA and preprocessing sections back to the group's original versions, keeping only the added evidence. EDA: the genre pie chart and its text; the artist-frequency text and ranking, plus a table of `Genius English Translations` records with their titles (and one sentence on the dash); the original `misc` text with the top-3-per-genre table and a `misc` table of artist, example title and song count; the original five-step preprocessing plan (step 4 now says the clustering experiment is in the appendix, not adopted). Preprocessing: the original opening wording, now naming the three EDA issues in text (555 translation credits, 653 years before 1900 including year 1, inconsistent apostrophes, spaces, line endings and repeated lyrics); the artist correction printed as text lines (590 of 606, four `title -> artist` examples, three uncorrected titles) instead of two tables. | The user's review of the before/after screenshots. Both notebooks were rerun: only the edited cells' outputs changed (EDA cells 42 and 88, preprocessing cell 20). The before/after screenshots and the rows in `befor_and_after.md` were updated and marked "updated after group review". |
| 9.19 | Accept the recoloured sentiment notebook. | Rerun in 40 minutes with no errors. All numbers quoted in its text are unchanged (107,436 English songs, Spearman 0.582, agreement 55.4%, kappa 0.303, 58.1% / 37.1% neutral, genre means, popularity rho 0.035). About 6 of 107,436 songs got a different label than in the saved run: the TextBlob negative share moved from 0.10934 to 0.10928, country negative from 11.47% to 11.43%, and one median view count from 151 to 150. A colour change cannot cause this, and language detection is seeded, so it comes from the scoring environment the saved run used; none of these values appears in the text. |
| 9.20 | Replace the EDA abstract with a 252-word version in plain academic English (context, question, data problems, hypothesis, method, results, conclusion). Replace the conclusion of notebook 4 with the group's reflective project conclusion: expectations versus results, data problems and macro F1, a short sentiment paragraph, the move from neural networks to TF-IDF and SVMs, the simplification from the 0.6416 two-model vote (M13) and from 16 to 8 layout measurements, the integrity cleaning, and future work. The sentiment notebook also downloads `wordnet`; the README matches the notebooks and no longer mentions `resources/`. | The user's request; the guidelines (200-300-word abstract; a conclusion with summary, expectations, limitations and future work). The "about 0.64" in the user's notes is M13 (Kaggle 0.6416). NRCLex calls TextBlob's lemmatiser, which needs WordNet, but the notebook only downloaded `punkt`, `punkt_tab` and `brown`. The conclusion no longer links to `DECISIONS.md`, which is not part of the delivery. |
| 9.21 | Build a lean delivery, `group_12_updated_final.zip`, from these files only: the five executed notebooks with their saved outputs; `README.md` and `requirements.txt`; the six `tools` modules the notebooks import (`__init__`, `preprocessing`, `utils`, `text_quality`, `lyric_cleaning`, `sentiment_analysis`); `data/genius_cache.csv` (read by `utils`); and in `data/final_classifier/` the two CSVs notebook 4 reads, the files the notebooks link to (`architecture.png`, `model_evolution.md`, `simplify_stack.csv`, `tree_grid.csv`, `tree_grid_confirm.csv`) and `submission.csv`. Left out: the competition CSVs, the clean CSVs (preprocessing rebuilds them), the decision and planning files, the experiment folders, `resources/`, and tools that no active code uses (`clustering`, `analyze_unicode`, `datasets`, `song_structure`, `build_delivery`, `keep_awake`, `metadata_corrections.csv`). | The user's request, using the earlier `Group_12.zip` as the guide. Each notebook was run with Run All in its own kernel, in a folder that held only the extracted ZIP plus `train.csv`, `test.csv` and `sample_submission.csv` (results in the next entry). |
| 9.22 | Deliver `group_12_updated_final.zip` (copied to Downloads) and push `Cicero`, `main` and `cicero_last_model`. | Run All of each notebook in the extracted ZIP plus the three competition CSVs: EDA 37 s, preprocessing 88 s, sentiment 52 min, classifier 47 min, appendix 1 s, no errors. The clean CSVs, the validation report and `submission.csv` (33,742 rows) are identical to the delivered ones. The ZIP keeps the notebooks' saved outputs; the test runs only checked that they run. |

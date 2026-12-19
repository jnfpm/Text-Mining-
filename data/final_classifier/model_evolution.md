# Genre classifier experiment record

This extract preserves the comparisons behind notebook 4. Dates refer to the project study notes and repository history. Kaggle values are the team's recorded submission scores. The historical text search used 134,967 raw labelled songs and five stratified folds by song (seed 42). The cleaned holdout in notebook 4 uses a different evaluation protocol.

## 17 December 2026 — starting point

The study began with the word-and-phrase pipeline preserved in `reports/genre_study/genre_phrases_run.ipynb`. Its recorded Kaggle macro F1 was 0.62. The early experiments compared text representations before and after adding 16 layout measurements and boosted trees.

| Text input | SVM out-of-fold macro F1 | Stack without score shifts |
|---|---:|---:|
| Words and phrases | 0.5490 | 0.6132 |
| Case-sensitive character sequences of length 2–5 | 0.5946 | 0.6230 |

The SVM scores come from `genre_search/results/early_research/log_P.txt` and `log_C.txt`. The two stack scores are recorded in `genre_search/results/FINDINGS.md`, section 2. Trial `trial_000_C0.1` in `genre_search/results/logs/log_text_search.txt` also records 0.5946 and 0.6230.

## 18 December 2026 — alternatives and simplification

| Kaggle submission | Macro F1 | What changed |
|---|---:|---|
| Original complex stack | 0.6348 | Two SVMs, 56 numeric features and genre-score offsets |
| M04 | 0.6365 | Character SVM, 16 layout measurements and trees |
| M04 with offsets | 0.6364 | Added a fixed adjustment to each genre score |
| M08 | 0.6361 | Removed repeated lines before character extraction |
| M13 | 0.6416 | Combined predicted probabilities from M08 (70%) and the phrase model (30%) |
| Eight-feature precursor | 0.6332 | Single character model, repetition retained, before credit removal |

Source: the 18 December status entry and sections 2 and 8 of `genre_search/results/FINDINGS.md`. M13 had the highest recorded Kaggle score in this study. We accepted a lower historical score to keep one text pipeline. Score shifts added a tuning step without improving the recorded Kaggle result. Keeping repeated lines preserves chorus structure and avoids a deletion rule that showed no advantage over M04 on Kaggle.

The following rows from the [original simplification results](simplify_stack.csv) keep the default tree settings fixed. The final row still gives the trees all six SVM scores.

| Layout measurements | Mean macro F1 | SD across seeds |
|---:|---:|---:|
| 16 | 0.6196 | 0.0008 |
| 8 | 0.6174 | 0.0001 |
| 4 | 0.6114 | 0.0009 |
| 2 | 0.6039 | 0.0001 |
| 0 | 0.6010 | 0.0003 |

The later [36-setting grid](tree_grid.csv) and [three-seed confirmation](tree_grid_confirm.csv) document the historical tree choice. The confirmation compared four settings. Its seed variation does not measure uncertainty on the cleaned validation set.

## What the historical comparisons measure

In `genre_search/text_search.py`, TF-IDF was fitted on all labelled lyrics before the SVM folds. This was **transductive** because held-out texts influenced vocabulary and document frequencies without supplying their labels to that SVM fit. The tree search reused one set of out-of-fold margins and genre weights across different tree folds (seed 1). A tree scoring fold could therefore influence its training inputs. These second-stage scores can be optimistic compared with cross-validation that refits the full pipeline inside each split.

- **18 December, 13:09-13:41.** The earlier `Notebooks/genre_phrases.ipynb` run recorded 0.5999 for the SVM and 0.6302 for the stack on its holdout. Its TF-IDF fit included the holdout lyrics. Notebook 4 fitted TF-IDF within training and each inner fold. Its baseline scored 0.5833 and 0.6089 respectively. The data, split, fitting protocol and tree settings changed, so the gap cannot be assigned to cleaning.
- **18 December, 14:34-15:00.** The three-seed comparison in `genre_search/combo_trial.py` recorded 0.6194 on raw lyrics and 0.6183 with Unicode normalization, Cyrillic repair and performer removal. That bundle differs from notebook 4's credit removal. We exclude recognized performer and production credits to limit identifying information in the input. We make no claim that this improves accuracy.

The run times and scores above come from sections 9-10 of `genre_search/results/FINDINGS.md`. The folding procedure is visible in `text_search.py`, `simplify_stack.py` and `tree_grid.py` under `genre_search/`.

## Archived sources

The original records remain in the Cicero history at commit `18f961c480c3c4da1c2a14a68e5a59438784b674`. The ZIP contains the selected result tables rather than the old experiment code. These links identify the exact historical versions:

- [Study notes and recorded Kaggle scores](https://github.com/jnfpm/Text-Mining-/blob/18f961c480c3c4da1c2a14a68e5a59438784b674/genre_search/results/FINDINGS.md).
- [Text search and its fitting procedure](https://github.com/jnfpm/Text-Mining-/blob/18f961c480c3c4da1c2a14a68e5a59438784b674/genre_search/text_search.py).
- [Layout simplification experiment](https://github.com/jnfpm/Text-Mining-/blob/18f961c480c3c4da1c2a14a68e5a59438784b674/genre_search/simplify_stack.py).
- [Historical tree grid](https://github.com/jnfpm/Text-Mining-/blob/18f961c480c3c4da1c2a14a68e5a59438784b674/genre_search/tree_grid.py).

Some historical notes forecast Kaggle results or describe small seed differences too strongly. The current notebook does not adopt those forecasts or significance claims. The scores above are reported observations, with their original evaluation limitations.

## Final simplification and corrected evaluation

The extended search compared a standalone SVM and 216 tree candidates, all on the same three outer training folds. The full text stage was refitted inside each outer split, with three inner splits generating its tree-training margins. Uniform weights, zero or four layout measurements, and smaller trees were explicitly tested.

The highest mean was 0.613010 for 15 leaves and L2 penalty 1. The declared 0.002 tolerance selected seven leaves and L2 penalty 5, with a mean of 0.611793. Both used learning rate 0.05, minimum leaf size 100, eight measurements and inverse-F1 weights. With all selected tree settings held fixed, zero, four and eight measurements scored 0.5973, 0.6044 and 0.6118. Uniform weights with those same settings scored 0.5780.

Before the standalone-credit revision, the selected pipeline scored 0.609016 macro F1 on the corrected validation partition, against 0.583318 for the SVM. The earlier corrected 31-leaf verification had scored 0.6089. The reduction in tree size therefore retained essentially the same observed validation score. This is a practical trade-off among tested models, not proof of statistical equivalence or a guarantee about Kaggle.

The delivery notebook defines the entire model visibly, using scikit-learn `make_pipeline` with embedded Unicode normalization and credit handling. Its chosen settings are stored as a literal dictionary after the commented optional search. Separate clones fit the evaluation partition and all retained labelled songs for submission. `GenreStack` adds no third statistical model. The deadline revision freezes the preceding settings and evaluates removal of standalone production credits separately. Its current result is reported in notebook 4, not inferred from these historical tables.

The final standalone-credit revision, with the same frozen settings, scored 0.608528 macro F1 against 0.583112 for the SVM on 26,937 validation songs. Its paired 95% bootstrap interval for the gain was [0.019303, 0.031552]. This is a separate observed result; it is not evidence that the extra cleaning improves accuracy.

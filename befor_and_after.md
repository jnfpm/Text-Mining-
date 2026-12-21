# Notebook improvements: before and after

Branch `Cicero`, 21 December 2026. This file is for the group: it says what changed in each notebook, why, and how we checked it. The full plan is in `improvements.md` and every decision is logged in `DECISIONS.md` (section 9, on the `Cicero` branch).

**What did not change.** The classifier (notebook 4) gives exactly the same results and submission (one setting, `max_features`, was changed with no effect; see below). The `id`, `lyrics` and `tag` columns of `data/clean_train.csv`, `clean_val.csv` and `clean_test.csv` are identical to before (107,746 / 26,937 / 33,742 rows), so the model sees the same data. Validation macro F1 stays **0.6085**. The Kaggle score of the submitted file is **0.6281**. These two numbers come from different song sets, so they are not compared with each other. Year handling (corrections, imputation, which years are plotted) was not changed, as agreed. The sentiment notebook keeps its analysis and text; only its chart colours changed (see below).

## Visual summary

![Notebook sizes before and after](docs/before_after/notebook_sizes.png)

What moved where:

```mermaid
flowchart LR
    E["1_EDA<br/>featured-artist counts<br/>most-viewed artists"] --> A1["5_appendix<br/>EDA supporting descriptions"]
    P["2_preprocessing<br/>structure clustering<br/>(21,882 proposed relabels)"] --> A2["5_appendix<br/>Structure clustering: not adopted"]
    S["3_sentiment_analysis"] --> S2["same analysis and text<br/>blue charts only"]
    C["4_classifier"] --> C2["same results and submission<br/>max_features=None, new conclusion text"]
```

How the songs flow through preprocessing (now one table at the end of notebook 2):

```mermaid
flowchart LR
    R["train.csv<br/>134,967 labelled songs"] -->|"284 repeated or test-shared lyrics removed"| K["134,683 kept"]
    K -->|"80%, stratified, random_state=42"| TR["clean_train.csv<br/>107,746"]
    K -->|"20%"| VA["clean_val.csv<br/>26,937"]
    T["test.csv<br/>33,742 songs"] -->|"all ids kept, same order"| TE["clean_test.csv<br/>33,742"]
```

Every screenshot below is taken from the real notebooks: "Before" is the version committed on 21 December before this work, "After" is the current version. Click an image to see it full size.

## One colour palette for the whole project

All charts and headings now use the classifier notebook's blues: `#4166C4` (main), `#597EDB` (titles, h3 headings), `#9BABC7` (light) and `#1F3A7A` (dark). Before, EDA, preprocessing and sentiment used pinks. Only colour values changed. EDA, sentiment and the appendix elbow chart were rerun and compared. EDA and the elbow chart give exactly the same numbers. In sentiment, every number quoted in the text is the same (107,436 English songs, Spearman 0.582, agreement 55.4%, kappa 0.303, TextBlob 58.1% neutral). A handful of songs (about 6 of 107,436) got a different label than in the saved run, which moves two printed shares in the fourth decimal and one median view count from 151 to 150.

| Before (pink) | After (classifier blue) |
|---|---|
| `#AD1457` main pink | `#4166C4` |
| `#D81B60` title pink | `#597EDB` |
| `#F48FB1` light pink | `#9BABC7` |
| `#4A1030`, `#880E4F` dark pinks | `#1F3A7A` |
| sentiment labels green / grey / red | positive `#4166C4`, neutral `#E3E8F2`, negative `#9BABC7` |

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/colour_eda_heatmap_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/colour_eda_heatmap_after.png" width="100%"></td>
</tr>
</table>

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/colour_sentiment_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/colour_sentiment_after.png" width="100%"></td>
</tr>
</table>

## Size of the notebooks

| Notebook | Cells before | Cells after | Markdown characters before → after |
|---|---:|---:|---|
| 1_EDA | 98 | 91 | 17,220 → 17,186 |
| 2_preprocessing | 84 | 75 | 17,460 → 13,848 |
| 3_sentiment_analysis | 87 | 87 | unchanged |
| 4_classifier | 42 | 42 | 24,252 → 24,292 |
| 5_appendix | 25 | 42 | the material moved out of notebooks 1 and 2 |

The main notebooks got shorter. Detailed side analyses of notebooks 1 and 2 moved to the appendix with their saved outputs, and their code stays commented there.

## 1_EDA

| Before | After | Why |
|---|---|---|
| No project abstract or research questions, although notebook 4 pointed to them. | Abstract, three research questions and two related studies (Fell and Sporleder 2014; Napier and Shamir 2018) at the start. | The brief asks for an abstract and related work; every notebook now answers one of these questions. |
| Pie chart of genres. | The original pie chart and its text are kept (now in the blue palette). A bar chart was tried and dropped. | The counts are printed just above it, and the text gives the shares (pop 41.3% … country 2.6%) that explain why we use macro F1. *(updated after group review: original kept)* |
| Artist ranking only. | The original ranking and text are kept, plus a table of `Genius English Translations` records with their titles ("Ricky Martin - Náufrago English Translation"), and one sentence saying the artist before the dash is what preprocessing recovers. | Shows that we saw the problem in the titles, not only in the counts. *(updated after group review: original kept)* |
| Count of years before 1900 only. | Examples of records with year 1 next to real 19th-century texts (Dickens 1846, Marx 1867). | Not every old year is an error, so we review them instead of deleting them. |
| Duplicate counts. | Same counts plus one conflicting example (the same Stevie Wonder lyrics labelled `rb` and `pop`). | Keeping one copy does not tell us which genre is true. |
| Literary `misc` texts mentioned in passing. | The original text is kept. The top-3 artists per genre table is followed by a `misc` table with artist, an example title and song count (Emily Dickinson "I could not drink it Sweet" 74, Abraham Lincoln 59, Holy Bible (KJV) "Esther 8" 50). | The titles show that `misc` holds poems, speeches and scripture, which explains its long lyrics. *(updated after group review: original kept)* |
| Ends with a list of steps. | The original five-step plan is kept. Only step 4 now says the clustering experiment was not adopted and is kept in the appendix. | The list already links each step to the EDA findings. *(updated after group review: original kept)* |
| Collaboration counts and most-viewed artists. | Moved to the appendix. | Descriptive only; nothing later depends on them. |

### Screenshots: 1_EDA

**Project framing.** The introduction now has the abstract, the research questions and related work.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_intro_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_intro_after.png" width="100%"></td>
</tr>
</table>

**Genre balance.** The original pie chart and text are kept; only the colours changed to the classifier blue.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_genres_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_genres_after.png" width="100%"></td>
</tr>
</table>

**Artist frequency.** The original text and ranking, plus a table of `Genius English Translations` records with their titles.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_artists_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_artists_after.png" width="100%"></td>
</tr>
</table>

**Release years.** Examples show that year 1 is an error but 1846 or 1867 can be real (Dickens, Marx).

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_years_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_years_after.png" width="100%"></td>
</tr>
</table>

**Lyric structure.** Line length on a log scale, readable axis labels and a title with the sample size.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_structure_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_structure_after.png" width="100%"></td>
</tr>
</table>

**Who is behind `misc`?** The original text, the top-3 artists per genre, and a `misc` table with artist, title and song count.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_misc_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_misc_after.png" width="100%"></td>
</tr>
</table>

**From EDA to preprocessing.** The original plan list is kept (step 4 now points to the appendix).

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_plan_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_plan_after.png" width="100%"></td>
</tr>
</table>

## 2_preprocessing

| Before | After | Why |
|---|---|---|
| "Genius confirmed 260 of the old dates" (our own wording from 21 December, also wrong). | 265 accepted training dates: **244 unchanged, 21 changed**. 260 of them are still before 1900, which describes the range, not confirmations. | The old sentence mixed up two different counts. |
| Artist fix without before/after. | The original text is kept. The result is printed as text, not tables: "Title rule: 590 of 606 flagged training rows corrected", four examples such as `Ricky Martin - Náufrago English Translation -> Ricky Martin`, and three titles the rule could not correct; 5 stay unresolved after the saved Genius answers. | Coverage is not proof the name is right; the notebook says so. *(updated after group review: original kept)* |
| Several duplicate checks repeated. | One audit plus assertions that no training lyric repeats and none is shared with test. | Same result, fewer cells. |
| No overall count. | Flow table: 134,967 raw → 284 removed → 107,746 train + 26,937 validation; all 33,742 test ids kept in order. | One place to check that the numbers add up. |
| "The EDA highlighted two metadata issues." | Same wording, now naming the three issues in text: translation accounts (555 `Genius English Translations` records), years before 1900 (653, including the impossible year 1) and inconsistent lyric formatting (curly and straight apostrophes, special spaces, line endings, repeated lyrics). | The reader sees what EDA found before each fix, without an extra table. *(updated after group review: original kept)* |
| Clustering experiment that proposed relabelling 21,882 songs. | Short note "not adopted"; the full experiment is in the appendix. | Clusters overlap genres; changing labels without checking them is not justified. |
| Normalisation described only. | Three before/after examples (curly apostrophes and special spaces become plain ones) and the count of changed texts (50,614 of 134,967). | Shows that only formatting changes. |

### Screenshots: 2_preprocessing

**Which findings need a change?** The original wording, now describing the three EDA issues in text: translation accounts, years before 1900 and inconsistent lyric formatting.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/prep_findings_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/prep_findings_after.png" width="100%"></td>
</tr>
</table>

**Artist correction.** The original wording; the coverage and examples are printed as text lines instead of tables.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/prep_artists_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/prep_artists_after.png" width="100%"></td>
</tr>
</table>

**Year review.** Unchanged and changed dates are counted separately (244 and 21); the old text called 260 dates "confirmed".

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/prep_years_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/prep_years_after.png" width="100%"></td>
</tr>
</table>

**Normalisation.** Before/after excerpts show that only apostrophes and spaces change.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/prep_normalisation_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/prep_normalisation_after.png" width="100%"></td>
</tr>
</table>

**Clustering experiment.** The full experiment moved to the appendix; a short note stays.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/prep_clustering_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/prep_clustering_after.png" width="100%"></td>
</tr>
</table>

**Export and conclusion.** A flow table checks that all counts add up before the files are used.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/prep_export_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/prep_export_after.png" width="100%"></td>
</tr>
</table>

## 3_sentiment_analysis

**Update:** only the chart colours changed to the classifier blue, at the group's request; the analysis, its code logic and its text are as committed.

**Unchanged.** It is a colleague's work, so it stays exactly as committed on 21 December (`a52037e`), including its conclusion with the measured numbers, and `tools/sentiment_analysis.py` stays as it was too.

The Codex plan had proposed changes here: keeping sung bracketed lines, computing the song arc from all lines, an NRC heatmap by genre, threshold and repetition checks, and moving NMF, subjectivity and TTR to the appendix. A rerun with those changes was started and then stopped on purpose, and every one of those changes was undone. The colleague can still take them from `improvements.md` (Task 4) if they want them.

The EDA and preprocessing text that mentions sentiment was adjusted to describe the notebook as it is: it removes lines that only hold a section tag such as `[Chorus]`, and it scores lyrics with and without repeated lines.

## 4_classifier

**Update:** `max_features=1_500_000` became `max_features=None` (keep every n-gram that passes `min_df` and `max_df`). The cap was never reached (867,342 n-grams), and the rerun gave the same validation report and a byte-identical `submission.csv`.

Apart from that, code and outputs are unchanged. Only text changed: two typos in the introduction, and a new conclusion that reports the measured numbers (validation 0.6085 on 26,937 songs; Kaggle 0.6281) and drops the claim that the model needs "10% of the time" of a neural network, which we never measured on the same setup.

## 5_appendix

The opening text, the historical benchmark table (with the vocabulary-size row), the vocabulary-size section and the complete-fold search record are kept as they were on 21 December. Two sections are added after them: EDA supporting descriptions (featured artists, most-viewed credits) and the structure-clustering experiment (not adopted, 21,882 proposed label changes). Their code is commented and their saved outputs are kept.

## Code style

All active code in notebooks 1 and 2 follows the student style: no `lambda`, no `next(...)` generator tricks, no nested comprehensions, loops written out, lines up to about 100 characters, and no leftover blank lines where comments used to be. Examples:

- `.agg(pct=('has_profanity', lambda s: 100 * s.mean()))` became a `has_profanity * 100` column averaged with `'mean'`.
- `PROJECT_ROOT = next((path for path in ...), None)` became a two-folder `for` loop.

We checked these rewrites by running the notebooks again: every text output of EDA (25 code cells) and preprocessing (22 code cells) is identical to before.

### Screenshots: code before and after

**Profanity counts (EDA).** `lambda`s and a nested generator became named functions and loops.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/code_profanity_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/code_profanity_after.png" width="100%"></td>
</tr>
</table>

**Finding the project folder (preprocessing).** `next(...)` over a generator became a plain loop.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/code_root_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/code_root_after.png" width="100%"></td>
</tr>
</table>

**Normalising the lyrics (preprocessing).** The `lambda` wrapper was not needed: `normalize_lyrics` already skips missing values.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/code_normalise_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/code_normalise_after.png" width="100%"></td>
</tr>
</table>

## Abstract and project conclusion (final round)

| Before | After | Why |
|---|---|---|
| A 239-word abstract in a stiff, technical register (and an older 320-word version on `conclusion_correction`). | A 252-word abstract in plain academic English that follows the guidelines' order: context, question, data problems, hypothesis, method, results (0.6085 validation, 0.6281 Kaggle) and what we conclude. | The guidelines ask for 200-300 words covering exactly these points; the new text reads like a person explaining the project. |
| A short classifier conclusion with a link to `DECISIONS.md`, which is not in the delivery. | A project conclusion in notebook 4: how our expectations changed, the data problems, what the sentiment analysis taught us, why we chose a simpler model over neural networks and the 0.6416 two-model vote, the integrity cleaning, and future work (audio, ensembles of stacks, genre specialists). | The guidelines' conclusion asks for a summary, a comparison with expectations, limitations and future work. |
| The sentiment notebook downloaded `punkt`, `punkt_tab` and `brown`. | It also downloads `wordnet`. | NRCLex lemmatises words with WordNet, so a fresh computer without it would stop with an error. Nothing else in the notebook changed. |

**Verified (21 December, 22:43):** the delivery `group_12_updated_final.zip` (22 files, 2.6 MB) was extracted into an empty folder with only `train.csv`, `test.csv` and `sample_submission.csv` added, and each notebook was run with Run All in its own fresh kernel: EDA 37 s, preprocessing 88 s, sentiment 52 min, classifier 47 min, appendix 1 s, no errors. Preprocessing rebuilt identical clean CSVs, and the classifier reproduced the same validation report and a `submission.csv` identical to the delivered one.

## How it was verified

| Check | Result |
|---|---|
| EDA and preprocessing run from a fresh kernel, in a separate copy of the project with no Genius API key | Both passed: EDA 43 s, preprocessing 125 s, no errors. |
| Same results after the style rewrites | Every text output of the 25 EDA and 22 preprocessing code cells is identical to before the rewrite. |
| Classifier inputs | `clean_train.csv`, `clean_val.csv` and `clean_test.csv` written by the rerun are identical to the committed files, all columns and rows. |
| Classifier | Its code is untouched. A full rerun on the regenerated files (started by Codex) printed the same validation outputs (262 boosting rounds, same report); only the timing differs. Its final refit wrote a `submission.csv` byte-identical to the committed one (same MD5). |
| Unit tests | 64 tests pass, including new checks of the artist rule (inferred, unresolved and a real name containing "Genius") and of the year rules. |
| Delivery ZIP (`tools/build_delivery.py`) | 34 files, 13.7 MB (limit 50 MB), now includes `data/genius_cache.csv`, so preprocessing runs offline. |

Not done: the sentiment-notebook part of the plan (kept as the colleague's version on purpose).

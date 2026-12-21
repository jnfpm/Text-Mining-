# Notebook improvements: before and after

Branch `Cicero`, 21 December 2026. This file is for the group: it says what changed in each notebook, why, and how we checked it. The full plan is in `improvements.md` and every decision is logged in `DECISIONS.md` (section 9).

**What did not change.** The classifier (notebook 4) has exactly the same code, settings and submission. The `id`, `lyrics` and `tag` columns of `data/clean_train.csv`, `clean_val.csv` and `clean_test.csv` are identical to before (107,746 / 26,937 / 33,742 rows), so the model sees the same data. Validation macro F1 stays **0.6085**. The Kaggle score of the submitted file is **0.6281**. These two numbers come from different song sets, so they are not compared with each other. Year handling (corrections, imputation, which years are plotted) was not changed, as agreed. The sentiment notebook was not changed either (see below).

## Visual summary

![Notebook sizes before and after](docs/before_after/notebook_sizes.png)

What moved where:

```mermaid
flowchart LR
    E["1_EDA<br/>featured-artist counts<br/>most-viewed artists"] --> A1["5_appendix<br/>EDA supporting descriptions"]
    P["2_preprocessing<br/>structure clustering<br/>(21,882 proposed relabels)"] --> A2["5_appendix<br/>Structure clustering: not adopted"]
    S["3_sentiment_analysis"] --> S2["unchanged<br/>(colleague's version)"]
    C["4_classifier"] --> C2["same code and submission<br/>new conclusion text"]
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

## Size of the notebooks

| Notebook | Cells before | Cells after | Markdown characters before → after |
|---|---:|---:|---|
| 1_EDA | 98 | 91 | 17,220 → 17,186 |
| 2_preprocessing | 84 | 75 | 17,460 → 13,848 |
| 3_sentiment_analysis | 87 | 87 | unchanged |
| 4_classifier | 42 | 42 | 24,252 → 24,158 |
| 5_appendix | 25 | 42 | the material moved out of notebooks 1 and 2 |

The main notebooks got shorter. Detailed side analyses of notebooks 1 and 2 moved to the appendix with their saved outputs, and their code stays commented there.

## 1_EDA

| Before | After | Why |
|---|---|---|
| No project abstract or research questions, although notebook 4 pointed to them. | Abstract, three research questions and two related studies (Fell and Sporleder 2014; Napier and Shamir 2018) at the start. | The brief asks for an abstract and related work; every notebook now answers one of these questions. |
| Pie chart of genres. | Bar chart with counts and percentages (pop 41.3% … country 2.6%, 16 pop songs per country song). | Bars are easier to compare; the shares explain why we use macro F1. |
| Artist ranking only. | Ranking next to real titles: `Genius English Translations` (555 records) has titles like "Ferbinho - Lionel English Translation", which is why preprocessing can recover the artist. | Shows the evidence behind the correction instead of only announcing it. |
| Count of years before 1900 only. | Examples of records with year 1 next to real 19th-century texts (Dickens 1846, Marx 1867). | Not every old year is an error, so we review them instead of deleting them. |
| Duplicate counts. | Same counts plus one conflicting example (the same Stevie Wonder lyrics labelled `rb` and `pop`). | Keeping one copy does not tell us which genre is true. |
| Literary `misc` texts mentioned in passing. | Small table of the top `misc` credits (Emily Dickinson, KJV Bible, Abraham Lincoln) with their line counts and line lengths. | Explains why `misc` lyrics are so long and why `misc` sentiment mixes text types. |
| Ends with a list of steps. | Ends with a table "evidence → decision". | Links every preprocessing step to what EDA found. |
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

**Genre balance.** The pie chart became a bar chart with counts and percentages.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_genres_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_genres_after.png" width="100%"></td>
</tr>
</table>

**Artist frequency.** The ranking now shows real titles, which explain why the translation account can be corrected.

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

**Who is behind `misc`?** A small table of the top `misc` credits and their layout replaces a long artist list.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/eda_misc_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/eda_misc_after.png" width="100%"></td>
</tr>
</table>

**From EDA to preprocessing.** The closing list became an evidence → decision table.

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
| Artist fix without before/after. | Table of original credit → inferred credit, the cases the rule could not fix, and coverage: 590 of 606 flagged training rows; 5 still unresolved after the saved Genius answers. | Coverage is not proof the name is right; the notebook now says so. |
| Several duplicate checks repeated. | One audit plus assertions that no training lyric repeats and none is shared with test. | Same result, fewer cells. |
| No overall count. | Flow table: 134,967 raw → 284 removed → 107,746 train + 26,937 validation; all 33,742 test ids kept in order. | One place to check that the numbers add up. |
| Clustering experiment that proposed relabelling 21,882 songs. | Short note "not adopted"; the full experiment is in the appendix. | Clusters overlap genres; changing labels without checking them is not justified. |
| Normalisation described only. | Three before/after examples (curly apostrophes and special spaces become plain ones) and the count of changed texts (50,614 of 134,967). | Shows that only formatting changes. |

### Screenshots: 2_preprocessing

**Which findings need a change?** The opening links each EDA finding to a step and to what stays uncertain.

<table>
<tr><th>Before</th><th>After</th></tr>
<tr>
<td valign="top"><img src="docs/before_after/prep_findings_before.png" width="100%"></td>
<td valign="top"><img src="docs/before_after/prep_findings_after.png" width="100%"></td>
</tr>
</table>

**Artist correction.** Original credit next to the inferred one, cases the rule cannot fix, and the coverage line.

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

**Unchanged.** It is a colleague's work, so it stays exactly as committed on 21 December (`a52037e`), including its conclusion with the measured numbers, and `tools/sentiment_analysis.py` stays as it was too.

The Codex plan had proposed changes here: keeping sung bracketed lines, computing the song arc from all lines, an NRC heatmap by genre, threshold and repetition checks, and moving NMF, subjectivity and TTR to the appendix. A rerun with those changes was started and then stopped on purpose, and every one of those changes was undone. The colleague can still take them from `improvements.md` (Task 4) if they want them.

The EDA and preprocessing text that mentions sentiment was adjusted to describe the notebook as it is: it removes lines that only hold a section tag such as `[Chorus]`, and it scores lyrics with and without repeated lines.

## 4_classifier

Code and outputs are unchanged. Only text changed: two typos in the introduction, and a new conclusion that reports the measured numbers (validation 0.6085 on 26,937 songs; Kaggle 0.6281) and drops the claim that the model needs "10% of the time" of a neural network, which we never measured on the same setup.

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

Yes. The plan includes **visuals that explain both the finding and the decision it supports**:

| Visual | What it explains |
|---|---|
| Artist corrections: before/after examples and counts | How titles helped recover artist credits, and where the rule failed. |
| Dataset-flow table | Which records were retained, removed or assigned to each split—and why. |
| Genre distributions and lyric-structure plots | Why class imbalance matters and why layout features were considered. |
| VADER/TextBlob agreement matrix | Where the tools agree and which sentiment labels cause disagreement. |
| Genre-by-emotion heatmap | How lexical emotion patterns differ across genres. |
| Temporal plots with sample sizes | Whether apparent trends have enough supporting observations. |
| Song-position sentiment curves | How scores change through the original lyric sequence. |

Each will have **a question before it, instructions for reading it, and an interpretation afterwards**, including limitations.

<proposed_plan>
# Notebook quality audit and revision plan — `Cicero`

## 1. Goal and scope

I audited `Cicero` at commit `a52037e`, including notebook code, Markdown, saved outputs, selected figures, supporting functions, raw metadata and the project brief.

**The main opportunity is to connect observations, investigation and decisions.** The notebooks contain useful findings, but often move straight from displaying a result to announcing a preprocessing step. Several conclusions also need analytical corrections before stronger storytelling would be justified.

The final classifier remains fixed: character TF-IDF → linear SVM → boosted trees using six SVM scores and eight layout measurements. Its recorded validation macro F1 is **0.6085**.

Following your preferences, the revision will combine narrative improvements with targeted analytical fixes, keeping the main notebooks focused and supporting experiments in the existing appendix.

The assignment explicitly awards **3 marks for notebook quality and storytelling** and expects every included cell to have a clear purpose. It also requires a 200–300-word abstract, related work, interpretation and conclusions.

:codex-file-citation{path="C:/Users/CíceroSantos/text_mining_project/Text-Mining-/Text Mining Project 26_27.pdf" purpose="source"}

## 2. What the audit found

| Priority | Finding | Required improvement |
|---|---|---|
| High | **The project introduction is incomplete.** EDA lacks the shared abstract and research questions that the classifier says it contains. | Restore the overall project framing and connect both objectives. |
| High | **The artist discovery is underdeveloped.** EDA identifies 555 records credited to Genius English Translations; preprocessing resolves 590 of 606 flagged training records through titles. | Show the investigation, examples, rule, measured coverage and unresolved cases as one connected story. |
| High | **Year reporting confuses confirmation with correction.** Of 265 accepted cached years, 244 equal the original year and 21 change it. “260 confirmed dates” actually counts accepted dates still before 1900. | Report unchanged, corrected and unresolved dates separately. |
| High | **Temporal sentiment uses imputed dates without identifying them.** There are 312 imputed training years. The 1970s rap point can contain at most six songs. | Preserve date provenance, exclude imputed dates from primary temporal analysis and expose small groups. |
| High | **Sentiment cleaning removes every standalone bracketed line.** That includes potentially sung text; I found `[Hope you would love me there...]` in the data. | Remove recognized annotations and credits while retaining other bracketed text. |
| High | **The song arc changes the sequence being studied.** Positions are calculated after removing repeated lines. | Use the original cleaned line sequence, including repeated choruses, for the primary arc. |
| High | **Clustering is framed too close to label correction.** Its majority rule proposes changing 21,882 labels without establishing that those labels are wrong. | Present it as an exploratory approach that was not adopted; retain recorded labels. |
| Medium | **Some conclusions exceed the evidence.** Similar standard deviations do not establish that lyrics “did not become more polarised”; low lexicon scores do not establish an artist’s emotions. | Use precise descriptions of the measured quantities and their limitations. |
| Medium | **Several figures obscure their intended comparison.** The NRC chart averages genres together, although the question concerns differences between genres. | Use a genre-by-emotion heatmap; clarify denominators, weighting and group sizes throughout. |
| High | **Delivery reproducibility has drifted.** The current preprocessing uses the Genius cache, but the ZIP builder does not include it. Saved execution counts also do not demonstrate one fresh, sequential run of the current notebook set. | Fix packaging and verify fresh-kernel execution after revision. |

## 3. Implementation tasks

### Task 1 — Establish one project narrative

Add the shared abstract and introduction to EDA, then make every notebook explain its contribution to these questions:

- What does the dataset actually contain, and which problems need intervention?
- Which properties of lyrics distinguish the recorded genres?
- What sentiment patterns do the tools detect, and how sensitive are they to our choices?
- Which conclusions remain supported after accounting for dataset and measurement limitations?

Use relevant published work to establish expectations: lyrics and structural features in [Fell and Sporleder](https://aclanthology.org/C14-1059/), and temporal sentiment patterns in [Napier and Shamir](https://doi.org/10.1525/jpms.2018.300411). Explain differences in datasets and methods rather than implying a direct replication.

Write in clear English using “we” for documented actions. Present the investigation in a logical reading order without inventing a historical sequence of discoveries.

### Task 2 — Rebuild EDA around investigations

In [1_EDA.ipynb](C:/Users/CíceroSantos/text_mining_project/Text-Mining-/Notebooks/1_EDA.ipynb), organize the main findings into connected investigations:

| Investigation | Evidence to show | Decision it supports |
|---|---|---|
| Why is a translation account the most frequent artist? | Artist ranking, actual titles, recognizable separators and counterexamples. | Infer credits conservatively; use cached lookups for unresolved records. |
| Are all records conventional songs? | Literary authors, selected `misc` records, unusually long lines and low repetition. | Retain the supplied category; qualify statements about “songs” and genre sentiment. |
| Are strange years always errors? | Examples of implausible dates alongside legitimate historical texts. | Review suspicious dates rather than rejecting everything before 1900. |
| Can repeated text distort evaluation? | Duplicate groups, conflicting labels and overlap before/after normalization. | Remove duplicate training exposure while preserving test IDs. |
| Which textual properties might help classification? | Length, repetition and annotation distributions, including their overlap. | Motivate layout features as hypotheses; leave proof of predictive benefit to modelling experiments. |
| What complicates sentiment comparisons? | Profanity, repeated choruses, uneven decade coverage and changing genre composition. | Preserve linguistic cues and conduct sensitivity checks. |

For each investigation, use **question → code/output → interpretation → decision or remaining uncertainty**.

Replace the class-distribution pie chart with a count-and-percentage bar chart. Consolidate redundant artist rankings; move collaboration counts and other descriptive tables without downstream consequences to the appendix.

Correct “most frequent artist entry” versus “most of the dataset”: the translation account is prominent in the ranking, not a majority of records.

### Task 3 — Make preprocessing demonstrate its effects

In [2_preprocessing.ipynb](C:/Users/CíceroSantos/text_mining_project/Text-Mining-/Notebooks/2_preprocessing.ipynb):

- Add a compact table linking each EDA finding to its preparation step.
- Show artist correction examples with original credit, title, inferred credit and correction source. Include failures and a legitimate name containing “Genius”.
- Report the title-rule coverage separately from its unmeasured accuracy. Explain that an inferred name is not independently verified authorship.
- Describe Genius lookups as reuse of saved responses during normal execution.
- Correct the date counts and retain a `year_source` column.
- Show normalization examples where whitespace or punctuation changes, while meaningful text remains.
- Replace repetitive duplicate checks with one before/after summary and a representative conflicting-label example. Explain that choosing a retained row does not establish the true genre.
- Finish with a dataset-flow table reconciling raw rows, removals, split sizes and exported files.

Keep existing artist repair, duplicate retention, split settings and classifier input values unchanged. Known unmatched translation-account forms remain documented limitations.

Move the clustering experiment to the appendix. Keep a short conclusion in preprocessing: structural clusters overlap genres, so their majority labels were not accepted as corrections.

### Task 4 — Make sentiment analysis answer questions convincingly

In [3_sentiment_analysis.ipynb](C:/Users/CíceroSantos/text_mining_project/Text-Mining-/Notebooks/3_sentiment_analysis.ipynb), organize the main analysis around three stages.

**First, establish what is being measured.**

- Show a preparation flow: training records → nonempty cleaned text → detected-English subset.
- Explain that language-detection confidence is a model score, not a calibrated probability.
- Apply selective annotation cleaning, with before/after examples.
- Keep deduplicated-line means as the primary song summary, but show the measured effect of retaining repetitions.
- Retain whole-song versus line-mean comparison; explain why these answer different questions.
- Add a VADER/TextBlob label-agreement table and explain selected disagreements through the expressions the tools score.
- Keep ±0.05 as the declared convention; add a small sensitivity comparison at ±0.025 and ±0.10 without tuning a preferred threshold.

**Then, answer the substantive questions.**

- Combine duplicate genre sections into one comparison containing counts, score distributions and sentiment-label shares.
- Replace the pooled NRC bar chart with a genre-by-emotion heatmap. Explain its denominator includes positive/negative associations as well as emotions.
- Consolidate temporal analysis into overall and within-genre views. Exclude imputed dates from primary figures, show counts, leave gaps where a genre-period has fewer than 30 songs, and label the actual observed year range.
- Rename popularity questions to ask about **association**, not impact. Report overall and within-genre Spearman correlations alongside the existing median-view comparisons.
- Compute the song arc using all cleaned lines in their original order, averaging within each song before averaging across songs. Display contributing counts.

**Finally, distinguish findings from limitations.**

Replace claims about emotional truth, polarization or causal effects with statements about observed lexicon scores. Treat agreement between lexical tools as agreement, not validation.

Move detailed NMF, subjectivity, TTR and sentiment-feature classification experiments to the appendix. Keep short findings in the main narrative where they answer a project question. Clearly distinguish the small historical TF-IDF sentiment ablation from evaluation of the final classifier.

### Task 5 — Improve presentation and the defence narrative

Apply one consistent editorial standard across the notebooks:

- A short question before each analytical block.
- A specific interpretation after its output.
- A clear decision, limitation or transition.
- Consistent genre names, colours, number formatting and terminology.
- Visible sample sizes, units, aggregation rules and any clipped plotting ranges.
- Compact example tables instead of large raw-data dumps.
- Working contents links and transitions between notebooks.

Use `/student-python-style` for changed code, with explanations in Markdown and no active inline comments, following your existing preference.

Repair the classifier introduction links and conclusion without changing its computation. State its recorded results and documented trade-offs; remove unsupported claims such as universally requiring “10% of neural-network training time”.

End with one project-level conclusion answering the opening questions and separating classification performance from sentiment findings.

### Task 6 — Keep implementation and delivery lean

- Modify the existing notebooks and necessary utilities; introduce no new orchestration layer.
- Add `year_source` to prepared CSVs, distinguishing original, cached-confirmed, cached-corrected, imputed and unresolved values.
- Preserve the ordered `id`, `lyrics` and `tag` inputs used by the final classifier.
- Keep metadata excluded from every genre predictor; use an explicit sentiment-feature whitelist in the appendix experiment.
- Retain experimental code and outputs with clear provenance in the existing appendix; expensive experiments remain commented for delivery.
- Include the Genius cache in the delivery allowlist.
- Remove unnecessary import-time NLTK downloads from the active preprocessing path; document and verify resources actually required.
- Record tasks and completion evidence in the existing project task log.

## 4. Verification and acceptance criteria

1. **Narrative traceability:** Every substantive conclusion points to a visible result or an appropriate reference. Every retained analytical section answers a question.
2. **Classifier preservation:** Ordered classifier inputs and hyperparameters match the baseline before revision. Metadata additions cannot enter its feature matrix.
3. **Targeted correctness checks:** Test inferred and unresolved artist examples, year provenance, preservation of sung brackets, removal of known headers, repeated-chorus positions, short songs and sparse temporal groups.
4. **Fresh execution:** Run notebooks 1–3 from clean kernels with the real dataset. Recompute affected sentiment outputs and update every dependent numerical claim.
5. **Compatibility:** Run notebook 4 with its frozen parameters and commented search to verify the revised exports remain compatible.
6. **Presentation review:** Inspect rendered figures and tables for clipping, unreadable labels, misleading scales and broken navigation.
7. **Clean delivery:** Test the extracted package with the supplied datasets, installed requirements and no Genius API key or pre-existing checkpoints. Confirm required caches/resources are included and the archive stays below 50 MB.

## 5. Defaults

Implementation stays on `Cicero`. The final model, lyrics-only boundary and recorded genre labels remain fixed. Full-corpus sentiment analysis remains the default; affected results are recomputed rather than retaining stale conclusions.

The intended outcome is a notebook report the professor can follow and question: **what we noticed, how we investigated it, what we changed, and what the evidence still cannot establish.**
</proposed_plan>

---

# Implement the notebook improvements on `Cicero`

## Scope and records

Preserve the existing notebooks and useful analyses. Improve them incrementally, keeping the final classifier and its lyrics-only inputs unchanged.

Before editing:

- Save the **entire previously approved plan verbatim** in `improvements.md`, followed by these amendments and a progress checklist.
- Continue the implementation decision log in the existing `DECISIONS.md`: decision, reason, affected section and verification evidence.
- Create `befor_and_after.md` with a concise comparison for colleagues: previous behaviour, revised behaviour, justification and validation.
- Record baseline notebook sizes, classifier inputs and current results. Preserve the unrelated vocabulary-size experiment currently in the working tree.

**Amendment:** preserve the current year handling in sentiment analysis. Do not introduce year-provenance filtering, exclude imputed years, change imputation or impose new temporal eligibility thresholds. Improve captions and disclose limitations without changing those rules. Correct inaccurate reporting of existing year corrections in preprocessing.

## Implementation checklist

- [x] **Restore the shared project framing.** Add the required abstract, research questions and brief related work; repair cross-notebook references. Include the recorded validation macro F1 of 0.6085 and the newly documented Kaggle score of 0.6281, clearly distinguishing their evaluation sets.

- [x] **Improve EDA in place.** Retain useful exploration. Connect artist rankings to actual title examples and subsequent corrections; connect unusual `misc` records to their structural characteristics; explain duplicates, imbalance, annotations and repetition through their downstream consequences. Add focused evidence tables and improve selected existing figures.

- [x] **Demonstrate preprocessing effects.** Show before/after examples, correction coverage, unresolved cases and a compact dataset-flow table. Distinguish inferred metadata from verified facts. Preserve existing splits, duplicate-retention rules and classifier input values. Move experimental cluster-based relabelling to the appendix with an explanation of why it was not adopted.

- [ ] ~~**Strengthen sentiment analysis.**~~ *Not done on purpose (21 December): the sentiment notebook is a colleague's work, so it and `tools/sentiment_analysis.py` stay as committed. The started rerun was stopped and the changes reverted.* Preserve sung bracketed text while removing recognized annotations. Show tool agreement, disagreement examples and repetition sensitivity. Calculate the primary song arc from the original cleaned line sequence, including repetitions. Use a genre-by-emotion heatmap. Improve interpretation of popularity associations, neutral thresholds and lexical limitations. Preserve the existing year-handling policy.

- [x] **Keep the main narrative focused.** (notebooks 1 and 2) Consolidate repeated sections. Retain short findings from secondary analyses in the main notebook and preserve their detailed code and evidence in the existing appendix. Clearly label historical results and optional experiments.

- [x] **Polish the presentation.** (notebooks 1, 2 and 4) Give each analytical block a question, readable output and concise interpretation. Use consistent labels, colours, units and sample sizes. Repair the classifier’s narrative and unsupported comparisons without changing its computation.

- [x] **Verify reproducibility and packaging.** Include the Genius cache in delivery, remove unnecessary active-path downloads, verify required resources and run the notebooks from clean kernels. Check the extracted delivery without a Genius API key or existing checkpoints.

- [x] **Complete the records.** Update `befor_and_after.md` with actual outcomes and limitations. Mark tasks complete only after their checks pass; explicitly identify any excluded or unfinished work.

## Compactness and code requirements

- Follow `/student-python-style`: simple names, straightforward steps and small functions only where useful.
- Put explanations in Markdown; retain your preference against active inline comments.
- Reuse existing utilities and libraries. Add no orchestration scripts.
- Keep main-notebook cell counts at or below their current totals: **EDA 98, preprocessing 84, sentiment 87**.
- Keep Markdown growth below 10% per notebook, aiming to shorten repeated explanations.
- Preserve useful displaced material in the appendix.
- Use small representative examples rather than large dataset dumps.

## Acceptance checks

- Every substantive conclusion has visible supporting evidence.
- Every main visualization explains how to read it and what it establishes.
- Test annotation removal, sung brackets, repeated choruses, short songs and unresolved metadata examples.
- Verify unchanged ordered classifier `id`, `lyrics` and `tag` inputs and frozen hyperparameters.
- Recompute affected sentiment results and update dependent prose.
- Run notebooks 1–3 from fresh kernels, then verify classifier compatibility with its search commented.
- Inspect rendered figures, navigation and tables.
- Verify the delivery archive contains required resources and remains below 50 MB.

All work remains on `Cicero`, with progress and decisions recorded as implementation proceeds.

## Implementation record

The full plan was recovered verbatim from the previous conversation (message 12717), followed above by the approved implementation attachment. The later amendment overrides every proposal for year provenance, temporal filtering or new temporal thresholds. No year_source column is added. Only reporting of existing date corrections changes.

- [x] Record baseline and preserve unrelated vocabulary experiment.
- [x] Implement notebook and utility changes (EDA, preprocessing, appendix, classifier text, README, delivery list).
- [x] Execute fresh-kernel checks and compare ordered classifier inputs (EDA and preprocessing; exported CSVs identical).
- [x] Inspect figures and validate the delivery ZIP (13.7 MB, includes the Genius cache).

Codex stopped after executing EDA and preprocessing. The remaining work was finished by Claude Code on 21 December; see `DECISIONS.md` section 9 and `befor_and_after.md`.

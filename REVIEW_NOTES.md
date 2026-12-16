# Review notes for the preprocessing, sentiment and EDA notebooks

These points come from the external project review (`reports/project_review_2026-12-15.md`, items 29–40).
The notebooks below belong to their authors and were **not changed**. Each point gives the place, the problem
and a suggested fix, so the authors can decide what to apply. Cell numbers count all cells from 1, including
Markdown (P = preprocessing, S = sentiment_analysis, E = EDA).

## Preprocessing notebook

1. **Cluster relabelling is presented as a training recommendation (P71–82, `tools/clustering.py`).**
   The most important point. Changing a song's genre to its structure cluster's majority genre changes
   21,882 of 107,746 labels, including 1,311 of 2,769 country and 2,570 of 4,957 R&B songs, all moved to pop,
   rap or misc. Inertia and silhouette measure how compact and separated the clusters are, not whether the
   genre labels are right; silhouette at k = 9 (0.4466) barely beats k = 3 (0.4462) on one sample.
   *Suggested fix:* call the clusters exploratory, keep the original labels as the target, and export
   suggestions as a separate column. P77 promises a `tag_original` column that P78 drops on export.
   (The genre classifier does not use `clean_train_clustering.csv`.)
2. **Duplicate conflicts are resolved silently (P40–50, `tools/preprocessing.py`).** The EDA finds 13 groups of
   identical lyrics with different genres; title and year rules keep one row without a report.
   *Suggested fix:* save the kept and removed IDs, the competing labels and the reason.
3. **Test-aware deduplication should be disclosed (P41).** Training songs whose lyrics also appear in
   `test.csv` are removed. No test labels are read, but the training set depends on the test lyrics.
   *Suggested fix:* one sentence saying so; rename `y_test` to `submission_template`, since it has no labels.
4. **Two splits, one explanation (P54–61, P83).** The seed-42 random split shares artists between its training
   and validation files for about 58% of the validation songs. That is fine for its purpose, but the text
   should say why genre classification joins both files and splits again by artist (seed 39). The split keeps
   genre proportions; it does not equalise genre counts.
5. **Imputed years are mixed with observed years (P31–34, P54–68).** 312 missing years are imputed and 35 are
   fractional. *Suggested fix:* keep observed year, estimated year and lookup status in separate columns and
   use observed years for trends.

## Sentiment analysis notebook

6. **Causal wording (S70).** "Impact" of genre or decade on sentiment should be "association".
7. **Agreement is not accuracy (S29–38, S68–80).** Spearman, agreement and Cohen's kappa between VADER and
   TextBlob show that the tools agree, not that either is right (there are no human labels). The ±0.05
   threshold is a convention. *Suggested fix:* say so, add a 3 × 3 agreement table and a threshold sensitivity
   check.
8. **Sparse time cells (S49, S64–76).** Some genre–period cells are tiny (the 1970s have six rap songs).
   *Suggested fix:* show counts per cell, suppress sparse comparisons; standard deviation alone does not show
   "polarisation".
9. **Two line versions (S23–31, S45–47).** All lines and unique lines are both scored but only one is analysed;
   removing repeats changes what "the end of a song" means. *Suggested fix:* show both or label the result.
10. **Sentiment classifier (S82–86).** The small gain (0.423 → 0.426) uses random folds that can share artists,
    with no uncertainty. The text says 49.8% where the table shows 0.497. *Suggested fix:* grouped folds or a
    caveat, and quote the displayed number.
11. **Emotion chart (lines 582–590 of `tools/sentiment_analysis.py`).** It averages genre means equally but the
    title says song level. *Suggested fix:* retitle or weight by songs.

## EDA notebook

12. **Measurement definitions differ from the sentiment notebook (E62–79 vs S79).** EDA keeps repetitions and
    splits contractions; sentiment's type-token ratio drops repeats and keeps contractions. TTR also depends on
    length. *Suggested fix:* one sentence noting the difference, or fixed-length windows when comparing.
13. **Small leftovers.** E92 contains a review note; E78 treats empty lyrics as missing while clustering uses
    zeros; E98's proposed stopword and punctuation experiments are not part of the transformer search.

## Repository

14. `requirements.txt` lists `wordcloud` and `better-profanity`, which the EDA and sentiment notebooks need;
    some local environments do not have them installed.

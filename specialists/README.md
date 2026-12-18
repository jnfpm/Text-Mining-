# Genre specialists

This isolated experiment reads the original comparison's saved training scores and validation predictions. It leaves the original selection, holdout and submission alone.

## Reproduce the selected check

```powershell
.\.venv\Scripts\python.exe -B -m specialists.compare 20261218_005231_898713_096891cebc9dc5d2 --models M12 --only both_weighted_raw_0.5
.\.venv\Scripts\python.exe -B -m unittest specialists.test_compare
```

Replace the run ID for a different completed comparison with matching cached features. Omit `--only` for the exploratory sweep. Results are saved in a new local directory under `specialists/results`.

## Decision rule

M12 uses character TF-IDF after line deduplication and smaller boosted trees. For each of country and R&B, train one binary tree model against each of pop, rock and rap. For every outer training fold the six models see the inner out-of-fold margins of the raw character and word SVMs plus the 16 raw layout features. Each training song receives the inverse F1 of its genre from the first SVM on those inner predictions, floored at 0.1 before inversion.

If the two leading genres match a supported pair, divide the target's score by the total for that pair. Average this share with the binary specialist's score and redistribute the same total. Other scores stay fixed. For example, country at 0.30 and pop at 0.40 give country 0.30 / 0.70 of their combined score. A specialist assigning country 0.70 raises its share to about 0.564, so country moves to 0.395 and pop to 0.305. These weighted model scores are not calibrated estimates of true genre frequencies.

The hard-voting alternative uses the original prediction and two binary predictions. This is a selective adaptation of scikit-learn's [pairwise classification](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsOneClassifier.html) and [voting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html).

## Screening result

The 15,000-song sample had 12,000 development songs and 3,000 reserved songs. Across five development folds, the 50/50 weighted vote improved all six parent models in the second sweep. M12 rose from 0.57835 to 0.58218. Country rose from 0.32698 to 0.33948 and R&B from 0.30375 to 0.31038. The difference was positive on three folds. A paired bootstrap interval on pooled predictions ranged from -0.00111 to +0.00886. Screening many variants can exaggerate apparent gains. The larger comparison reuses some songs, so it is a robustness check. No specialist score has been obtained on the reserved holdout or Kaggle.

# Lyrics model selection plan

Run from the root of the repository with CUDA PyTorch, the dependencies in
`requirements-gpu.txt` and the NLTK stopwords and WordNet corpora available.
The first use of a checkpoint may need an internet connection to Hugging Face.
Every completed trial keeps its weights. Allow tens of GB of free space.
Keep the laptop plugged in with its lid open. The runner requests that Windows
stay awake and prints a local TensorBoard link.

```powershell
.\.venv\Scripts\python.exe -u -m experiments.select_genre --hours 24
```

For a small installation check, add `--quick --models tfidf textcnn han`.
A quick check uses a balanced sample, one epoch and only 60 submission rows.
Its scores and CSV are unsuitable for a competition entry.

## 1. Separate the songs before tuning

The six tags are mutually exclusive. The primary metric is macro F1 across the
six genres. Micro F1 equals accuracy for this task. Raw argmax is the shared
decision rule. Validation can replace it with per-class score offsets or a
false-positive cost. In either case exactly one genre wins.

The split groups the same normalized artist, exact normalized copies and near
copies transitively, including covers. Near copies have at least 0.78 Jaccard
similarity between sets of three-word sequences. This heuristic can miss heavily
edited versions. Use `--copies-only` for a separate experiment that allows
artists across partitions. Artists and other metadata never enter a classifier.

The grouped split is approximately 80% training, 10% validation and 10% labelled
holdout. The previously reviewed exclusions apply to training only. Every trial
uses the same validation IDs. The unlabelled competition file supplies submission
IDs and lyrics. It plays no role in fitting, decision tuning or holdout scoring.

## 2. Compare models under one wall-clock limit

| Share of total time | Work |
| --- | --- |
| First 38% | Prepare splits and screen models in rounds on a shared pilot of about 6,750 training songs. |
| Through 80% | Try full-training fits of the strongest settings per family. Repeat the best completed neural fit with seeds 73 and 101 when time permits. |
| Remaining time | Freeze choices, export submissions, measure holdout performance and explain validation decisions. |

The allocation includes downloads, cleaning, training and prediction. A trial
runs in a separate process with its own deadline. A completed epoch can survive
a timeout in a later epoch. Two consecutive failures remove that family from
further screening. A fixed time budget cannot guarantee a particular trial
count, a full-data fit for every family or a score above 0.61.

Each family starts with a natural-text control and a style-feature comparison.
Optuna TPE proposes combinations between matched research trials. Each family
has its own history. `config.py` lists the candidate options and checkpoints.
`selection_plan.py` defines the controls and compatible settings. The scheduler
runs trials in rounds. Slower models can finish fewer epochs.

| Model | Main comparison |
| --- | --- |
| TF-IDF and linear SVM | Word and optional character n-grams, feature count, C and class weights. Raw margins are saved. Softmax of margins supplies normalized scores for ensembles. These scores are uncalibrated. |
| TextCNN | Three parallel word filters of width 3, 4 and 5, followed by global max pooling. |
| HAN | Tsaptsinos (ISMIR 2017) with word and line BiGRUs, learned context vectors, 50 units per direction, 100-dimensional trainable embeddings and 30,000 training words. The control learns GloVe on this training split, uses RMSprop and 60 lines of 10 words. Compare 10 sections of 60 words and uniform pooling. |
| RoBERTa | Existing four-piece probability average with one song-level loss, plus alternative reading policies. |
| DeBERTa-v3 and XLM-RoBERTa | Encoder comparisons using the same song splits and shared preprocessing choices. |
| ModernBERT | Controls at 512 and 1,024 tokens, subject to time. |
| Longformer | Extra 1,024-token pilot with a global first token in round three. |

The training-only GloVe initialization and six-genre dataset adapt the HAN paper.
The PyTorch models use skorch and the external validation songs for checkpoint
selection. The runner never splits pieces from the same song into separate sets.
One completed checkpoint per trial is retained by raw validation macro F1.

## 3. Interpret the experiments

The following numbers follow the supplied genre research brief. Check the
trial history before claiming that an experiment ran.

| Experiments | Implementation |
| --- | --- |
| 1 and 4 | Aligned RoBERTa and DeBERTa probability blend, grouped decision fitting and an optional 25% false-positive correction. |
| 2 and 5 | Focal loss with exponent 1, or LDAM margins from training counts. |
| 3 | One third of the token budget for a hook and the remainder for early and late verses. Use head and tail when a role is missing. |
| 6 | Average late weights from the same trajectory and compare with ordinary epochs. |
| 7 | Train RoBERTa to recover 15% masked tokens on training passages before classification. |
| 8 | Negative Manhattan distances to learned 64-dimensional genre anchors, with a projected linear control. |
| 9 | Learn passage weights or pool uniformly. Alternatives include overlapping chunks, line attention, collapsed lines, log repetition counts and multi-head pooling. |
| 10 | Two dropout passes with a symmetric KL penalty or a two-pass control. |
| 11 | TF-IDF similarities between adjacent four-line blocks, a missing-block indicator and connective counts. |
| 12 | Add rare/majority excerpt pairs from different training groups with equal soft targets. |
| 13 | Longformer pilot. |
| 14 | Diagnostic simulation on training groups. Hide 20%, calibrate on a different 20%, require two teachers to agree and weight accepted examples by 0.25. Real submission lyrics are never pseudo-labelled. |

Additional choices include style-cluster distances, repetition, vocabulary,
profanity and slang, VADER and NRC, casing, word forms and line structure.
All vocabularies, scalers and cluster centers are fitted on training songs.
A logistic combiner uses grouped cross-fitting on validation predictions
from the individual models. It is a validation stack, not a second training
pass through all the neural networks. The holdout provides the final estimate.

## 4. Read the results

Look inside `reports/selection_YYYY-MM-DD_HH-MM-SS/`.

- `session.json` and `splits.csv` record settings, genre counts, group IDs and folds.
- `trials.json` records settings, elapsed seconds, scores and failed trials.
  Trial folders preserve TensorBoard events, validation probabilities in NPZ,
  JSON metrics, fitted preprocessing and either a PyTorch state dictionary or an
  SVM pipeline. Neural histories include the checkpoint choice.
- `selection.lock.json` identifies the winner and the frozen rules. Each candidate
  uses its best validation score, which can come from the pilot when a larger
  fit failed or scored worse. The runner writes the lock before holdout inference.
- `final/submission.csv` contains the selected predictions in sample-submission
  order. The other CSV files are the frozen alternatives. The runner neither
  retrains on the holdout nor uploads a submission.
- `final/holdout.json` includes precision, recall, F1, support, average precision,
  confusion counts, diagnostic subsets and inference times. `against_roberta.json`
  reports paired changes and 95% bootstrap intervals over 500 group resamples,
  conditional on the fitted models.
- `training.png` and `final/*.png` show support, co-occurrence, measured truncation,
  per-genre comparisons, missed and extra labels, count differences and three cases.
  With one tag per song, co-occurrence is diagonal and count differences are zero.
- `explanations/` uses the same balanced sample of up to 32 validation songs per
  genre. It includes UMAP, neighborhood purity, edit sensitivity, word-deletion
  heatmaps, line and repeat occlusion, exact Shapley values over six word groups,
  a local ridge approximation and deletion checks against random words.
  The extra RoBERTa projection swaps back the pretrained encoder while keeping
  the passage pooling and features fixed. Its error colors are from the finalist.
  Neural models add embedding integrated gradients and, where supported, attention
  maps. Attention describes internal weights. Use deletion effects to check them.
  The local contrast uses the raw model margin before decision correction.

Recovery after the lock uses the original study directory. Replace the example
timestamp with the one printed by the terminal.

```powershell
.\.venv\Scripts\python.exe -u -m experiments.select_genre --evaluate reports\selection_2026-12-14_12-00-00 --hours 5
```

Reopen the event logs after a run with
`.\.venv\Scripts\tensorboard.exe --logdir reports`.
The historical results in the main README used different splits. Compare
models within this study when defending a gain.

## Completed run on December 14, 2026

The selected lyrics-only ModernBERT run used seed 73. It scored 0.6235 macro F1
on validation and 0.6166 on the artist-grouped holdout. The group reported a
Kaggle score of 0.6368 for the selected submission. The average of the two
ModernBERT seeds scored 0.6201 on the holdout. The original validation choice
determined the submission.

- [Selection and frozen decision rules](../reports/selection_2026-12-14_01-04-07/selection.lock.json)
- [Holdout scores](../reports/selection_2026-12-14_01-04-07/final/holdout.json)
- [Selected submission](../reports/selection_2026-12-14_01-04-07/final/submission.csv)
- [Model comparison](../reports/selection_2026-12-14_01-04-07/final/comparison.png)
- [Explanations for the submitted checkpoint](../reports/selection_2026-12-14_01-04-07/explanations/modernbert_73)

The repository includes the reports, figures, predictions, and TensorBoard
event files. The fitted models and preprocessing objects are in the local
run folder on the training machine.

# Classifier evidence

The actual model and its chosen hyperparameter dictionary are defined in notebook 4. No parameter JSON or trained weights are required.

`overnight_comparison.csv` and `overnight_folds.csv` record the previous complete-pipeline search: three outer folds, three inner folds, 216 tree candidates and the SVM. Each vocabulary was fitted within its training fold. Those results used bracket-credit cleaning. The final revision also removes recognized standalone production-credit lines; parameters were frozen to meet the 17:00 deadline, and the final notebook reports its separate validation evaluation.

`simplify_stack.csv`, `tree_grid.csv` and `tree_grid_confirm.csv` are earlier raw-text experiment records. Those earlier second-stage scores reused text features between folds and are not independent full-pipeline estimates. They explain historical decisions only. `model_evolution.md` distinguishes these protocols and the recorded Kaggle submissions.

`validation_report.csv` and `validation_predictions.csv` describe the final evaluation fit. `submission.csv` comes from a separate refit on all retained labelled songs. Generating it does not produce a new Kaggle score. `architecture.png` is the fallback diagram for viewers without Mermaid support.

The plot CSVs are evidence, not fitted model state. The original competition datasets are supplied separately.

In the historical comparison CSV, `seconds` measures candidate-level second-stage work. It excludes the shared TF-IDF/SVM fold preparation and is not an end-to-end training time.

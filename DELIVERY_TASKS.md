# Final revision — 19 December, deadline 17:00

This checklist supersedes the earlier acceptance record below. The user requested visible notebook logic, an optional experiment appendix, lyrics-only classifier inputs and no artist analysis or grouping in classification. On 19 December at 16:03 the user limited the work to 17:00: freeze the previously selected settings and do not rerun the large search.

- [x] Audit the current notebooks against the seven-page project brief.
- [x] Preserve current notebooks and results under reports/final_revision/before_revision.
- [x] Keep both credit-removal flags enabled and remove recognized standalone production credits.
- [x] Keep lyrics as the only model input and reject a full dataframe at the pipeline boundary.
- [x] Restore complete-fold historical figures instead of tree-only CV presented as pipeline CV.
- [x] Store the chosen settings as an independent literal notebook dictionary; freeze eight features, inverse-F1 weights, learning rate 0.05, seven leaves, L2 5 and minimum leaf size 100.
- [x] Pass every classifier code cell on a small synthetic dataset, including both fits and the submission.
- [x] Complete the final full classifier Run All, started at 16:06, and review its actual results: 2,489 seconds, 0.608528 macro F1 and 33,742 submission rows.
- [x] Add global narrative and clarify preprocessing provenance and sentiment methods.
- [x] Correct the optional benchmark appendix, cache identity and statistical conclusions.
- [ ] Run notebooks 1–3 from fresh kernels and review figures and navigation.
- [x] Verify the professor workflow in a clean folder containing only delivery files and the supplied CSV datasets (full data in notebooks 1?3; every classifier cell on a small real sample).
- [x] Verify and build the delivery ZIP under 50 MB without song datasets or weights: 33 files, 13,614,734 bytes, copied and verified in Downloads.
- [x] Commit and push only verified delivery files and integrate through the isolated branch based on the latest main.

The 36-combination tree grid is preserved as commented notebook code. Its optional full-pipeline CV and parameter selection passed a small single-candidate check. The chosen seven-leaf parameters are recorded independently as a literal dictionary. The extended search is deferred because of the deadline. Its existing results are historical evidence under bracket-credit cleaning, not a new evaluation of standalone-credit removal. The classifier parameters stay fixed before observing the revised validation result. The revised classifier and benchmarks do not load artist, title, year or views as predictors or grouping variables.

The full-data run completed every cell and both independent fits. All seven tree parameters match the literal notebook dictionary; the revised parameter and plotting cells were also executed in a fresh kernel. The complete final active code passed a small-data Run All, including an isolated delivery-folder test without parameter JSONs. Notebooks 1?3 passed with full data in that isolated folder, and sentiment passed with its NLTK search restricted to the bundled resources. The requirements resolver completed successfully.

During shutdown of the full-run kernel, Windows joblib printed temporary-resource cleanup KeyErrors. The runner exited successfully after saving the executed notebook and submission; no notebook cell reported an error.

# Earlier acceptance record

- [x] Read the project brief and student Python style guide.
- [x] Confirm the current Cicero notebook is the eight-feature character model.
- [x] Preserve the historical grid results and their provenance.
- [x] Reconstruct the model's evolution from dated experiment records.
- [x] Explain concepts beyond the class material and connect all four notebooks.
- [x] Compare the SVM and zero, four or eight layout features using complete training folds.
- [x] Test uniform versus inverse-F1 tree weights and smaller trees.
- [x] Select the simplest candidate within 0.002 macro F1 of the best training-CV mean.
- [x] Correct the classifier narrative, preprocessing and validation.
- [x] Embed normalization and annotation cleaning in the reusable prediction pipeline.
- [x] Define the pipeline before the optional search and independently load saved settings afterwards.
- [x] Verify every classifier code cell on a small synthetic dataset with the search commented.
- [x] Complete a first full run of all four delivery notebooks from fresh kernels.
- [ ] Rerun the final classifier after the last source changes and selected settings.
- [x] Review figures and final results against the displayed conclusions.
- [x] Record dependencies and instructions for a fresh installation.
- [ ] Integrate only delivery files with the latest main branch.
- [ ] Commit and push the verified changes.
- [ ] Build and inspect a delivery ZIP smaller than 50 MB without datasets or weights.

The first classifier execution completed in 4,058 seconds. On the reserved validation songs, the SVM scored 0.5833 macro F1 and the eight-feature stack using historical tree settings scored 0.6089. These are local validation results, not new Kaggle scores. The extended search uses training folds only; validation results will not choose its winner.

The extended search completed in about 1 hour 43 minutes. It compared 217 candidates over three folds, selected seven leaves with eight layout measurements and inverse-F1 weighting, and recorded a mean macro F1 of 0.611793. The highest candidate mean was 0.613010. A seven-hour fitting limit is now enforced for future searches.

The selected pipeline completed both full-data fits and wrote all 33,742 submission rows. Validation macro F1 was 0.609016, with a paired-bootstrap gain over the SVM of 0.019627–0.032144 at the 95% percentile interval. The subsequent word-cloud cell exposed a missing import. That import is fixed; every code cell passed the small-data check, and a fresh complete execution is required before marking the final Run All complete.

The final integration preserves main's clustering and sentiment additions. Their 73 code cells completed without notebook errors. Removed optional stemming and tokenization helpers were not referenced by any active notebook or project script. The language resources required by sentiment are bundled; song datasets and fitted classifiers are excluded from delivery.

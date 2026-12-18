# Noise check - how much does the stack score move when the text step does not change?
#
# The "repair Cyrillic e" trial gave the SVM almost exactly the same scores as the raw
# lyrics (the step only runs when unicode fixing is on too), yet its stack score was
# different. This script measures both differences, so the report can say how big a
# change must be before we believe it.
# Run from the project folder:  python -m genre_search.noise_check

import numpy as np
import pandas as pd

from genre_search.search_tools import CACHE_FOLDER, RESULTS_FOLDER, save_json

TEXT_FILES = CACHE_FOLDER / "text"
REFERENCE = "baseline_C0.1"
COMPARED = ["single_repair_mixed_script_C0.1", "single_remove_snippet_notice_C0.1",
            "single_remove_unknown_markers_C0.1", "single_normalize_unicode_C0.1",
            "single_remove_section_headers_C0.1"]


def compare_with_reference(trial, reference_scores, log):
    """measures how different a trial's SVM scores and results are from the raw lyrics.

    returns a dictionary with the differences
    """
    scores = np.load(TEXT_FILES / trial / "out_of_fold.npy")
    same_answer = scores.argmax(axis=1) == reference_scores.argmax(axis=1)
    trial_row = log[log["trial"] == trial].iloc[0]
    reference_row = log[log["trial"] == REFERENCE].iloc[0]
    return {
        "largest_svm_score_difference": round(float(np.abs(scores - reference_scores).max()), 6),
        "share_of_songs_with_same_svm_answer": round(float(same_answer.mean()), 4),
        "svm_macro_f1_change": round(float(trial_row["svm_macro_f1"]
                                           - reference_row["svm_macro_f1"]), 4),
        "stack_macro_f1_change": round(float(trial_row["stack_macro_f1"]
                                             - reference_row["stack_macro_f1"]), 4),
    }


def main():
    log = pd.read_csv(RESULTS_FOLDER / "text_trials.csv")
    reference_scores = np.load(TEXT_FILES / REFERENCE / "out_of_fold.npy")
    results = {}
    for trial in COMPARED:
        if not (TEXT_FILES / trial / "out_of_fold.npy").exists():
            continue
        results[trial] = compare_with_reference(trial, reference_scores, log)
        print(trial, results[trial])
    save_json(results, RESULTS_FOLDER / "noise_check.json")


if __name__ == "__main__":
    main()

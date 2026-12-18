# Text search - which preprocessing and which TF-IDF settings help the character SVM?
#
# Every trial: clean the lyrics with the project's PreprocessingPipeline (or keep them raw),
# turn them into character n-gram TF-IDF, fit a linear SVM on 4 folds and score the 5th
# (out-of-fold) for each C value, fit one more SVM on all songs for the test set, and judge
# the SVM alone and inside the simple stack (SVM scores + 16 layout numbers -> boosted trees).
#
# The search has three stages, each answering one question:
#   single - one cleaning step at a time against the raw lyrics: does this step help?
#   random - random combinations of the steps that helped (too many for a grid)
#   grid   - every combination of a few TF-IDF settings and C, on the best cleaning
# Every trial saves its settings and scores (genre_search/results/text) and its model,
# out-of-fold scores and test scores (data/cache/genre_search/text).
#
# Run from the project folder, one stage after the other:
#   python -m genre_search.text_search --stage single
#   python -m genre_search.text_search --stage random --trials 10
#   python -m genre_search.text_search --stage grid

import argparse
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import (
    ParameterGrid, ParameterSampler, StratifiedKFold, cross_val_predict,
)
from sklearn.svm import LinearSVC

from genre_search.search_tools import (
    CACHE_FOLDER, RESULTS_FOLDER, SEED, STACKER_FOLD_SEED, genre_f1_scores,
    honest_offset_score, load_songs, macro_f1, make_folds, save_json, write_log,
)
from preprocessing_pipeline import PreprocessingPipeline

TRIAL_RESULTS = RESULTS_FOLDER / "text"
TRIAL_FILES = CACHE_FOLDER / "text"
LOG_PATH = RESULTS_FOLDER / "text_trials.csv"
CLEANING_WORKERS = 8
# each SVM process copies the matrix (about 8-15 GB), so only a few run at the same time
SVM_WORKERS = 3

# the cleaning steps of the project's PreprocessingPipeline that the search switches on or off
CLEANING_STEPS = [
    "normalize_unicode",           # fix broken accents and odd unicode characters
    "repair_mixed_script",         # Cyrillic "е" inside English words -> Latin "e"
    "remove_snippet_notice",       # "Lyrics from Snippet" website notes
    "remove_unknown_markers",      # [?] and [inaudible]
    "remove_section_headers",      # [Chorus], [Verse 1]
    "remove_performer_names",      # the "Drake" in [Verse 1: Drake]
    "remove_production_credits",   # [Produced by ...]
    "remove_unbracketed_headers",  # "Chorus:" written without brackets
    "remove_repeated_lines",       # keep each line once
    "lowercase",
    "shorten_elongations",         # "ooooh" -> "ooh"
    "strip_punctuation",
]

# the character view that scored 0.5946 (SVM) and 0.6230 (stack) before the search
BASELINE_VECTORIZER = {"analyzer": "char", "smallest_ngram": 2, "largest_ngram": 5, "min_df": 5,
                       "max_df": 0.9, "max_features": 1_500_000, "sublinear_tf": True}
BASELINE_C = 0.1

# the grid stage tries every combination of these
GRID_NGRAMS = [(1, 5), (2, 5), (2, 6), (3, 6)]
GRID_SUBLINEAR = [True, False]
GRID_C_VALUES = [0.05, 0.1, 0.2]


def raw_cleaning():
    """returns cleaning settings with every step switched off (the raw lyrics)."""
    cleaning = {}
    for step in CLEANING_STEPS:
        cleaning[step] = False
    return cleaning


def single_stage_trials():
    """one trial for the raw lyrics and one for each cleaning step switched on alone.

    returns a list of trial settings
    """
    trials = [{"name": "baseline", "cleaning": raw_cleaning(),
               "vectorizer": BASELINE_VECTORIZER, "C_values": [BASELINE_C, 0.05]}]
    for step in CLEANING_STEPS:
        cleaning = raw_cleaning()
        cleaning[step] = True
        trials.append({"name": f"single_{step}", "cleaning": cleaning,
                       "vectorizer": BASELINE_VECTORIZER, "C_values": [BASELINE_C]})
    return trials


def helpful_steps():
    """reads the single-step results and returns the steps that beat the raw lyrics."""
    # judged by the SVM score: it is deterministic, while the stack score moves by about
    # 0.0015 from tiny changes in the trees (same SVM scores gave 0.6230 and 0.6244)
    log = pd.read_csv(LOG_PATH)
    baseline_rows = log[log["trial"] == f"baseline_C{BASELINE_C}"]
    baseline_score = baseline_rows["svm_macro_f1"].iloc[0]
    steps = []
    for step in CLEANING_STEPS:
        rows = log[log["trial"] == f"single_{step}_C{BASELINE_C}"]
        if len(rows) > 0 and rows["svm_macro_f1"].iloc[0] > baseline_score:
            steps.append(step)
    return steps


def random_stage_trials(number_of_trials):
    """random combinations of the helpful steps, drawn by scikit-learn's ParameterSampler.

    each helpful step is on or off with chance 1/2, and no combination is drawn twice
    returns a list of trial settings
    """
    steps = helpful_steps()
    print(f"Steps that helped on their own: {steps}", flush=True)
    choices = {}
    for step in steps:
        choices[step] = [False, True]
    # there can not be more trials than combinations
    number_of_trials = min(number_of_trials, 2 ** len(steps))
    sampler = ParameterSampler(choices, n_iter=number_of_trials, random_state=SEED)
    trials = []
    for trial_number, drawn_steps in enumerate(sampler):
        # 0 or 1 steps switched on were already tried in the single stage
        steps_on = 0
        for is_on in drawn_steps.values():
            if is_on:
                steps_on = steps_on + 1
        if steps_on < 2:
            continue
        cleaning = raw_cleaning()
        cleaning.update(drawn_steps)
        trials.append({"name": f"random_{trial_number:03d}", "cleaning": cleaning,
                       "vectorizer": BASELINE_VECTORIZER, "C_values": [BASELINE_C]})
    return trials


def best_cleaning():
    """returns the cleaning settings of the best trial so far (judged by the SVM score)."""
    log = pd.read_csv(LOG_PATH)
    best = log.sort_values("svm_macro_f1", ascending=False).iloc[0]
    cleaning = raw_cleaning()
    for step in CLEANING_STEPS:
        column = f"cleaning.{step}"
        # an empty cell means the step was off (the baseline has no cleaning columns)
        if column in best.index and best[column] == True:
            cleaning[step] = True
    print(f"Best cleaning so far: {best['trial']}", flush=True)
    return cleaning


def grid_stage_trials():
    """every combination of n-gram range and sublinear TF (scikit-learn's ParameterGrid),
    each with every C value, on the best cleaning.

    returns a list of trial settings
    """
    cleaning = best_cleaning()
    grid = ParameterGrid({"ngram_range": GRID_NGRAMS, "sublinear_tf": GRID_SUBLINEAR})
    trials = []
    for point in grid:
        smallest, largest = point["ngram_range"]
        vectorizer = dict(BASELINE_VECTORIZER)
        vectorizer["smallest_ngram"] = smallest
        vectorizer["largest_ngram"] = largest
        vectorizer["sublinear_tf"] = point["sublinear_tf"]
        name = f"grid_{smallest}to{largest}_sublinear{point['sublinear_tf']}"
        trials.append({"name": name, "cleaning": cleaning, "vectorizer": vectorizer,
                       "C_values": GRID_C_VALUES})
    return trials


def clean_songs(songs, cleaning):
    """cleans the lyrics with the project's pipeline, or returns them as they are.

    returns a list of texts
    """
    any_step_on = False
    for step in CLEANING_STEPS:
        if cleaning[step]:
            any_step_on = True
    if not any_step_on:
        return songs
    pipeline = PreprocessingPipeline(n_jobs=CLEANING_WORKERS)
    for step in CLEANING_STEPS:
        setattr(pipeline, step, cleaning[step])
    cleaned = []
    for text, numbers in pipeline.clean_many(songs):
        cleaned.append(text)
    return cleaned


def make_vectorizer(settings):
    """returns the TF-IDF vectorizer described by the settings."""
    ngram_range = (settings["smallest_ngram"], settings["largest_ngram"])
    return TfidfVectorizer(
        analyzer=settings["analyzer"], ngram_range=ngram_range, lowercase=False,
        min_df=settings["min_df"], max_df=settings["max_df"],
        max_features=settings["max_features"], sublinear_tf=settings["sublinear_tf"],
        dtype=np.float32,
    )


def fit_svm(matrix, labels, rows, c_value):
    """fits one balanced linear SVM on the chosen rows and returns it."""
    svm = LinearSVC(C=c_value, class_weight="balanced")
    svm.fit(matrix[rows], labels[rows])
    return svm


def svm_scores(matrix, test_matrix, labels, folds, c_value):
    """fits the 5 fold SVMs and the all-songs SVM, SVM_WORKERS at a time.

    returns the out-of-fold scores, the test scores and the all-songs SVM
    """
    all_rows = np.arange(len(labels))
    row_sets = []
    for training_rows, validation_rows in folds:
        row_sets.append(training_rows)
    row_sets.append(all_rows)
    jobs = []
    for rows in row_sets:
        jobs.append(delayed(fit_svm)(matrix, labels, rows, c_value))
    models = Parallel(n_jobs=SVM_WORKERS)(jobs)

    out_of_fold = np.zeros((len(labels), 6), dtype=np.float32)
    for fold_number, (training_rows, validation_rows) in enumerate(folds):
        fold_svm = models[fold_number]
        out_of_fold[validation_rows] = fold_svm.decision_function(matrix[validation_rows])
    final_svm = models[-1]
    test_scores = final_svm.decision_function(test_matrix).astype(np.float32)
    return out_of_fold, test_scores, final_svm


def inverse_f1_weights(labels, scores):
    """gives each song the weight 1 / (F1 of its genre), so hard genres count more.

    returns one weight per song
    """
    genre_f1 = np.zeros(6)
    predictions = scores.argmax(axis=1)
    for genre in range(6):
        both = np.sum((labels == genre) & (predictions == genre))
        total = np.sum(labels == genre) + np.sum(predictions == genre)
        genre_f1[genre] = 2 * both / max(total, 1)
    weight_per_genre = 1 / np.maximum(genre_f1, 0.1)
    return weight_per_genre[labels]


def simple_stack_score(scores, layout, labels):
    """scores the SVM inside the simple stack: SVM scores + layout -> boosted trees.

    returns macro F1 with plain argmax and with honest offsets
    """
    inputs = np.column_stack([scores, layout.to_numpy()])
    trees = HistGradientBoostingClassifier(
        max_leaf_nodes=15, max_iter=200, learning_rate=0.08, l2_regularization=1,
        early_stopping=True, random_state=SEED,
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=STACKER_FOLD_SEED)
    weights = inverse_f1_weights(labels, scores)
    probabilities = cross_val_predict(
        trees, inputs, labels, cv=folds, method="predict_proba", n_jobs=5,
        params={"sample_weight": weights},
    )
    log_probabilities = np.log(np.clip(probabilities, 1e-9, 1))
    plain = macro_f1(labels, log_probabilities.argmax(axis=1))
    with_offsets, predictions = honest_offset_score(log_probabilities, labels)
    return plain, with_offsets


def save_model(vectorizer, svm, settings, path):
    """saves the vectorizer and the SVM in one file (the cleaning settings travel with them)."""
    # the list of dropped n-grams is huge and not needed to predict
    if hasattr(vectorizer, "stop_words_"):
        del vectorizer.stop_words_
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"settings": settings, "vectorizer": vectorizer, "svm": svm}, path)


def run_trial(settings, songs, labels, test_songs, layout, folds):
    """runs one trial of the search and saves everything it produces."""
    name = settings["name"]
    print(f"\n{name}: {settings}", flush=True)
    start = time.perf_counter()

    # --- Step 1: clean the lyrics and count the character n-grams ---
    cleaned_songs = clean_songs(songs, settings["cleaning"])
    cleaned_test = clean_songs(test_songs, settings["cleaning"])
    vectorizer = make_vectorizer(settings["vectorizer"])
    matrix = vectorizer.fit_transform(cleaned_songs)
    test_matrix = vectorizer.transform(cleaned_test)
    vectorize_minutes = (time.perf_counter() - start) / 60
    print(f"{name}: matrix {matrix.shape}, {vectorize_minutes:.1f} min", flush=True)

    # --- Step 2: one SVM per C value, judged alone and inside the simple stack ---
    for c_value in settings["C_values"]:
        c_start = time.perf_counter()
        trial_name = f"{name}_C{c_value}"
        out_of_fold, test_scores, final_svm = svm_scores(matrix, test_matrix, labels, folds,
                                                         c_value)
        svm_f1 = macro_f1(labels, out_of_fold.argmax(axis=1))
        stack_plain, stack_offsets = simple_stack_score(out_of_fold, layout, labels)

        files = TRIAL_FILES / trial_name
        files.mkdir(parents=True, exist_ok=True)
        np.save(files / "out_of_fold.npy", out_of_fold)
        np.save(files / "test_scores.npy", test_scores)
        save_model(vectorizer, final_svm, settings, files / "model.joblib")

        result = {
            "trial": trial_name,
            "svm_macro_f1": round(svm_f1, 4),
            "stack_macro_f1": round(stack_plain, 4),
            "stack_offsets_macro_f1": round(stack_offsets, 4),
            "C": c_value,
            "cleaning": settings["cleaning"],
            "vectorizer": settings["vectorizer"],
            "features": int(matrix.shape[1]),
            "vectorize_minutes": round(vectorize_minutes, 1),
            "svm_minutes": round((time.perf_counter() - c_start) / 60, 1),
            "svm_genre_f1": genre_f1_scores(labels, out_of_fold.argmax(axis=1)),
            "files": str(files),
        }
        save_json(result, TRIAL_RESULTS / f"{trial_name}.json")
        print(f"{trial_name}: SVM {svm_f1:.4f} | stack {stack_plain:.4f} | "
              f"stack + offsets {stack_offsets:.4f}", flush=True)
        update_log()


def update_log():
    """rewrites the CSV log from all trial files (another worker may be writing it too)."""
    try:
        write_log(TRIAL_RESULTS, LOG_PATH, "stack_macro_f1")
    except PermissionError:
        print("log busy, it will be written after the next trial", flush=True)


def is_finished(settings):
    """returns True if every C value of this trial already has a result file."""
    for c_value in settings["C_values"]:
        result_path = TRIAL_RESULTS / f"{settings['name']}_C{c_value}.json"
        if not result_path.exists():
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="search of the character text view")
    parser.add_argument("--stage", choices=["single", "random", "grid"], default="single")
    parser.add_argument("--trials", type=int, default=10, help="number of random trials")
    arguments = parser.parse_args()

    songs, labels, test_ids, test_songs = load_songs()
    layout = pd.read_pickle(CACHE_FOLDER / "layout_train.pkl")
    folds = make_folds(labels)

    if arguments.stage == "single":
        trials = single_stage_trials()
    elif arguments.stage == "random":
        trials = random_stage_trials(arguments.trials)
    else:
        trials = grid_stage_trials()

    # trials that are already done are skipped, so a stopped search can simply be restarted
    for settings in trials:
        if is_finished(settings):
            print(f"{settings['name']} already done", flush=True)
            continue
        run_trial(settings, songs, labels, test_songs, layout, folds)
    update_log()


if __name__ == "__main__":
    main()

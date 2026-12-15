# Model selection - the 24-hour run that chose ModernBERT, written as a few simple steps
#
# Run from the project folder (an NVIDIA GPU is needed for the transformers):
#   python -m classification.model_selection --hours 24
#   python -m classification.model_selection --quick      (a 10-minute check on a few songs)
#
# | Step | What happens |
# |------|--------------|
# | 1. Split the data   | Load the CSVs, keep artists and copies of a song in one part (80/10/10) |
# | 2. Screen the models | Optuna TPE tries settings of every model on the small pilot sample |
# | 3. Train finalists  | The best settings of each model are trained on all training songs |
# | 4. Pick the winner  | The highest cross-fitted validation macro F1 wins |
# | 5. Evaluate, export | Score the holdout once, write the submission and the comparison plots |
#
# Each trial runs one after the other and its scores are kept in selection.json.
# The original run also tried TextCNN and HAN (holdout macro F1 0.49 and 0.54). They were far
# behind the transformers, so their code is not repeated here; it is in the Cicero branch.
# The original run screened on half of the pilot fold (6,750 songs); this version uses the whole fold.

import argparse
import time

import matplotlib
import optuna
import torch
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

matplotlib.use("Agg")      # save the plots to files, there is no window in a terminal

from classification import figures
from classification.classification_model import (
    apply_bias,
    cross_fit_bias,
    describe_predictions,
    free_gpu_memory,
    genre_numbers,
    predict_candidate,
    save_json,
    train_candidate,
)
from classification.config import (
    CHECKPOINTS,
    DATA_FOLDER,
    EXCLUDED_IDS_FILE,
    GENRES,
    SPLIT_SEED,
)
from classification.hyperparameter_search import choose_winner, suggest_settings
from classification.preprocessing_pipeline import PreprocessingPipeline
from tools.datasets import build_submission, load_datasets, load_excluded_ids, make_split

MODELS = ["tfidf", "roberta", "deberta", "xlmr", "modernbert"]
SCREEN_SHARE = 0.38        # the first 38% of the time screens the models on the pilot
FINALIST_SHARE = 0.42      # the next 42% trains the finalists, the rest evaluates
OUTPUT_FOLDER = DATA_FOLDER / "model_selection"


def read_arguments():
    """Read the command line options."""
    parser = argparse.ArgumentParser(description="Timed model selection with Optuna TPE")
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--quick", action="store_true", help="a small check on 60 songs per genre")
    return parser.parse_args()


# --- The TF-IDF + linear SVM baseline ---

def suggest_tfidf_settings(trial):
    """Optuna settings of the TF-IDF model: regularisation, class weights and n-grams."""
    return {
        "model": "tfidf",
        "C": trial.suggest_float("C", 0.1, 4.0, log=True),
        "balance": trial.suggest_categorical("balance", [None, "balanced"]),
        "words": trial.suggest_categorical("words", [1, 2, 3]),
        "letters": trial.suggest_categorical("letters", [True, False]),
        "features": trial.suggest_categorical("features", [50000, 100000]),
    }


def train_tfidf(settings, train, valid):
    """Word (and optionally letter) n-gram TF-IDF with a linear SVM, fitted on training lyrics only."""
    word_tfidf = TfidfVectorizer(ngram_range=(1, settings["words"]),
                                 max_features=settings["features"], sublinear_tf=True)
    if settings["letters"]:
        letter_tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                       max_features=settings["features"], sublinear_tf=True)
        features = make_union(word_tfidf, letter_tfidf)
    else:
        features = word_tfidf
    svm = LinearSVC(C=settings["C"], class_weight=settings["balance"], random_state=SPLIT_SEED)
    pipeline = make_pipeline(features, svm)

    cleaning = PreprocessingPipeline(section_roles=True)
    pipeline.fit(cleaning.transform(train["lyrics"]), genre_numbers(train))
    candidate = {"name": "tfidf", "pipeline": pipeline, "cleaning": cleaning, "stack": None}
    candidate["valid_probabilities"] = predict_family(candidate, valid["lyrics"])
    return candidate


def predict_family(candidate, lyrics):
    """Probabilities of any trained candidate (the SVM margins go through a softmax)."""
    if candidate["name"] == "tfidf":
        cleaned = candidate["cleaning"].transform(lyrics)
        return softmax(candidate["pipeline"].decision_function(cleaned), axis=1)
    return predict_candidate(candidate, lyrics)


# --- Steps 2 and 3: screening and finalists ---

def train_family(name, settings, train, valid, device, hours):
    """Train one model of any family and return its candidate dictionary."""
    if name == "tfidf":
        return train_tfidf(settings, train, valid)
    return train_candidate(name, settings, train, valid, device, hours)


def screen_family(name, pilot, valid, device, hours):
    """Search the settings of one model family on the pilot songs. Returns the best settings."""
    deadline = time.monotonic() + hours * 3600
    base_settings = {"model": name, "checkpoint": CHECKPOINTS.get(name), "seed": SPLIT_SEED}

    def objective(trial):
        """Train one combination on the pilot and return its validation macro F1."""
        if name == "tfidf":
            settings = suggest_tfidf_settings(trial)
        else:
            settings = suggest_settings(trial, base_settings)
        hours_left = max(0.01, (deadline - time.monotonic()) / 3600)
        candidate = train_family(name, settings, pilot, valid, device, hours_left)
        score, _ = cross_fit_bias(candidate["valid_probabilities"], genre_numbers(valid),
                                  valid["fold"].to_numpy())
        del candidate
        free_gpu_memory()
        return score

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SPLIT_SEED))
    study.optimize(objective, timeout=hours * 3600, catch=(RuntimeError, TimeoutError))
    best_trial = optuna.trial.FixedTrial(study.best_params)
    if name == "tfidf":
        return suggest_tfidf_settings(best_trial)
    return suggest_settings(best_trial, base_settings)


def summarize(candidate, valid, holdout):
    """Validation score with the genre bias, then the holdout report and probabilities."""
    score, bias = cross_fit_bias(candidate["valid_probabilities"], genre_numbers(valid),
                                 valid["fold"].to_numpy())
    holdout_probabilities = predict_family(candidate, holdout["lyrics"])
    report = describe_predictions(genre_numbers(holdout), apply_bias(holdout_probabilities, bias))
    print(f"{candidate['name']:12s} validation macro F1 {score:.4f}   holdout {report['f1_macro']:.4f}")
    return {"validation_f1_macro": score, "bias": bias, "holdout": report}


def main():
    arguments = read_arguments()
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    start = time.monotonic()
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    # Step 1: split the data; the excluded ids leave the training songs only
    train, test, template = load_datasets(DATA_FOLDER)
    if arguments.quick:
        # A small check: few songs and a 15-minute budget, the scores mean nothing
        train = train.groupby("tag").sample(n=60, random_state=SPLIT_SEED)
        test = test.head(200)
        template = template[template["id"].isin(test["id"])]
        arguments.hours = min(arguments.hours, 0.25)
    frame = make_split(train, SPLIT_SEED)
    excluded = frame["id"].isin(load_excluded_ids(EXCLUDED_IDS_FILE))
    training_songs = frame[(frame["split"] == "train") & ~excluded]
    pilot = training_songs[training_songs["pilot"]]
    if arguments.quick:
        pilot = training_songs
    validation_songs = frame[frame["split"] == "validation"]
    holdout_songs = frame[frame["split"] == "holdout"]

    # Step 2: screen every family on the pilot with the same share of time
    hours_per_family = arguments.hours * SCREEN_SHARE / len(arguments.models)
    best_settings = {}
    for name in arguments.models:
        print(f"Screening {name}")
        best_settings[name] = screen_family(name, pilot, validation_songs, device, hours_per_family)

    # Step 3: train the best settings of every family on all training songs.
    # The test songs are predicted right away, so no model has to stay in memory.
    hours_per_finalist = arguments.hours * FINALIST_SHARE / len(arguments.models)
    results = {}
    test_probabilities = {}
    for name in arguments.models:
        print(f"Training the finalist {name}")
        candidate = train_family(name, best_settings[name], training_songs, validation_songs,
                                 device, hours_per_finalist)
        results[name] = summarize(candidate, validation_songs, holdout_songs)
        results[name]["settings"] = best_settings[name]
        test_probabilities[name] = predict_family(candidate, test["lyrics"])
        del candidate
        free_gpu_memory()

    # Step 4: the winner has the best cross-fitted validation macro F1 (the holdout is not used)
    winner = choose_winner(results)
    hours_used = (time.monotonic() - start) / 3600
    print(f"Winner: {winner}   time used {hours_used:.1f} of {arguments.hours:.1f} hours")

    # Step 5: write the submission of the winner and compare all the finalists
    predicted = []
    for genre_number in apply_bias(test_probabilities[winner], results[winner]["bias"]):
        predicted.append(GENRES[genre_number])
    submission = build_submission(test["id"], predicted, template)
    submission.to_csv(OUTPUT_FOLDER / "submission.csv", index=False, encoding="utf-8")

    for name in results:
        results[name]["bias"] = results[name]["bias"].tolist()
    save_json({"winner": winner, "results": results}, OUTPUT_FOLDER / "selection.json")
    figures.plot_comparison(results, OUTPUT_FOLDER / "comparison.png")
    figures.plot_errors(results, OUTPUT_FOLDER / "errors.png")
    print(f"Results saved in {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()

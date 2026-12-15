'''
Run de 24 horas entre os melhres modelos treinados até aqui para ter o modelo final
 | 1. Split the data   | Load the CSVs, keep artists and copies of a song in one part (80/10/10) |
 | 2. Screen the models | Optuna TPE tries settings of every model on the small pilot sample |
 | 3. Train finalists  | The best settings of each model are trained on all training songs |
 | 4. Pick the winner  | The highest cross-fitted validation macro F1 wins |
 | 5. Evaluate, export | Score the holdout once, write the submission and the comparison plots
'''


import argparse
import time

import matplotlib
import optuna
import torch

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
from classification.hyperparameter_search import choose_winner, score_settings, suggest_settings
from tools.datasets import build_submission, load_datasets, load_excluded_ids, make_split, read_artists

# The two best model families of the project, the same two compared in the notebook
MODELS = ["roberta", "modernbert"]
SCREEN_SHARE = 0.38        # the first 38% of the time screens the models on the pilot
FINALIST_SHARE = 0.42      # the next 42% trains the finalists, the rest evaluates
OUTPUT_FOLDER = DATA_FOLDER / "model_selection"


def read_arguments():
    """read the command line options."""
    parser = argparse.ArgumentParser(description="Timed model selection with Optuna TPE")
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--quick", action="store_true", help="a small check on 60 songs per genre")
    return parser.parse_args()


# --- Step 1: the data ---

def prepare_data(arguments):
    """load the songs and make the grouped split. the excluded ids leave the training songs only."""
    train, test, template = load_datasets(DATA_FOLDER)
    if arguments.quick:
        # A small check: few songs and a 15-minute budget, the scores mean nothing
        train = train.groupby("tag").sample(n=60, random_state=SPLIT_SEED)
        test = test.head(200)
        template = template[template["id"].isin(test["id"])]
        arguments.hours = min(arguments.hours, 0.25)

    frame = make_split(train, read_artists(DATA_FOLDER), SPLIT_SEED)
    excluded = frame["id"].isin(load_excluded_ids(EXCLUDED_IDS_FILE))
    data = {
        "training": frame[(frame["split"] == "train") & ~excluded],
        "validation": frame[frame["split"] == "validation"],
        "holdout": frame[frame["split"] == "holdout"],
        "test": test,
        "template": template,
    }
    data["pilot"] = data["training"][data["training"]["pilot"]]
    if arguments.quick:
        data["pilot"] = data["training"]
    return data


# --- Steps 2 and 3: screening and finalists ---

def family_base_settings(name):
    """the fixed part of the settings of one model family: its checkpoint and seed."""
    return {"model": name, "checkpoint": CHECKPOINTS[name], "seed": SPLIT_SEED}


def screen_family(name, pilot, valid, device, hours):
    """search the settings of one model on the pilot songs. returns the best settings.

    optuna is used step by step: ask for a combination, train it, tell optuna the score.
    """
    deadline = time.monotonic() + hours * 3600
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SPLIT_SEED))
    while time.monotonic() < deadline:
        trial = study.ask()
        settings = suggest_settings(trial, family_base_settings(name))
        hours_left = max(0.01, (deadline - time.monotonic()) / 3600)
        try:
            score = score_settings(name, settings, pilot, valid, device, hours_left)
            study.tell(trial, score)
        except (RuntimeError, TimeoutError) as error:
            print(f"{name} trial {trial.number} failed: {error}")
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            free_gpu_memory()

    best_trial = optuna.trial.FixedTrial(study.best_params)
    return suggest_settings(best_trial, family_base_settings(name))


def summarize(candidate, valid, holdout):
    """validation score with the genre bias, then the holdout report."""
    score, bias = cross_fit_bias(candidate["valid_probabilities"], genre_numbers(valid),
                                 valid["fold"].to_numpy())
    holdout_probabilities = predict_candidate(candidate, holdout["lyrics"])
    report = describe_predictions(genre_numbers(holdout), apply_bias(holdout_probabilities, bias))
    print(f"{candidate['name']:12s} validation macro F1 {score:.4f}   holdout {report['f1_macro']:.4f}")
    return {"validation_f1_macro": score, "bias": bias, "holdout": report}


def train_finalists(models, best_settings, data, device, hours_per_finalist):
    """train the best settings of every family on all training songs.

    the test songs are predicted right away, so no model has to stay in memory.
    returns (results of every finalist, test probabilities of every finalist)
    """
    results = {}
    test_probabilities = {}
    for name in models:
        print(f"Training the finalist {name}")
        candidate = train_candidate(name, best_settings[name], data["training"], data["validation"],
                                    device, hours_per_finalist)
        results[name] = summarize(candidate, data["validation"], data["holdout"])
        results[name]["settings"] = best_settings[name]
        test_probabilities[name] = predict_candidate(candidate, data["test"]["lyrics"])
        del candidate
        free_gpu_memory()
    return results, test_probabilities


# --- Step 5: results ---

def save_results(winner, results, winner_probabilities, data):
    """write the submission of the winner, selection.json and the comparison plots."""
    predicted = []
    for genre_number in apply_bias(winner_probabilities, results[winner]["bias"]):
        predicted.append(GENRES[genre_number])
    submission = build_submission(data["test"]["id"], predicted, data["template"])
    submission.to_csv(OUTPUT_FOLDER / "submission.csv", index=False, encoding="utf-8")

    for name in results:
        results[name]["bias"] = results[name]["bias"].tolist()
    save_json({"winner": winner, "results": results}, OUTPUT_FOLDER / "selection.json")
    figures.plot_comparison(results, OUTPUT_FOLDER / "comparison.png")
    figures.plot_errors(results, OUTPUT_FOLDER / "errors.png")
    print(f"Results saved in {OUTPUT_FOLDER}")


def main():
    """run the five steps of the model selection within the time budget."""
    arguments = read_arguments()
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    start = time.monotonic()
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    # Step 1: split the data
    data = prepare_data(arguments)

    # Step 2: screen every family on the pilot with the same share of time
    hours_per_family = arguments.hours * SCREEN_SHARE / len(arguments.models)
    best_settings = {}
    for name in arguments.models:
        print(f"Screening {name}")
        best_settings[name] = screen_family(name, data["pilot"], data["validation"],
                                            device, hours_per_family)

    # Step 3: train the finalists on all training songs
    hours_per_finalist = arguments.hours * FINALIST_SHARE / len(arguments.models)
    results, test_probabilities = train_finalists(arguments.models, best_settings, data,
                                                  device, hours_per_finalist)

    # Step 4: the winner has the best cross-fitted validation macro F1 (the holdout is not used)
    winner = choose_winner(results)
    hours_used = (time.monotonic() - start) / 3600
    print(f"Winner: {winner}   time used {hours_used:.1f} of {arguments.hours:.1f} hours")

    # Step 5: submission, selection.json and plots
    save_results(winner, results, test_probabilities[winner], data)


if __name__ == "__main__":
    main()

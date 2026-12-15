# Hyperparameter search - compare ModernBERT and RoBERTa, then tune the winner with Optuna

import time

import optuna
from sklearn.metrics import f1_score

from classification.classification_model import (
    candidate_settings,
    cross_fit_bias,
    describe_predictions,
    fix_dimensions,
    free_gpu_memory,
    genre_numbers,
    train_candidate,
)
from classification.config import (
    BIAS_FOLDS,
    CLEANING_OPTIONS,
    DROPOUT_CHOICES,
    EPOCH_CHOICES,
    HEAD_TAIL_LENGTHS,
    LEARNING_RATE_RANGE,
    LR_SCHEDULE_CHOICES,
    OBJECTIVE_CHOICES,
    OPTIMIZER_CHOICES,
    READING_CHOICES,
    SPLIT_SEED,
    TOKEN_POOL_CHOICES,
    WEIGHT_DECAY_CHOICES,
)
from tools.datasets import grouped_folds


def summarize_candidate(candidate, valid):
    """cross-fitted validation score, genre bias and per-genre report of one trained candidate."""
    labels = genre_numbers(valid)
    probabilities = candidate["valid_probabilities"]
    # Five balanced parts of the validation songs: the bias is fitted on four and scored on the fifth
    folds = grouped_folds(valid, BIAS_FOLDS, SPLIT_SEED)
    score, bias, predicted = cross_fit_bias(probabilities, labels, folds)
    plain_score = f1_score(labels, probabilities.argmax(1), average="macro")
    print(f"{candidate['name']:12s} validation macro F1 {plain_score:.4f} without genre bias, "
          f"{score:.4f} with genre bias")
    return {
        "validation_f1_macro": score,
        "plain_f1_macro": plain_score,
        "bias": bias.tolist(),
        "validation": describe_predictions(labels, predicted),
    }


def compare_candidates(base_settings, pilot, valid, device, hours):
    """train modernbert and roberta with the same settings on the same pilot songs.

    returns a dict name -> summary; the winner has the best cross-fitted validation f1
    """
    hours_per_model = hours / 2
    results = {}
    for name in ["modernbert", "roberta"]:
        settings = candidate_settings(name, base_settings)
        candidate = train_candidate(name, settings, pilot, valid, device, hours_per_model)
        results[name] = summarize_candidate(candidate, valid)
        results[name]["settings"] = settings
        del candidate
        free_gpu_memory()
    return results


def choose_winner(results):
    """return the name of the candidate with the best cross-fitted validation macro f1."""
    winner = None
    best_score = -1.0
    for name, result in results.items():
        if result["validation_f1_macro"] > best_score:
            best_score = result["validation_f1_macro"]
            winner = name
    return winner


def suggest_settings(trial, base_settings):
    """ask optuna for one combination of cleaning options and model hyperparameters.

    the same questions are asked in every trial, so tpe learns from the values
    that were really used. the passage length is only searched for head_tail,
    because chunks and overlap always read four passages of 256 tokens.
    """
    cleaning = {}
    for option in CLEANING_OPTIONS:
        cleaning[option] = trial.suggest_categorical(option, [True, False])

    settings = {
        "model": base_settings["model"],
        "checkpoint": base_settings["checkpoint"],
        "cleaning": cleaning,
        "seed": base_settings["seed"],
        "lr": trial.suggest_float("lr", LEARNING_RATE_RANGE[0], LEARNING_RATE_RANGE[1], log=True),
        "dropout": trial.suggest_categorical("dropout", DROPOUT_CHOICES),
        "token_pool": trial.suggest_categorical("token_pool", TOKEN_POOL_CHOICES),
        "reading": trial.suggest_categorical("reading", READING_CHOICES),
        "epochs": trial.suggest_categorical("epochs", EPOCH_CHOICES),
        "objective": trial.suggest_categorical("objective", OBJECTIVE_CHOICES),
        "optimizer": trial.suggest_categorical("optimizer", OPTIMIZER_CHOICES),
        "weight_decay": trial.suggest_categorical("weight_decay", WEIGHT_DECAY_CHOICES),
        "lr_schedule": trial.suggest_categorical("lr_schedule", LR_SCHEDULE_CHOICES),
        "length": 256,
    }
    if settings["reading"] == "head_tail":
        settings["length"] = trial.suggest_categorical("length", HEAD_TAIL_LENGTHS)
    return fix_dimensions(settings)


def settings_as_trial(settings):
    """write known settings as optuna parameters, to start the search from them."""
    parameters = {}
    for option in CLEANING_OPTIONS:
        parameters[option] = settings["cleaning"][option]
    for name in ["lr", "dropout", "token_pool", "reading", "epochs", "objective",
                 "optimizer", "weight_decay", "lr_schedule"]:
        parameters[name] = settings[name]
    if settings["reading"] == "head_tail":
        parameters["length"] = settings["length"]
    return parameters


def best_settings(study, base_settings):
    """turn the best optuna parameters back into a full settings dictionary."""
    fixed_trial = optuna.trial.FixedTrial(study.best_params)
    return suggest_settings(fixed_trial, base_settings)


def score_settings(winner, settings, pilot, valid, device, hours_left):
    """train one combination on the pilot and return its cross-fitted validation macro f1."""
    candidate = train_candidate(winner, settings, pilot, valid, device, hours_left)
    labels = genre_numbers(valid)
    folds = grouped_folds(valid, BIAS_FOLDS, SPLIT_SEED)
    score, bias, predicted = cross_fit_bias(candidate["valid_probabilities"], labels, folds)
    del candidate
    free_gpu_memory()
    return score


def run_search(winner, base_settings, pilot, valid, device, hours):
    """tune cleaning options and hyperparameters of the winner with optuna tpe.

    optuna is used step by step: ask for a combination, train it, tell optuna the score.
    the first trial uses base_settings (the starting settings). new trials start while there
    is time left; a trial that runs out of time or gpu memory is marked as failed.
    """
    deadline = time.monotonic() + hours * 3600
    sampler = optuna.samplers.TPESampler(seed=SPLIT_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(settings_as_trial(base_settings))

    while time.monotonic() < deadline:
        trial = study.ask()
        settings = suggest_settings(trial, base_settings)
        hours_left = (deadline - time.monotonic()) / 3600
        print(f"Trial {trial.number}   {hours_left:.1f} hours left")
        try:
            score = score_settings(winner, settings, pilot, valid, device, hours_left)
            study.tell(trial, score)
        except (RuntimeError, TimeoutError) as error:
            print(f"Trial {trial.number} failed: {error}")
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            free_gpu_memory()
    return study


def trials_table(study):
    """one row per optuna trial with its score and parameters."""
    table = study.trials_dataframe()
    columns = ["number", "value", "state", "duration"]
    for column in table.columns:
        if column.startswith("params_"):
            columns.append(column)
    table = table[columns].rename(columns={"value": "validation_f1_macro"})
    table["duration"] = table["duration"].dt.total_seconds() / 60
    return table.rename(columns={"duration": "minutes"})

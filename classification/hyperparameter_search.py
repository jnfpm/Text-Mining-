# Hyperparameter search - compare the three candidates, then tune the winner with Optuna

import time

import optuna

from classification.classification_model import (
    apply_bias,
    candidate_settings,
    cross_fit_bias,
    describe_predictions,
    fix_dimensions,
    free_gpu_memory,
    genre_numbers,
    predict_candidate,
    train_candidate,
    train_stack,
)
from classification.config import (
    CLEANING_OPTIONS,
    DROPOUT_CHOICES,
    EPOCH_CHOICES,
    HEAD_TAIL_LENGTHS,
    LEARNING_RATE_RANGE,
    OBJECTIVE_CHOICES,
    READING_CHOICES,
    SPLIT_SEED,
    TOKEN_POOL_CHOICES,
)


def score_on_holdout(candidate, holdout, bias):
    """Predict the holdout songs and describe the result (it never changes a choice)."""
    probabilities = predict_candidate(candidate, holdout["lyrics"])
    predicted = apply_bias(probabilities, bias)
    return describe_predictions(genre_numbers(holdout), predicted)


def summarize_candidate(candidate, valid, holdout):
    """Cross-fitted validation score, bias and holdout report of one trained candidate."""
    valid_labels = genre_numbers(valid)
    folds = valid["fold"].to_numpy()
    score, bias = cross_fit_bias(candidate["valid_probabilities"], valid_labels, folds)
    holdout_report = score_on_holdout(candidate, holdout, bias)
    print(f"{candidate['name']:15s} validation macro F1 {score:.4f}   "
          f"holdout macro F1 {holdout_report['f1_macro']:.4f}")
    return {
        "validation_f1_macro": score,
        "bias": bias.tolist(),
        "holdout": holdout_report,
    }


def compare_candidates(base_settings, pilot, valid, holdout, device, hours):
    """Train ModernBERT, RoBERTa and the RoBERTa stack on the same pilot songs.

    The stack reuses the RoBERTa that was just trained, so RoBERTa is trained once.
    returns a dict name -> summary; the winner has the best cross-fitted validation F1
    """
    hours_per_model = hours / 2
    results = {}

    for name in ["modernbert", "roberta"]:
        settings = candidate_settings(name, base_settings)
        candidate = train_candidate(name, settings, pilot, valid, device, hours_per_model)
        results[name] = summarize_candidate(candidate, valid, holdout)
        results[name]["settings"] = settings

        if name == "roberta":
            stack, probabilities = train_stack(candidate["model"], pilot, valid)
            stack_candidate = {"name": "roberta_stack", "model": candidate["model"],
                               "stack": stack, "valid_probabilities": probabilities}
            results["roberta_stack"] = summarize_candidate(stack_candidate, valid, holdout)
            results["roberta_stack"]["settings"] = settings
            results["roberta_stack"]["threshold"] = float(stack.threshold)

        del candidate
        free_gpu_memory()
    return results


def choose_winner(results):
    """Return the name of the candidate with the best cross-fitted validation macro F1."""
    winner = None
    best_score = -1.0
    for name, result in results.items():
        if result["validation_f1_macro"] > best_score:
            best_score = result["validation_f1_macro"]
            winner = name
    return winner


def suggest_settings(trial, base_settings):
    """Ask Optuna for one combination of cleaning options and model hyperparameters.

    The same questions are asked in every trial, so TPE learns from the values
    that were really used. The passage length is only searched for head_tail,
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
        "length": 256,
    }
    if settings["reading"] == "head_tail":
        settings["length"] = trial.suggest_categorical("length", HEAD_TAIL_LENGTHS)
    return fix_dimensions(settings)


def settings_as_trial(settings):
    """Write known settings as Optuna parameters, to start the search from them."""
    parameters = {}
    for option in CLEANING_OPTIONS:
        parameters[option] = settings["cleaning"][option]
    for name in ["lr", "dropout", "token_pool", "reading", "epochs", "objective"]:
        parameters[name] = settings[name]
    if settings["reading"] == "head_tail":
        parameters["length"] = settings["length"]
    return parameters


def best_settings(study, base_settings):
    """Turn the best Optuna parameters back into a full settings dictionary."""
    fixed_trial = optuna.trial.FixedTrial(study.best_params)
    return suggest_settings(fixed_trial, base_settings)


def run_search(winner, base_settings, pilot, valid, device, hours):
    """Tune cleaning options and hyperparameters of the winner with Optuna TPE.

    Each trial trains on the pilot songs and returns the cross-fitted validation
    macro F1. The first trial uses base_settings (the 24-hour winner). New trials start until
    the time budget is used; a trial that would not fit in the time left is stopped.
    """
    deadline = time.monotonic() + hours * 3600
    valid_labels = genre_numbers(valid)
    folds = valid["fold"].to_numpy()

    def objective(trial):
        """Train one combination and return its validation macro F1."""
        settings = suggest_settings(trial, base_settings)
        hours_left = (deadline - time.monotonic()) / 3600
        if hours_left <= 0:
            raise optuna.TrialPruned()
        candidate = train_candidate(winner, settings, pilot, valid, device, hours_left)
        score, _ = cross_fit_bias(candidate["valid_probabilities"], valid_labels, folds)
        del candidate
        free_gpu_memory()
        return score

    sampler = optuna.samplers.TPESampler(seed=SPLIT_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(settings_as_trial(base_settings))
    # A trial that runs out of GPU memory or time is recorded as failed and the search goes on
    study.optimize(objective, timeout=hours * 3600, catch=(RuntimeError, TimeoutError))
    return study


def trials_table(study):
    """One row per Optuna trial with its score and parameters."""
    table = study.trials_dataframe()
    columns = ["number", "value", "state", "duration"]
    for column in table.columns:
        if column.startswith("params_"):
            columns.append(column)
    table = table[columns].rename(columns={"value": "validation_f1_macro"})
    table["duration"] = table["duration"].dt.total_seconds() / 60
    return table.rename(columns={"duration": "minutes"})

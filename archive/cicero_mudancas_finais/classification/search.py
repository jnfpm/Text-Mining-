"""Optional future experiments. The professor notebook reads the historical trials."""
import time
from datetime import datetime

import optuna
import torch

from classification.config import ANNOTATIONS, OUTPUT_FOLDER, SPLIT_SEED
from classification.evaluation import evaluate
from classification.training import (candidate_settings, check_time, fix_dimensions,
                                     free_gpu_memory, save_json, train_candidate)


def suggest_settings(trial, base):
    settings = dict(base)
    settings.update(
        lr=trial.suggest_float("lr", 8e-6, 4e-5, log=True),
        dropout=trial.suggest_categorical("dropout", [0.1, 0.2]),
        reading=trial.suggest_categorical("reading", ["overlap", "head_tail"]),
        cleaning={"annotation": trial.suggest_categorical("annotation", ANNOTATIONS)},
        optimizer="adamw", objective="weighted", epochs=3, weight_decay=0.01,
        lr_schedule="linear", token_pool="cls", length=256,
    )
    return fix_dimensions(settings)


def experiment_folder(name):
    folder = OUTPUT_FOLDER / name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    return folder


def compare_candidates(base, pilot, valid, device, hours):
    """Keep both pilot checkpoints and write each completed score immediately."""
    deadline = time.monotonic() + hours * 3600
    folder = experiment_folder("comparison")
    results = {}
    for name in ("modernbert", "roberta"):
        check_time(deadline)
        settings = candidate_settings(name, base)
        candidate = train_candidate(settings, pilot, valid, device, deadline, folder / name)
        if not candidate["complete"]:
            raise TimeoutError("Partial comparison. Checkpoints retained in " + str(folder))
        check_time(deadline)
        summary, _ = evaluate(valid, candidate["valid_probabilities"])
        results[name] = summary
        save_json(results, folder / "comparison.json")
        del candidate
        free_gpu_memory()
    return results


def run_search(base, pilot, valid, device, hours, trials=14):
    """Rank complete trials only. Keep partial checkpoints for inspection."""
    deadline = time.monotonic() + hours * 3600
    folder = experiment_folder("search")
    study = optuna.create_study(direction="maximize",
        storage="sqlite:///" + (folder / "study.db").as_posix(),
        sampler=optuna.samplers.TPESampler(seed=SPLIT_SEED, n_startup_trials=4))
    failures = 0
    for _ in range(trials):
        if time.monotonic() >= deadline:
            break
        trial = study.ask()
        settings = suggest_settings(trial, base)
        trial.set_user_attr("planned_epochs", settings["epochs"])
        trial.set_user_attr("completed_epochs", 0)
        trial.set_user_attr("settings", settings)
        candidate = None
        try:
            candidate = train_candidate(settings, pilot, valid, device, deadline, folder / str(trial.number))
            history = candidate["history"]
            trial.set_user_attr("completed_epochs", len(history))
            trial.set_user_attr("best_epoch", max(history, key=lambda x: x["validation_f1_macro"])["epoch"])
            if not candidate["complete"]:
                raise TimeoutError("Partial trial")
            check_time(deadline)
            summary, _ = evaluate(valid, candidate["valid_probabilities"])
            save_json(summary, folder / str(trial.number) / "scores.json")
            study.tell(trial, summary["validation"]["f1_macro"])
            failures = 0
        except TimeoutError:
            trial.set_user_attr("timeout", True)
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            break
        except torch.cuda.OutOfMemoryError:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            failures += 1
            if failures >= 2:
                break
        except Exception:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            raise
        finally:
            del candidate
            free_gpu_memory()
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError("No complete trials. See " + str(folder))
    save_json(study.best_trial.user_attrs["settings"], folder / "best_settings.json")
    return study

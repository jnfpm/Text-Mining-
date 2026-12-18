"""Optional development-only diagnostics. These never edit the model registry."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, train_test_split

from .comparison import FoldModels
from .evaluation import MACRO, SCORING, scores
from .experiment_log import read, save
from .preprocessing import text_pipeline
from .stack_de_svmss import (PAIR_WEIGHTS, SEED, SIZES, STACK_VIEWS, TEXT_GRID,
                             TREE_GRID, model_for)
from .visualization import grid_plot, learning_plot


def training_subset(train, y, fraction):
    if fraction == 1:
        return train
    subset, _ = train_test_split(train, train_size=fraction, stratify=y[train], random_state=SEED)
    if np.bincount(y[subset], minlength=6).min() < 3:
        raise ValueError("Too few songs for three inner folds. Increase --sample to 3000 or more.")
    return subset


def learning_curves(features, splits, winner, log, folder):
    rows = []
    y = features.labels
    for fold, (train, valid) in enumerate(splits, 1):
        for fraction in SIZES:
            subset = training_subset(train, y, fraction)
            models = FoldModels(features, subset, valid)
            for name in dict.fromkeys(["M03", winner]):
                file = log.run / f"curve_{fold}_{fraction}_{name}.json"
                if not file.exists():
                    p, fitted = models.predict(name)
                    row = dict(name=name, fold=fold, fraction=fraction, songs=len(subset),
                               train=f1_score(y[subset], fitted.argmax(1), **MACRO),
                               validation=f1_score(y[valid], p.argmax(1), **MACRO))
                    save(file, row)
                rows.append(read(file))
        print("Learning curves, fold", fold, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(log.run / "learning_curves.csv", index=False)
    learning_plot(table, folder)


def text_grid(features, dev, splits, name, grid):
    # GridSearchCV receives positions within the development partition only.
    positions = np.empty(len(features.labels), dtype=int)
    positions[dev] = np.arange(len(dev))
    cv = [(positions[a], positions[b]) for a, b in splits]
    view = "A" if name == "M03" else STACK_VIEWS[name][0]
    counts = features.counts(view)[dev]
    pipeline = text_pipeline(view, model_for(view))
    # Compare the classifier grid and a separate vocabulary threshold change.
    settings = [{"clf__" + k: v for k, v in grid.items()}, {"vect__min_df": [10]}]
    search = GridSearchCV(pipeline, settings,
                          scoring=SCORING, refit="f1_macro", cv=cv, n_jobs=1,
                          return_train_score=True, error_score="raise")
    search.fit(counts, features.labels[dev])
    result = pd.DataFrame(search.cv_results_)
    result["setting"] = [f"C={p['clf__C']} / {p['clf__class_weight'] or 'plain'}" if "clf__C" in p else "min_df=10"
                         for p in result.params]
    return result


def stack_grid(features, splits, name, settings, log):
    """Reuse each fold's SVM scores and the fitted members of weighted votes."""
    y = features.labels
    records = [dict(params=p, setting=", ".join(f"{k}={v}" for k, v in p.items())) for p in settings]
    for i, (train, valid) in enumerate(splits):
        file = log.run / f"grid_{name}_fold{i}.json"
        if file.exists():
            records = read(file)
            continue
        models = FoldModels(features, train, valid)
        for record in records:
            start = perf_counter()
            p, fitted = models.predict(name, **record["params"])
            record[f"split{i}_elapsed_s"] = perf_counter() - start
            for part, actual, outputs in [("train", y[train], fitted), ("test", y[valid], p)]:
                for metric, value in scores(actual, outputs.argmax(1)).items():
                    record[f"split{i}_{part}_{metric}"] = value
        save(file, records)
    result = pd.DataFrame(records)
    for metric in SCORING:
        for part in ["train", "test"]:
            key = part + "_" + metric
            values = result[[f"split{i}_{key}" for i in range(len(splits))]]
            result["mean_" + key] = values.mean(axis=1)
            result["std_" + key] = values.std(axis=1, ddof=0)
        result["rank_test_" + metric] = result["mean_test_" + metric].rank(ascending=False, method="min")
    return result


def grid_search(features, dev, splits, log, folder):
    grids = {name + "_svm": grid for name, grid in TEXT_GRID.items()}
    grids["M04_trees"] = list(ParameterGrid(TREE_GRID))
    grids["M06_vote"] = [dict(weights=w) for w in PAIR_WEIGHTS[:5]]
    best = {}
    for title, grid in grids.items():
        path = log.run / (title + "_cv_results.csv")
        name = title.split("_")[0]
        log.event("grid", title)
        if path.exists():
            table = pd.read_csv(path)
        else:
            if title.endswith("_svm"):
                table = text_grid(features, dev, splits, name, grid)
            else:
                table = stack_grid(features, splits, name, grid, log)
            temp = path.with_suffix(".tmp")
            table.to_csv(temp, index=False)
            temp.replace(path)
        grid_plot(table, title, folder)
        row = table.loc[table.mean_test_f1_macro.idxmax()]
        best[title] = dict(setting=row.setting, score=float(row.mean_test_f1_macro))
        print(title, best[title], flush=True)
    save(log.run / "grid_diagnostics.json", best)

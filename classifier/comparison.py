"""Fixed model comparison. Only the development folds participate in selection."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.dummy import DummyClassifier

from .evaluation import folds, paired_interval
from .experiment_log import save
from .stack_de_svmss import (DEDUPLICATE, STRIP_HEADERS, VIEWS, TREES, model_for,
                             GENRES, MODELS, SINGLES, STACK_VIEWS,
                             TREE_OVERRIDES, VOTES, SongStack, vote)


class FoldModels:
    """Share SVM predictions within a fold. The validation labels are never used here."""

    def __init__(self, features, train, valid):
        self.features = features
        self.train = train
        self.valid = valid
        self.y = features.labels[train]
        self.direct = {}
        self.inner = {}
        self.stacks = {}
        self.costs = {}

    def text(self, view):
        if view not in self.direct:
            start = len(self.features.times)
            self.direct[view] = self.features.scores(view, self.train, self.valid, False, True)
            self.costs[view] = self.features.times[start:]
        return self.direct[view]

    def out_of_fold(self, view):
        if view not in self.inner:
            f = self.features
            start = len(f.times)
            positions = np.empty(len(f.texts), dtype=int)
            positions[self.train] = np.arange(len(self.train))
            oof = np.empty((len(self.train), len(GENRES)), dtype=np.float32)
            for a, b in folds(self.train, f.texts, f.labels, 3):
                oof[positions[b]] = f.scores(view, a, b, False)
            self.inner[view] = oof
            seconds = sum(t["seconds"] for t in f.times[start:] if t["stage"] in ("fit", "predict"))
            self.costs["inner_" + view] = [dict(stage="fit_inner", seconds=seconds)]
        return self.inner[view]

    def stack(self, name, **settings):
        key = (name, tuple(sorted(settings.items())))
        if key not in self.stacks:
            views = STACK_VIEWS[name]
            train_scores = [self.out_of_fold(v) for v in views]
            valid, fitted = zip(*(self.text(v) for v in views))
            layout = self.features.layout
            start = perf_counter()
            model = SongStack(**(TREE_OVERRIDES.get(name, {}) | settings)).fit(train_scores, layout[self.train], self.y)
            fit_time = perf_counter() - start
            start = perf_counter()
            p = model.predict_proba(valid, layout[self.valid])
            self.costs[key] = [dict(stage="fit_stack", seconds=fit_time),
                               dict(stage="predict_stack", seconds=perf_counter() - start)]
            # In-sample predictions of the complete fitted pipeline for learning curves.
            self.stacks[key] = p, model.predict_proba(fitted, layout[self.train])
        return self.stacks[key]

    def predict(self, name, **params):
        """Return validation and training outputs, in that order."""
        if name == "M00":
            start = perf_counter()
            model = DummyClassifier(strategy="most_frequent").fit(self.train[:, None], self.y)
            fit_time = perf_counter() - start
            start = perf_counter()
            p = model.predict_proba(self.valid[:, None])
            self.costs[name] = [dict(stage="fit", seconds=fit_time),
                                dict(stage="predict", seconds=perf_counter() - start)]
            return p, model.predict_proba(self.train[:, None])
        if name in SINGLES:
            # A monotone normalization keeps the SVM argmax. These are not calibrated.
            return tuple(softmax(s, axis=1) for s in self.text(SINGLES[name]))
        if name in VOTES:
            members, weights = VOTES[name]
            outputs = zip(*(self.stack(tree) for tree in members))
            return tuple(vote(p, "soft", params.get("weights", weights)) for p in outputs)
        return self.stack(name, **params)

    def cost(self, name):
        if name == "M00":
            return self.costs[name]
        if name in SINGLES:
            return self.costs[SINGLES[name]]
        trees = VOTES[name][0] if name in VOTES else [name]
        views = sorted({view for tree in trees for view in STACK_VIEWS[tree]})
        times = []
        for view in views:
            times.extend(self.costs[view])
            times.extend(self.costs["inner_" + view])
        for tree in trees:
            times.extend(self.costs[tree, ()])
        return times


def version(name):
    """Expand each recipe so a saved run explains exactly what was compared."""
    if name == "M00":
        return {"strategy": "most_frequent"}
    if name in VOTES:
        members, weights = VOTES[name]
        return dict(soft_vote={m: version(m) for m in members}, members=members, weights=weights)
    views = [SINGLES[name]] if name in SINGLES else STACK_VIEWS[name]
    inputs = {}
    for view in views:
        model = model_for(view)
        inputs[view] = dict(remove_headers=view in STRIP_HEADERS,
                            remove_repeated_lines=view in DEDUPLICATE,
                            tfidf=VIEWS[view], estimator=type(model).__name__,
                            settings=model.get_params())
    recipe = dict(inputs=inputs)
    if name in STACK_VIEWS:
        recipe.update(trees=TREES | TREE_OVERRIDES.get(name, {}),
                      layout="16 measurements on raw lyrics", weights="inverse first SVM OOF F1")
    return recipe


def spec(name):
    if name in SINGLES:
        return name, "single", [SINGLES[name]], ()
    if name in VOTES:
        return name, "soft", *VOTES[name]
    return name, "stack" if name in STACK_VIEWS else "dummy", STACK_VIEWS.get(name, []), ()


def evaluate_fold(models, names, stage, log):
    outputs = {}
    for name in names:
        times = []

        def predict():
            p, _ = models.predict(name)
            times.extend(models.cost(name))
            return p

        outputs[name] = log.record(stage, spec(name), predict, models.features.labels[models.valid],
                                   outputs.get("M00"), times)
    return outputs


def compare(features, dev, hold, splits, log, confirm):
    y = features.labels
    save(log.run / "versions.json", {name: version(name) for name in MODELS})
    positions = np.empty(len(y), dtype=int)
    positions[dev] = np.arange(len(dev))
    pooled = {name: np.empty((len(dev), len(GENRES))) for name in MODELS}
    seen = np.zeros(len(dev), dtype=int)
    for i, (train, valid) in enumerate(splits, 1):
        start = len(features.benchmarks)
        outputs = evaluate_fold(FoldModels(features, train, valid), MODELS, f"fold{i}", log)
        for entry in features.benchmarks[start:]:
            save(log.run / f"benchmark_{i}_{entry['view']}.json", dict(entry, fold=i))
        seen[positions[valid]] += 1
        for name, p in outputs.items():
            pooled[name][positions[valid]] = p
    if not np.all(seen == 1):
        raise ValueError("Each development song must be validated exactly once")

    table = pd.DataFrame(log.rows)
    table = table[table.stage.str.startswith("fold")]
    summary = table.groupby("name")[["macro_f1", "macro_precision", "macro_recall",
                                     "accuracy", "fit_seconds", "predict_seconds"]].mean()
    summary["fold_sd"] = table.groupby("name").macro_f1.std(ddof=0)
    paired = table.pivot(index="stage", columns="name", values="macro_f1")
    paired.to_csv(log.run / "fold_f1.csv")
    paired.subtract(paired.M04, axis=0).to_csv(log.run / "paired_vs_M04.csv")
    summary["delta_vs_M04"] = summary.macro_f1 - summary.loc["M04", "macro_f1"]
    summary["folds_won_vs_M04"] = paired.gt(paired.M04, axis=0).sum()
    summary["model"] = summary.index.map(MODELS)
    summary = summary.sort_values("macro_f1", ascending=False, kind="stable")
    winner = summary.index[0]
    for name, p in pooled.items():
        log.record("oof", spec(name), lambda: p, y[dev], pooled["M00"], [])
        summary.loc[name, "pooled_f1"] = log.rows[-1]["macro_f1"]
    summary.to_csv(log.run / "comparison.csv")
    from .visualization import benchmark
    benchmark(features, summary, log)
    selection = dict(winner=winner, criterion="mean fold macro F1", models=MODELS)
    if winner != "M04":
        selection["paired_oof_delta_95"] = paired_interval(
            y[dev], pooled["M04"].argmax(1), pooled[winner].argmax(1))
    save(log.run / "winner.json", selection)
    print(summary[["model", "macro_f1", "fold_sd"]], flush=True)
    if confirm:
        evaluate_fold(FoldModels(features, dev, hold), [winner], "holdout", log)
    return winner, summary

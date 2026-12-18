"""Run from the repository root with python -m classifier.classifier."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from scipy.special import softmax
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .comparison import FoldModels, compare
from .evaluation import folds, split, paired_interval
from .visualization import dashboard, plot_results, report
from .experiment_log import ExperimentLog, RESULTS, save, digest
from .preprocessing import Features
from .stack_de_svmss import (GENRES, NB, SEED, STACKS, SongStack, calibrate,
                             experiments, vote)

DATA = Path(__file__).resolve().parents[1] / "data"
CACHE = DATA / "cache" / "classifier"


class Comparison:
    """All candidates on a split share training rows and base predictions."""

    def __init__(self, features, train, test, persist=False):
        self.features = features
        self.train = train
        self.test = test
        self.y = features.labels[train]
        self.inner = list(folds(train, features.texts, features.labels, 3))
        self.position = np.empty(len(features.texts), dtype=int)
        self.position[train] = np.arange(len(train))
        self.persist = persist
        self.text = {}
        self.outputs = {}

    def text_scores(self, name):
        if name not in self.text:
            train_scores = np.empty((len(self.train), len(GENRES)), dtype=np.float32)
            for a, b in self.inner:
                train_scores[self.position[b]] = self.features.scores(name, a, b, self.persist)
            test_scores = self.features.scores(name, self.train, self.test, self.persist)
            self.text[name] = train_scores, test_scores
        return self.text[name]

    def stack(self, members):
        scores = [self.text_scores(name) for name in members]
        train = [softmax(x, axis=1) if name in NB else x
                 for name, (x, _) in zip(members, scores)]
        test = [softmax(z, axis=1) if name in NB else z
                for name, (_, z) in zip(members, scores)]
        layout = self.features.layout
        start = perf_counter()
        model = SongStack().fit(train, layout[self.train], self.y)
        self.features.times.append(dict(stage="fit_stack", seconds=perf_counter() - start))
        start = perf_counter()
        p = model.predict_proba(test, layout[self.test])
        self.features.times.append(dict(stage="predict_stack", seconds=perf_counter() - start))
        return p

    def member(self, name):
        if name not in self.outputs:
            if name in STACKS:
                self.outputs[name] = self.stack(STACKS[name])
            else:
                x, z = self.text_scores(name)
                self.outputs[name] = calibrate(x, self.y, z)
        return self.outputs[name]

    def predict(self, spec):
        name, method, members, weights = spec
        if method == "single":
            return self.member(name)
        if method == "stack":
            return self.member(name) if name in STACKS else self.stack(members)
        probabilities = [self.member(m) for m in members]
        if method == "genre":
            # Adjust only one weak genre. Renormalize to keep each row summing to one.
            p = vote(probabilities, "soft", weights[:2])
            genre, share = weights[2:]
            p[:, genre] = vote(probabilities, "soft", [share, 10 - share])[:, genre]
            return p / p.sum(axis=1, keepdims=True)
        return vote(probabilities, method, weights)


def search(features, a, b, group, log):
    comparison = Comparison(features, a, b, persist=True)
    y = features.labels[b]
    np.save(log.run / "development_rows.npy", b)
    base = None
    candidates = []
    tested = set()

    def evaluate(spec):
        p = log.record("dev", spec, lambda: comparison.predict(spec), y, base, features.times)
        if spec[0] in STACKS or spec[1] == "single":
            comparison.outputs[spec[0]] = p
        return p

    for spec in experiments(group):
        if spec[1] == "stack":
            for member in spec[2]:
                if member not in tested and base is not None:
                    evaluate((member, "single", [member], ()))
                    tested.add(member)
        p = evaluate(spec)
        if base is None:
            base = p
            evaluate(("A", "single", ["A"], ()))
            tested.add("A")
        candidates.append((log.rows[-1]["macro_f1"], spec))

    # Only try genre-specific weights when a global pair has recovered real errors.
    pairs = [(score, spec) for score, spec in candidates
             if spec[1] == "soft" and len(spec[2]) == 2 and score > candidates[0][0]]
    if pairs:
        _, (_, _, members, weights) = max(pairs, key=lambda x: x[0])
        for genre in [0, 4]:
            recovered = ((y == genre) & (base.argmax(1) != y) &
                         (comparison.member(members[1]).argmax(1) == y))
            if recovered.any():
                for share in (3, 5, 7, 9):
                    spec = ("E15", "genre", members, (*weights, genre, share))
                    evaluate(spec)
                    candidates.append((log.rows[-1]["macro_f1"], spec))

    # Within 0.0015 prefer fewer distinct text views and fewer tree fits.
    best = max(score for score, _ in candidates)
    close = [(s, spec) for s, spec in candidates if s >= best - 0.0015]

    def complexity(item):
        score, (name, method, members, _) = item
        views = {v for m in members for v in STACKS.get(m, [m])}
        trees = 1 if method == "stack" else sum(m in STACKS for m in members)
        return (any(v in NB for v in views), len(views), trees, method == "genre", -score)

    chosen = min(close, key=complexity)[1]
    result = dict(baseline=candidates[0][1], chosen=chosen, best_score=best)
    save(log.run / "selection.json", result)
    print("Development selection", result, flush=True)
    return result


def confirm(features, dev, hold, selection, log):
    base, chosen = selection["baseline"], selection["chosen"]
    y = features.labels
    rows = []
    baseline = []
    candidate = []
    for i, (train, test) in enumerate(folds(dev, features.texts, y, 5)):
        comparison = Comparison(features, train, test)
        stage = f"fold{i + 1}"
        np.save(log.run / (stage + "_rows.npy"), test)
        p = log.record(stage, base, lambda: comparison.predict(base), y[test], None, features.times)
        q = p if chosen == base else log.record(
            stage, chosen, lambda: comparison.predict(chosen), y[test], p, features.times)
        rows.extend(test)
        baseline.extend(p.argmax(1))
        candidate.extend(q.argmax(1))
    baseline, candidate = np.array(baseline), np.array(candidate)
    interval = paired_interval(y[rows], baseline, candidate)
    # Choose before opening the holdout. Never use holdout scores to switch models.
    winner = chosen if interval[0] > 0 else base
    save(log.run / "winner.json", dict(spec=winner, paired_cv_delta=interval))
    comparison = Comparison(features, dev, hold)
    np.save(log.run / "holdout_rows.npy", hold)
    p = log.record("holdout", base, lambda: comparison.predict(base), y[hold], None, features.times)
    q = p if winner == base else log.record(
        "holdout", winner, lambda: comparison.predict(winner), y[hold], p, features.times)
    interval = paired_interval(y[hold], p.argmax(1), q.argmax(1))
    save(log.run / "holdout_delta.json", interval)
    print("Holdout macro F1", log.rows[-1]["macro_f1"], "paired difference", interval, flush=True)
    return winner


def submission_table(template, ids, p):
    if len(ids) != 33742 or not ids.is_unique or not template.id.is_unique or set(ids) != set(template.id):
        raise ValueError("Unexpected submission IDs")
    if p.shape != (len(ids), len(GENRES)) or not np.isfinite(p).all():
        raise ValueError("Invalid submission predictions")
    template = template.copy()
    template["tag"] = template.id.map(dict(zip(ids, np.array(GENRES)[p.argmax(1)])))
    return template


def submit(features, spec, ids, log):
    template = pd.read_csv(DATA / "sample_submission.csv")
    train = np.arange(len(features.labels))
    test = np.arange(len(train), len(features.texts))
    start = perf_counter()
    if isinstance(spec, str):
        p, _ = FoldModels(features, train, test).predict(spec)
    else:
        p = Comparison(features, train, test).predict(spec)
    np.save(log.run / "test_probabilities.npy", p)
    template = submission_table(template, ids, p)
    path = RESULTS / "submissions" / (log.run.name + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(path, index=False)
    save(log.run / "submission.json", dict(spec=spec, path=str(path), kaggle_score=None,
                                            seconds=perf_counter() - start))
    print(path)


def run(args):
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "lyrics", "tag"])
    if args.sample:
        train, _ = train_test_split(train, train_size=args.sample, random_state=SEED,
                                    stratify=train.tag)
    y = pd.Index(GENRES).get_indexer(train.tag)
    if (y < 0).any() or np.bincount(y, minlength=len(GENRES)).min() < 12:
        raise ValueError("Expected all six genres. Try a sample of at least 1200.")
    texts = train.lyrics.fillna("").to_numpy(dtype=object)
    dev, hold, a, b = split(texts, y)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(train).values.tobytes()).hexdigest()
    settings = dict(sample=len(y), dataset=fingerprint, sklearn=sklearn.__version__, numpy=np.__version__,
                    confirm=bool(args.confirm or args.submission), submission=args.submission,
                    group=args.experiment, seed=SEED, note=args.note, inner_folds=3)
    log = ExperimentLog(settings, args.resume)
    try:
        np.save(log.run / "song_ids.npy", train.id.to_numpy())
        cache = CACHE / digest([fingerprint, sklearn.__version__, np.__version__])
        features = Features(texts, y, cache)
        folder = RESULTS / "figures" / log.run.name
        folder.mkdir(parents=True, exist_ok=True)
        if args.experiment in ("comparison", "grid", "curves"):
            splits = list(folds(dev, texts, y, 5))
            np.savez(log.run / "splits.npz", dev=dev, hold=hold,
                     **{f"train{i}": t for i, (t, _) in enumerate(splits, 1)},
                     **{f"valid{i}": v for i, (_, v) in enumerate(splits, 1)})
            if args.experiment == "grid":
                from .diagnostics import grid_search
                grid_search(features, dev, splits, log, folder)
            else:
                winner, summary = compare(features, dev, hold, splits, log, args.confirm or args.submission)
                dashboard(log, summary, y[dev], folder)
                if args.experiment == "curves":
                    from .diagnostics import learning_curves
                    learning_curves(features, splits, winner, log, folder)
                report(log, summary, args.sample, len(dev), len(hold))
        else:
            selection = search(features, a, b, args.experiment, log)
            if args.confirm or args.submission:
                winner = confirm(features, dev, hold, selection, log)
        plot_results(log.rows, folder)
        if args.submission:
            test = pd.read_csv(DATA / "test.csv", usecols=["id", "lyrics"])
            all_texts = np.concatenate([texts, test.lyrics.fillna("").to_numpy(dtype=object)])
            test_hash = hashlib.sha256(pd.util.hash_pandas_object(test).values.tobytes()).hexdigest()
            submit(Features(all_texts, y, cache / test_hash[:16]), winner, test.id, log)
    except BaseException as error:
        log.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        raise
    log.finish("done")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["comparison", "grid", "curves", "baseline", "voting", "all"], default="comparison")
    parser.add_argument("--sample", type=int, default=0, help="Stratified sample size, 0 uses all songs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm", action="store_true", help="Run nested stacking CV and holdout")
    parser.add_argument("--submission", choices=["best"], help="Confirm and refit on all songs")
    parser.add_argument("--note", default="Compare character stack with the configured alternatives")
    args = parser.parse_args()
    if args.experiment == "grid" and (args.confirm or args.submission):
        parser.error("Grid diagnostics never select a version for the holdout or submission")
    if args.sample and args.submission:
        parser.error("A sample run cannot produce a submission")
    with threadpool_limits(limits=2):
        run(args)


if __name__ == "__main__":
    main()

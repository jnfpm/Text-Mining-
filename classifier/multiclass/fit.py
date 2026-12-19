"""Fit the three scikit-learn strategies on exactly the same fold-local TF-IDF."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from threadpoolctl import threadpool_limits

from ..evaluation import folds
from ..experiment_log import digest, save
from ..nb_trials import CACHE, PARENT, data
from ..preprocessing import Features, fold_tfidf
from ..stack_de_svmss import GENRES, SEED, VIEWS, model_for


def strategies():
    # At seed 42 the default nine bits give pop and R&B identical codes.
    return {
        "OvR": OneVsRestClassifier(model_for("B"), n_jobs=1),
        "OvO": OneVsOneClassifier(model_for("B"), n_jobs=1),
        "ECOC": OutputCodeClassifier(model_for("B"), code_size=2, random_state=SEED, n_jobs=1),
    }


def class_scores(model, X):
    if not np.array_equal(model.classes_, np.arange(len(GENRES))):
        raise ValueError("Unexpected genre order or a missing genre")
    if isinstance(model, OutputCodeClassifier):
        codes = model.code_book_
        if len(np.unique(codes, axis=0)) < len(GENRES) or np.any(np.ptp(codes, axis=0) == 0):
            raise ValueError("Use distinct genre codes and nonconstant bits")
        # sklearn chooses the nearest code. A larger negative distance is better.
        bits = np.column_stack([est.decision_function(X) for est in model.estimators_])
        return -euclidean_distances(bits, codes)
    return model.decision_function(X)


def inputs():
    texts, y, split, fingerprint = data()
    cache = CACHE.parent / digest([fingerprint, sklearn.__version__, np.__version__])
    features = Features(texts, y, cache)
    source = [Path(p).read_bytes() for p in (Path(__file__), Path(__file__).parents[1] / "preprocessing.py",
                                              Path(__file__).parents[1] / "evaluation.py",
                                              Path(__file__).parents[1] / "stack_de_svmss.py")]
    key = digest([PARENT, joblib.hash(source), joblib.hash(split)])
    folder = cache / "multiclass" / key
    folder.mkdir(exist_ok=True, parents=True)
    order = np.concatenate([split[f"valid{i}"] for i in range(1, 6)])
    if not np.array_equal(np.sort(order), np.sort(split["dev"])) or np.intersect1d(order, split["hold"]).size:
        raise ValueError("Invalid reference partitions")
    return features, split, folder


def partitions(features, split):
    for i in range(1, 6):
        train, valid = split[f"train{i}"], split[f"valid{i}"]
        yield f"fold{i}", train, valid
        for j, (a, b) in enumerate(folds(train, features.texts, features.labels, 3), 1):
            yield f"fold{i}_inner{j}", a, b


def fit_split(counts, labels, stage, train, valid, folder):
    path = folder / (stage + ".npz")
    if path.exists():
        return
    start = perf_counter()
    X, Z = fold_tfidf(counts, train, valid, VIEWS["B"])
    result = dict(valid=valid, features=X.shape[1], tfidf=perf_counter() - start)
    for name, model in strategies().items():
        start = perf_counter()
        model.fit(X, labels[train])
        result[name + "_fit"] = perf_counter() - start
        start = perf_counter()
        scores = class_scores(model, Z)
        result[name + "_predict"] = perf_counter() - start
        if not np.array_equal(scores.argmax(1), model.predict(Z)):
            raise ValueError(f"{name} scores disagree with sklearn predictions")
        if name == "ECOC":
            result["codes"] = model.code_book_
        result[name] = scores
        print(stage, name, round(result[name + "_fit"], 1), "seconds", flush=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **result)
    temp.replace(path)


def prepare(features, split, folder, workers):
    pending = [row for row in partitions(features, split) if not (folder / (row[0] + ".npz")).exists()]
    if not pending:
        return
    counts = features.counts("B")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fit_split, counts, features.labels, *row, folder) for row in pending]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(1):
        f, splits, directory = inputs()
        print(directory, flush=True)
        save(directory / "settings.json", dict(parent=PARENT, strategies=str(strategies()), sklearn=sklearn.__version__))
        prepare(f, splits, directory, args.workers)

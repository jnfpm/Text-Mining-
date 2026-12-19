"""Fit the M13 word variant and M08 character variants, preserving the original CSV."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from threadpoolctl import threadpool_limits

from ..classifier import submission_table
from ..comparison import FoldModels
from ..evaluation import folds
from ..experiment_log import RESULTS, digest, save
from ..nb_trials import CACHE, PARENT, ROOT, data
from ..preprocessing import Features, fold_tfidf
from ..stack_de_svmss import GENRES, SEED, VIEWS, SongStack, model_for, vote
from .fit import class_scores, strategies


def models(view):
    if view == "B":
        return {"ECOC": strategies()["ECOC"]}
    return {
        "OvO": OneVsOneClassifier(model_for("R"), n_jobs=1),
        "OvR": OneVsRestClassifier(model_for("R"), n_jobs=1),
        "ECOC": OutputCodeClassifier(model_for("R"), code_size=2, random_state=SEED, n_jobs=1),
    }


def fit_part(counts, y, view, train, valid, directory, stage):
    paths = {k: directory / f"{stage}_{k}.npz" for k in models(view)}
    if all(p.exists() for p in paths.values()):
        return
    print(stage, "TF-IDF", len(train), len(valid), flush=True)
    X, Z = fold_tfidf(counts, train, valid, VIEWS[view])
    for name, model in models(view).items():
        path = paths[name]
        if path.exists():
            continue
        start = perf_counter()
        model.fit(X, y[train])
        scores = class_scores(model, Z)
        if not np.array_equal(scores.argmax(1), model.predict(Z)):
            raise ValueError(f"{name} decoding mismatch")
        temp = path.with_suffix(".tmp.npz")
        elapsed = perf_counter() - start
        np.savez(temp, valid=valid, scores=scores, seconds=elapsed, features=X.shape[1])
        temp.replace(path)
        print(stage, name, round(elapsed, 1), "seconds", flush=True)


def fit_stacks(f, view, train, valid, directory, workers):
    directory.mkdir(exist_ok=True, parents=True)
    counts = f.counts(view)
    inner = list(folds(train, f.texts, f.labels, 3))
    parts = [(f"inner{i}", a, b) for i, (a, b) in enumerate(inner, 1)]
    parts.append(("outer", train, valid))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fit_part, counts, f.labels, view, a, b, directory, stage)
                for stage, a, b in parts]
        for job in jobs:
            job.result()
    for name in models(view):
        oof = np.full((len(f.texts), len(GENRES)), np.nan, dtype=np.float32)
        for stage, a, b in parts:
            with np.load(directory / f"{stage}_{name}.npz") as saved:
                np.testing.assert_array_equal(saved["valid"], b)
                if stage == "outer":
                    outer = saved["scores"]
                else:
                    oof[b] = saved["scores"]
        if not np.isfinite(oof[train]).all() or np.isfinite(oof[valid]).any():
            raise ValueError("Invalid training partition")
        stack = SongStack().fit([oof[train]], f.layout[train], f.labels[train])
        p = stack.predict_proba([outer], f.layout[valid])
        np.save(directory / f"stack_{name}.npy", p)
        yield name, p


def write_submission(directory, name, ids, p):
    template = pd.read_csv(ROOT / "data/sample_submission.csv")
    frame = submission_table(template, ids, p)
    if (p < 0).any() or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid probabilities")
    path = directory / (name + ".csv")
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    check = pd.read_csv(temp)
    assert check.columns.tolist() == ["id", "tag"] and check.id.equals(template.id)
    assert check.tag.isin(GENRES).all() and check.equals(frame)
    temp.replace(path)
    np.save(path.with_suffix(".npy"), p)
    save(path.with_suffix(".json"), dict(name=name, rows=len(check), parent=PARENT,
         sha256=hashlib.sha256(path.read_bytes()).hexdigest(), counts=check.tag.value_counts().to_dict()))
    print(path, flush=True)


def run(view, workers):
    texts, y, _, fingerprint = data()
    test = pd.read_csv(ROOT / "data/test.csv", usecols=["id", "lyrics"])
    test_hash = hashlib.sha256(pd.util.hash_pandas_object(test).values.tobytes()).hexdigest()[:16]
    cache = CACHE.parent / digest([fingerprint, sklearn.__version__, np.__version__]) / test_hash
    all_texts = np.concatenate([texts, test.lyrics.fillna("").to_numpy(dtype=object)])
    f = Features(all_texts, y, cache)
    train, valid = np.arange(len(y)), np.arange(len(y), len(all_texts))
    source = [Path(p).read_bytes() for p in (Path(__file__), Path(__file__).with_name("fit.py"),
              Path(__file__).parents[1] / "stack_de_svmss.py", Path(__file__).parents[1] / "evaluation.py",
              ROOT / "tools/lyric_cleaning.py")]
    directory = RESULTS / "submissions" / ("multiclass_" + digest([test_hash, fingerprint, joblib.hash(source),
                                                               sklearn.__version__, f.cache.name]))
    directory.mkdir(parents=True, exist_ok=True)
    print(directory, flush=True)
    save(directory / f"settings_{view}.json", dict(models=str(models(view)), view=VIEWS[view],
         train=len(train), test=len(valid), fingerprint=fingerprint, test_hash=test_hash))
    for name, p in fit_stacks(f, view, train, valid, directory / view, workers):
        if view == "B":
            native = FoldModels(f, train, valid)
            char = native.predict("M08")[0]
            np.testing.assert_allclose(native.predict("M13")[0],
                np.load(RESULTS / "experiments" / PARENT / "test_probabilities.npy"), atol=1e-6)
            p = vote([char, p], "soft", (7, 3))
            label = "M13_OutputCode"
        else:
            label = "M08_" + {"OvR": "OneVsRest", "OvO": "OneVsOne", "ECOC": "OutputCode"}[name]
        write_submission(directory, label, test.id, p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=["B", "R"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with threadpool_limits(2):
        run(args.view, args.workers)

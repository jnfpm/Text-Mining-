"""Compare M08 strategies with disjoint text, tree and evaluation sets.

Each SVM has already predicted a third of the songs it did not train on.
Within that third, use five folds to fit and validate the trees. Keeping the
thirds separate prevents the SVM from seeing any tree-validation labels.
These diagnostics use different training sizes from the historical M13 run.
"""

import argparse
import hashlib
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from ..evaluation import folds, metrics, paired_interval, scores
from ..experiment_log import digest, read, save
from ..nb_trials import CACHE, ROOT, data
from ..preprocessing import Features
from ..stack_de_svmss import GENRES, SongStack
from ..visualization import plot_results


def crossfit_tree(margins, layout, labels, splits):
    p = np.full((len(labels), len(GENRES)), np.nan)
    for train, valid in splits:
        if np.intersect1d(train, valid).size or np.isfinite(p[valid]).any():
            raise ValueError("Overlapping folds")
        model = SongStack().fit([margins[train]], layout[train], labels[train])
        p[valid] = model.predict_proba([margins[valid]], layout[valid])
    if not np.isfinite(p).all():
        raise ValueError("Incomplete validation predictions")
    return p


def compare(directory, names, worker=None):
    texts, y, _, fingerprint = data()
    settings = read(directory / "settings_R.json")
    if settings["fingerprint"] != fingerprint:
        raise ValueError("Training data changed")
    cache = CACHE.parent / digest([fingerprint, sklearn.__version__, np.__version__])
    test = pd.read_csv(ROOT / "data/test.csv", usecols=["id", "lyrics"])
    test_hash = hashlib.sha256(pd.util.hash_pandas_object(test).values.tobytes()).hexdigest()[:16]
    if test_hash != settings["test_hash"]:
        raise ValueError("Test data changed")
    all_texts = np.concatenate([texts, test.lyrics.fillna("").to_numpy(dtype=object)])
    reference = Features(all_texts, y, cache / test_hash)
    out = directory / "M08_diagnostics"
    out.mkdir(exist_ok=True)
    names = ["native", *names]
    predictions = {name: np.empty((len(y), len(GENRES))) for name in names}
    rows = []
    blocks = list(folds(np.arange(len(y)), texts, y, 3))
    pending = [(i, name) for name in names for i in range(1, 4)]
    while pending:
        ready = [(i, name) for i, name in pending if name == "native" or
                 (directory / "R" / f"inner{i}_{name}.npz").exists()]
        if not ready:
            if not worker or not worker.is_running():
                raise FileNotFoundError(f"Missing M08 scores for {pending}")
            sleep(20)
            continue
        i, name = ready[0]
        train, block = blocks[i - 1]
        labels = y[block]
        splits = list(folds(np.arange(len(block)), texts[block], labels, 5))
        path = out / f"part{i}_{name}.npy"
        if name == "native":
            margins = reference.scores("R", train, block, False)
        else:
            with np.load(directory / "R" / f"inner{i}_{name}.npz") as file:
                np.testing.assert_array_equal(file["valid"], block)
                margins = file["scores"]
        if path.exists():
            p = np.load(path)
        else:
            p = crossfit_tree(margins.astype(np.float32), reference.layout[block], labels, splits)
            np.save(path, p)
        predictions[name][block] = p
        row = dict(part=i, name=name, direct_f1=scores(labels, margins.argmax(1))["f1_macro"],
                   **scores(labels, p.argmax(1)))
        print(row, flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "parts.csv", index=False)
        pending.remove((i, name))
    table = pd.DataFrame(rows)
    summary = table.drop(columns="part").groupby("name").mean()
    summary["delta"] = summary.f1_macro - summary.loc["native", "f1_macro"]
    summary.sort_values("f1_macro", ascending=False).to_csv(out / "comparison.csv")
    print(summary, flush=True)
    reports = []
    baseline = predictions["native"].argmax(1)
    for name, p in predictions.items():
        report = dict(id=name, stage="oof", name="M08 split check " + name,
                      **metrics(y, p, baseline), paired_interval=paired_interval(y, baseline, p.argmax(1)))
        save(out / (name + ".json"), report)
        reports.append(report)
    plot_results(reports, out / "figures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--names", nargs="+", choices=["OvO", "OvR", "ECOC"], default=["OvO", "OvR", "ECOC"])
    parser.add_argument("--follow-pid", type=int)
    args = parser.parse_args()
    worker = None
    if args.follow_pid:
        import psutil
        worker = psutil.Process(args.follow_pid)
    with threadpool_limits(1):
        compare(args.directory, args.names, worker)

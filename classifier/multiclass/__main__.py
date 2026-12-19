"""Reproduce the word comparisons and replace only M13's 30% word branch."""

import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from ..evaluation import metrics, paired_interval
from ..experiment_log import RESULTS, save
from ..nb_trials import PARENT
from ..stack_de_svmss import GENRES, SongStack, vote
from ..visualization import plot_results
from .fit import inputs, partitions, prepare, strategies


def original(stage, name):
    parent = RESULTS / "experiments" / PARENT
    path, = parent.glob(f"{stage}_{name}_*.npy")
    return np.load(path)


def load_scores(folder, stage, valid):
    with np.load(folder / (stage + ".npz")) as saved:
        if not np.array_equal(saved["valid"], valid):
            raise ValueError(f"{stage} validation songs are out of order")
        return dict(saved)


def score_fold(features, folder, parts, run):
    stage, train, valid = parts[0]
    outer = load_scores(folder, stage, valid)
    names = list(strategies())
    inner = {name: np.empty((len(train), len(GENRES)), dtype=np.float32) for name in names}
    positions = np.full(len(features.labels), -1)
    positions[train] = np.arange(len(train))
    seen = np.zeros(len(train), dtype=int)
    times = []
    for key, a, b in parts:
        saved = outer if key == stage else load_scores(folder, key, b)
        if not np.array_equal(saved["codes"], outer["codes"]):
            raise ValueError("Inconsistent genre codes")
        if key != stage:
            if (positions[b] < 0).any() or np.intersect1d(a, b).size:
                raise ValueError("Invalid inner partition")
            np.add.at(seen, positions[b], 1)
            for name in names:
                inner[name][positions[b]] = saved[name]
        for name in names:
            times.append(dict(split=key, model=name, features=int(saved["features"]),
                              fit_s=float(saved[name + "_fit"]), predict_s=float(saved[name + "_predict"])))
    if not np.all(seen == 1):
        raise ValueError("Each training song needs one out-of-fold prediction")
    save(run / "codes.json", dict(zip(GENRES, outer["codes"].tolist())))
    pd.DataFrame(times).to_csv(run / (stage + "_times.csv"), index=False)
    native, _ = features.scores("B", train, valid, False, True)
    char = original(stage, "M08")
    output = {"word": {"native": native}, "stack": {"native": original(stage, "M07")},
              "vote": {"native": original(stage, "M13")}}
    np.testing.assert_allclose(vote([char, output["stack"]["native"]], "soft", (7, 3)),
                               output["vote"]["native"])
    for name in names:
        start = perf_counter()
        model = SongStack().fit([inner[name]], features.layout[train], features.labels[train])
        stack = model.predict_proba([outer[name]], features.layout[valid])
        output["word"][name] = outer[name]
        output["stack"][name] = stack
        output["vote"][name] = vote([char, stack], "soft", (7, 3))
        print(stage, name, "stack seconds", round(perf_counter() - start, 1), flush=True)
    return output


def record(run, stage, labels, output):
    rows = []
    for level, members in output.items():
        base = members["native"].argmax(1)
        for name, scores in members.items():
            if scores.shape != (len(labels), len(GENRES)) or not np.isfinite(scores).all():
                raise ValueError("Invalid class scores")
            key = f"{stage}_{level}_{name}"
            row = dict(id=key, stage=stage, name=level + "_" + name, level=level, strategy=name,
                       **metrics(labels, scores, base))
            if stage == "oof":
                row["paired_interval"] = paired_interval(labels, base, scores.argmax(1))
            np.save(run / (key + ".npy"), scores)
            save(run / (key + ".json"), row)
            rows.append(row)
    return rows


def summarize(rows, run):
    frame = pd.DataFrame(rows)
    paired = frame.pivot(index=["level", "strategy"], columns="stage", values="macro_f1")
    diff = paired - paired.xs("native", level="strategy").reindex(paired.index, level="level")
    summary = frame.groupby(["level", "strategy"])[
        ["macro_f1", "macro_precision", "macro_recall", "accuracy", *[g + "_f1" for g in GENRES]]
    ].mean()
    summary["sd"] = paired.std(axis=1, ddof=0)
    summary["delta"] = diff.mean(axis=1)
    summary["wins"] = (diff > 0).sum(axis=1)
    paired.to_csv(run / "fold_f1.csv")
    diff.to_csv(run / "paired_vs_native.csv")
    summary.to_csv(run / "comparison.csv")
    print(summary[["macro_f1", "delta", "wins"]].round(6), flush=True)
    return summary


def evaluate(features, split, folder, run, worker=None):
    parts = list(partitions(features, split))
    rows, order, pooled = [], [], {}
    for offset in range(0, len(parts), 4):
        stage, _, valid = parts[offset]
        if worker:
            files = [folder / (key + ".npz") for key, _, _ in parts[offset:offset + 4]]
            while not all(p.is_file() for p in files):
                if not worker.is_running():
                    raise RuntimeError("Precomputation stopped. Rerun without --follow-pid to resume.")
                sleep(5)
        output = score_fold(features, folder, parts[offset:offset + 4], run)
        order.append(valid)
        rows.extend(record(run, stage, features.labels[valid], output))
        for level, members in output.items():
            for name, scores in members.items():
                pooled.setdefault(level, {}).setdefault(name, []).append(scores)
        summary = summarize(rows, run)
        save(run / "status.json", dict(status="running", folds=len(order)))
    order = np.concatenate(order)
    np.save(run / "oof_ids.npy", np.load(RESULTS / "experiments" / PARENT / "song_ids.npy")[order])
    output = {level: {name: np.concatenate(values) for name, values in members.items()}
              for level, members in pooled.items()}
    oof = record(run, "oof", features.labels[order], output)
    plot_results(oof, run / "figures")
    from .report import write_report
    write_report(summary, oof, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--follow-pid", type=int, help="Wait for a running multiclass.fit process")
    args = parser.parse_args()
    run = RESULTS / "multiclass" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    print(run, flush=True)
    save(run / "source.json", {p.name: p.read_text(encoding="utf8") for p in Path(__file__).parent.glob("*.py")})
    save(run / "status.json", dict(status="running", folds=0))
    try:
        features, split, folder = inputs()
        save(run / "settings.json", dict(parent=PARENT, cache=folder.name, sklearn=sklearn.__version__,
                                          strategies={k: str(v) for k, v in strategies().items()}))
        worker = None
        if args.follow_pid:
            import psutil
            worker = psutil.Process(args.follow_pid)
        else:
            prepare(features, split, folder, args.workers)
        evaluate(features, split, folder, run, worker)
    except BaseException as error:
        save(run / "status.json", dict(status="interrupted", error=str(error)))
        raise
    save(run / "status.json", dict(status="done", folds=5))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()

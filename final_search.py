import argparse
import ctypes
import hashlib
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

START = perf_counter()
DEADLINE = float('inf')

for variable in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold

from final_model import GENRES, SEED, clean_song, genre_weights, make_text_model, song_layout

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TRAIN = DATA / "processed" / "clean_train.csv"
OUTPUT = DATA / "final_classifier"
SUBSETS = {
    "zero": [],
    "four": ["words", "characters per line", "repeated line share", "distinct word share"],
    "eight": list(song_layout("")),
}
GRID = list(ParameterGrid({
    "learning_rate": [0.05, 0.08, 0.12],
    "max_leaf_nodes": [7, 15, 31],
    "l2_regularization": [1, 5],
    "min_samples_leaf": [20, 100],
    "max_iter": [500],
    "early_stopping": [True],
    "random_state": [SEED],
}))
MARGIN = 0.002


def save_json(path, values):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, indent=2), encoding="utf-8")
    temp.replace(path)


def save_arrays(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez(file, **arrays)
    temp.replace(path)


def measure(labels, guesses):
    scores = f1_score(labels, guesses, labels=GENRES, average=None)
    result = dict(zip(GENRES, scores.tolist()))
    result["macro"] = float(scores.mean())
    return result


def split_rows(labels, texts):
    folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    splits = []
    for train, valid in folds.split(labels, labels):
        held_out = set(texts[valid])
        kept = [i for i in train if texts[i] not in held_out]
        logging.info("Removed %d copies, kept %d train and all %d valid",
                     len(train) - len(kept), len(kept), len(valid))
        splits.append((np.array(kept, dtype=int), valid))
    return splits


def run_fits(function, jobs):
    if perf_counter() >= DEADLINE:
        raise mp.TimeoutError
    workers = min(2, len(jobs))
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.starmap_async(function, jobs, chunksize=1)
        return results.get(timeout=max(0, DEADLINE - perf_counter()))


def fit_text(path, texts, labels, train, valid, include_train, deadline):
    if path.exists():
        return
    if perf_counter() >= deadline:
        raise mp.TimeoutError
    start = perf_counter()
    model = make_text_model()
    model.fit(texts[train], labels[train])
    assert list(model.classes_) == GENRES
    scores = model.decision_function(texts[valid])
    training = np.empty(0)
    if include_train:
        training = model.decision_function(texts[train])
    save_arrays(path, valid=valid, scores=scores, training=training,
                seconds=perf_counter() - start)


def prepare_fold(folder, texts, labels, train, valid, layout, ids):
    path = folder / "fold.npz"
    if path.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    paths = []
    for number, (inside, outside) in enumerate(split_rows(labels[train], texts[train])):
        inner = folder / f"inner_{number}.npz"
        paths.append(inner)
        jobs.append((inner, texts[train], labels[train],
                     inside, outside, False, DEADLINE))
    logging.info("Starting inner fits in %s", folder.name)
    run_fits(fit_text, jobs)
    oof = np.zeros((len(train), len(GENRES)))
    times = []
    for inner in paths:
        with np.load(inner) as fit:
            oof[fit["valid"]] = fit["scores"]
            times.append(float(fit["seconds"]))

    logging.info("Starting outer SVM in %s", folder.name)
    outer = folder / "outer.npz"
    run_fits(fit_text, [(outer, texts, labels, train, valid, True, DEADLINE)])
    with np.load(outer) as fit:
        save_arrays(path, train_ids=ids[train], valid_ids=ids[valid],
                    train_y=labels[train], valid_y=labels[valid],
                    train_layout=layout[train], valid_layout=layout[valid],
                    columns=SUBSETS["eight"], oof=oof, scores=fit["scores"],
                    training=fit["training"], inner_seconds=times, seconds=fit["seconds"])


def prepare_data(cache):
    songs = pd.read_csv(TRAIN, usecols=["lyrics", "id", "tag"], encoding="utf-8")
    logging.info("Cleaning %d training songs", len(songs))
    texts = songs["lyrics"].fillna("").map(clean_song).to_numpy()
    labels = songs["tag"].to_numpy(dtype=str)
    ids = songs["id"].to_numpy(dtype=str)
    layout = pd.DataFrame([song_layout(text) for text in texts]).to_numpy()
    for number, (train, valid) in enumerate(split_rows(labels, texts), 1):
        prepare_fold(cache / f"fold_{number}", texts, labels, train, valid, layout, ids)


def snapshot():
    source = {"sklearn": sklearn.__version__, "seed": SEED, "folds": 3}
    source["partition"] = "exclude exact cleaned validation lyrics from training"
    code = Path(__file__).read_bytes().split(b"def snapshot():")[0]
    source["preparation_sha256"] = hashlib.sha256(code).hexdigest()
    for path in [TRAIN, ROOT / "final_model.py", ROOT / "tools/lyric_cleaning.py"]:
        source[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    key = hashlib.sha256(json.dumps(source).encode()).hexdigest()[:20]
    cache = DATA / "cache" / "final_search" / key
    cache.mkdir(parents=True, exist_ok=True)
    save_json(cache / "source.json", source)
    return cache, source


def make_row(name, number, train, valid, seconds):
    row = {"name": name, "fold": number, "seconds": seconds}
    row["train_basis"] = "tree fitted on OOF margins"
    if name == "svm":
        row["train_basis"] = "in-sample SVM margins"
    for metric, score in train.items():
        row["train_" + metric] = score
    row.update(valid)
    return row


def baseline(folder, number, fold):
    genres = np.array(GENRES)
    train = measure(fold["train_y"], genres[fold["training"].argmax(axis=1)])
    valid = measure(fold["valid_y"], genres[fold["scores"].argmax(axis=1)])
    row = make_row("svm", number, train, valid, float(fold["seconds"]))
    row["inner_seconds"] = float(fold["inner_seconds"].sum())
    row["oof_macro"] = measure(fold["train_y"], genres[fold["oof"].argmax(axis=1)])["macro"]
    save_json(folder / "baseline.json", row)
    return row


def fit_tree(path, name, number, settings, train, valid, y, target, weights, deadline):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if perf_counter() >= deadline:
        raise mp.TimeoutError
    start = perf_counter()
    model = HistGradientBoostingClassifier(**settings)
    model.fit(train, y, sample_weight=weights)
    train_scores = measure(y, model.predict(train))
    guesses = model.predict(valid)
    valid_scores = measure(target, guesses)
    save_arrays(path.with_suffix(".npz"), predictions=np.asarray(guesses, dtype=str))
    row = make_row(name, number, train_scores, valid_scores, perf_counter() - start)
    row["iterations"] = int(model.n_iter_)
    save_json(path, row)
    return row


def evaluate_fold(folder, number, configs, run):
    with np.load(folder / "fold.npz") as file:
        fold = dict(file)
    rows = [baseline(folder, number, fold)]
    guesses = np.array(GENRES)[fold["scores"].argmax(axis=1)]
    save_arrays(run / f"{number}_svm.npz", predictions=guesses)
    save_arrays(run / f"{number}_labels.npz", ids=fold["valid_ids"], y=fold["valid_y"])
    y = pd.Series(fold["train_y"])
    inverse = genre_weights(y, fold["oof"])
    for subset, columns in SUBSETS.items():
        indices = [SUBSETS["eight"].index(column) for column in columns]
        train = np.column_stack([fold["oof"], fold["train_layout"][:, indices]])
        valid = np.column_stack([fold["scores"], fold["valid_layout"][:, indices]])
        jobs = []
        for name, config in configs.items():
            if config["subset"] != subset:
                continue
            weights = None
            if config["weighting"] == "inverse_f1":
                weights = inverse
            path = run / f"{number}_{name}.json"
            jobs.append((path, name, number, config["settings"],
                         train, valid, y, fold["valid_y"], weights, DEADLINE))
        rows.extend(run_fits(fit_tree, jobs))
        logging.info("Fold %d completed %s", number, subset)
    return rows


def compare(results, configs):
    metrics = ["macro", "train_macro", "seconds"] + GENRES
    table = results.groupby("name")[metrics].mean()
    table["std"] = results.groupby("name")["macro"].std()
    table["features"] = [len(configs[name]["columns"]) for name in table.index]
    table["leaves"] = [configs[name]["settings"].get("max_leaf_nodes", 0)
                       for name in table.index]
    table["models"] = 2
    table.loc["svm", "models"] = 1
    table["weighting"] = [configs[name]["weighting"] for name in table.index]
    table["weighted"] = table["weighting"] == "inverse_f1"
    table["train_basis"] = results.groupby("name")["train_basis"].first()
    table["gap"] = table["macro"].max() - table["macro"]
    close = table[table["gap"] <= MARGIN + 1e-12]
    simple = close.sort_values(ORDER)
    return table.sort_values("macro", ascending=False), simple.index[0]


def save_plots(table, chosen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for leaves, group in table.groupby("leaves"):
        ax.scatter(group["features"], group["macro"], label=f"{leaves} leaves")
    ax.axhline(table["macro"].max() - MARGIN, linestyle="--", label="Selection cutoff")
    ax.set(title="Tree search and SVM (0 leaves)", xlabel="Layout features",
           ylabel="Mean macro F1", xticks=[0, 4, 8])
    ax.legend()
    fig.savefig(OUTPUT / "overnight_grid.png", bbox_inches="tight")
    plt.close(fig)
    names = list(dict.fromkeys(["svm", chosen, table.index[0]]))
    ax = table.loc[names, GENRES].T.plot.bar(rot=0)
    ax.set(title="Outer fold averages", xlabel="Genre", ylabel="F1")
    ax.figure.savefig(OUTPUT / "overnight_genres.png", bbox_inches="tight")
    plt.close(ax.figure)


ORDER = ["models", "features", "weighted", "leaves", "gap"]


def add_settings(table, configs):
    details = []
    for name in table["name"]:
        config = configs[name]
        row = config["settings"].copy()
        row["weighting"] = config["weighting"]
        row["subset"] = config["subset"]
        row["columns"] = json.dumps(config["columns"])
        details.append(row)
    return table.assign(**pd.DataFrame(details, index=table.index))


def search(cache, source):
    configs = {"svm": {"subset": "none", "columns": [], "settings": {}, "weighting": "none"}}
    for subset, columns in SUBSETS.items():
        for weighting in ["uniform", "inverse_f1"]:
            for index, settings in enumerate(GRID):
                configs[f"{subset}_{weighting}_{index}"] = {
                    "subset": subset, "columns": columns, "settings": settings,
                    "weighting": weighting
                }
    source["final_search.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    snapshot_data = {"source": source, "margin": MARGIN, "order": ORDER, "configs": configs}
    key = hashlib.sha256(json.dumps(snapshot_data).encode()).hexdigest()[:16]
    run = cache / key
    run.mkdir(exist_ok=True)
    save_json(run / "grid.json", snapshot_data)
    save_json(OUTPUT / "overnight_grid.json", snapshot_data)
    rows = []
    for number in range(1, 4):
        rows.extend(evaluate_fold(cache / f"fold_{number}", number, configs, run))
        results = add_settings(pd.DataFrame(rows), configs)
        results.to_csv(OUTPUT / "overnight_folds.csv", index=False, encoding="utf-8")
    table, chosen = compare(results, configs)
    table = add_settings(table.reset_index(), configs).set_index("name")
    table.to_csv(OUTPUT / "overnight_comparison.csv", encoding="utf-8")
    best = configs[chosen].copy()
    best.update(name=chosen, macro=table.loc[chosen, "macro"], top=table.index[0],
                gap=table.loc[chosen, "gap"], margin=MARGIN, source=source, run=key)
    from sklearn.metrics import confusion_matrix

    predictions = []
    for number in range(1, 4):
        with np.load(run / f"{number}_labels.npz") as labels:
            frame = pd.DataFrame({"id": labels["ids"], "tag": labels["y"], "fold": number})
        for name in dict.fromkeys(["svm", chosen, table.index[0]]):
            with np.load(run / f"{number}_{name}.npz") as file:
                frame[name] = file["predictions"]
        predictions.append(frame)
    paired = pd.concat(predictions, ignore_index=True)
    paired.to_csv(OUTPUT / "overnight_predictions.csv", index=False, encoding="utf-8")
    matrix = confusion_matrix(paired["tag"], paired[chosen], labels=GENRES, normalize="true")
    confusion = pd.DataFrame(matrix, index=GENRES, columns=GENRES)
    confusion.to_csv(OUTPUT / "overnight_confusion.csv", encoding="utf-8")
    for subset in SUBSETS:
        group = table[table.index.str.startswith(subset + "_")]
        logging.info("Best %s %.6f gap %.6f", group.index[0], group.iloc[0]["macro"],
                     group.iloc[0]["gap"])
    for weighting in ["uniform", "inverse_f1"]:
        group = table[table["weighting"] == weighting]
        logging.info("Best %s %.6f gap %.6f", group.index[0], group.iloc[0]["macro"],
                     group.iloc[0]["gap"])
    logging.info("SVM %.6f cutoff %.6f", table.loc["svm", "macro"], table.iloc[0]["macro"] - MARGIN)
    save_json(OUTPUT / "overnight_best.json", best)
    logging.info("Selected %s with %.6f", chosen, best["macro"])
    save_plots(table, chosen)


def main():
    global DEADLINE
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--hours", type=float, default=7,
                        help="Wall-clock budget for fitting, in hours (default 7)")
    args = parser.parse_args()
    if not np.isfinite(args.hours) or args.hours <= 0:
        parser.error("--hours must be a positive finite number")
    DEADLINE = START + args.hours * 3600
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUTPUT / "overnight.log"),
                                  logging.StreamHandler()])
    logging.info("Fit budget %.4f hours", args.hours)
    cache, source = snapshot()
    logging.info("Cache %s", cache)
    if not args.resume and (cache / "fold_1").exists():
        parser.error("Use --resume to reuse completed fits")
    logging.info("648 tree fits, margin %.3f, ascending order %s", MARGIN, ORDER)
    for number in range(1, 4):
        if not (cache / f"fold_{number}" / "fold.npz").is_file():
            prepare_data(cache)
            break
    if not args.prepare_only:
        search(cache, source)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    except mp.TimeoutError:
        logging.warning("Fit budget reached. Completed fits saved. Restart with --resume.")
        raise SystemExit(124)
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


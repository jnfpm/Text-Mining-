"""Try specialists on the same development songs without touching the parent run."""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from classifier.classifier import DATA, CACHE
from classifier.comparison import FoldModels
from classifier.evaluation import metrics, paired_interval
from classifier.experiment_log import RESULTS, digest, read, save
from classifier.preprocessing import Features
from classifier.stack_de_svmss import GENRES, SEED

COUNTRY, RB = GENRES.index("country"), GENRES.index("rb")
RIVALS = [GENRES.index(g) for g in ("pop", "rock", "rap")]
GROUPS = {"country": [COUNTRY], "rb": [RB], "both": [COUNTRY, RB]}
WEIGHTS = [0.25, 0.5, 0.75]
FAMILIES = ["raw", "clean", "average", "weighted_raw", "weighted_clean", "weighted_average"]


class SavedFeatures(Features):
    """Only reuse finished caches. Never launch competing text fits."""

    def cached(self, stage, key, build):
        path = self.cache / (stage + "-" + joblib.hash(key) + ".joblib")
        if not path.is_file():
            raise FileNotFoundError(f"Missing original {stage} cache {path}. Finish the parent folds first.")
        return joblib.load(path, mmap_mode="r")


def get_features(run):
    settings = read(run / "run.json")["settings"]
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "lyrics", "tag"])
    ids = np.load(run / "song_ids.npy")
    train = train.iloc[pd.Index(train.id).get_indexer(ids)]
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(train).values.tobytes()).hexdigest()
    if fingerprint != settings["dataset"] or settings["sklearn"] != sklearn.__version__:
        raise ValueError("Parent training data or sklearn version changed")
    cache = CACHE / digest([fingerprint, sklearn.__version__, np.__version__])
    return SavedFeatures(train.lyrics.fillna("").to_numpy(dtype=object),
                         pd.Index(GENRES).get_indexer(train.tag), cache)


def specialists(models):
    # Train on inner OOF margins. Outer validation labels play no role.
    validation = {}
    for family, views in [("raw", ["A", "B"]), ("clean", ["R", "C"])]:
        layout = models.features.layout
        x = np.column_stack([*(models.out_of_fold(v) for v in views), layout[models.train]])
        z = np.column_stack([*(models.text(v)[0] for v in views), layout[models.valid]])
        genre_f1 = f1_score(models.y, x[:, :len(GENRES)].argmax(1), average=None,
                            labels=np.arange(len(GENRES)), zero_division=0)
        weights = 1 / np.maximum(genre_f1[models.y], 0.1)
        for target in (COUNTRY, RB):
            for other in RIVALS:
                rows = np.isin(models.y, [target, other])
                binary = (models.y[rows] == target).astype(int)
                clf = HistGradientBoostingClassifier(max_leaf_nodes=7, learning_rate=0.08,
                                                     l2_regularization=5, max_iter=80,
                                                     early_stopping=False, random_state=SEED)
                clf.fit(x[rows], binary)
                validation[family, target, other] = clf.predict_proba(z)[:, 1]
                clf.fit(x[rows], binary, sample_weight=weights[rows])
                validation["weighted_" + family, target, other] = clf.predict_proba(z)[:, 1]
    return validation


def combine(base, experts, targets, method, weight=0.5):
    """Vote only within the original top pair and keep its total mass fixed."""
    p = base.copy()
    prefix = "weighted_" if method.startswith("weighted_") else ""
    method = method.removeprefix(prefix)
    top = np.argsort(-base, axis=1, kind="stable")[:, :2]
    for target in targets:
        for other in RIVALS:
            rows = (top == target).any(1) & (top == other).any(1)
            if not rows.any():
                continue
            total = base[rows, target] + base[rows, other]
            share = base[rows, target] / total
            a = experts[prefix + "raw", target, other][rows]
            b = experts[prefix + "clean", target, other][rows]
            if method == "majority":
                votes = (top[rows, 0] == target).astype(int) + (a > 0.5) + (b > 0.5)
                # Hard voting produces labels. Swap the pair's order if the majority disagrees.
                switch = (votes >= 2) != (top[rows, 0] == target)
                p[rows, target] = np.where(switch, base[rows, other], base[rows, target])
                p[rows, other] = np.where(switch, base[rows, target], base[rows, other])
            else:
                expert = {"raw": a, "clean": b, "average": (a + b) / 2}[method]
                new_share = (1 - weight) * share + weight * expert
                p[rows, target] = total * new_share
                p[rows, other] = total * (1 - new_share)
    return p


def variants(p, experts):
    yield "original", p
    for group, targets in GROUPS.items():
        yield group + "_majority", combine(p, experts, targets, "majority")
        yield group + "_weighted_majority", combine(p, experts, targets, "weighted_majority")
        for family in FAMILIES:
            for w in WEIGHTS:
                yield f"{group}_{family}_{w}", combine(p, experts, targets, family, w)


def compare(run, parents, only=None):
    features = get_features(run)
    y = features.labels
    splits = np.load(run / "splits.npz")
    output = Path(__file__).parent / "results" / (run.name + "_" + datetime.now().strftime("%H%M%S_%f"))
    output.mkdir(parents=True)
    shutil.copyfile(__file__, output / "source.py")
    save(output / "settings.json", dict(parent=run.name, models=parents, genres=GENRES,
                                        rivals=RIVALS, weights=WEIGHTS, seed=SEED, only=only))
    print("Output", output, flush=True)
    records, predictions, order = [], {}, []
    for i in range(1, 6):
        train, valid = splits[f"train{i}"], splits[f"valid{i}"]
        order.extend(valid)
        models = FoldModels(features, train, valid)
        experts = specialists(models)
        np.savez(output / f"experts_{i}.npz", **{f"{v}_{t}_{r}": p for (v,t,r), p in experts.items()})
        for name in parents:
            path = next(run.glob(f"fold{i}_{name}_*.npy"))
            base = np.load(path)
            for variant, p in variants(base, experts):
                if only and variant not in ("original", only):
                    continue
                pred = p.argmax(1)
                values = metrics(y[valid], p, base.argmax(1))
                row = {k: v for k, v in values.items() if not isinstance(v, (list, dict))}
                records.append(dict(name=name, variant=variant, fold=i, **row))
                predictions.setdefault(name + "_" + variant, []).append(pred)
        pd.DataFrame(records).to_csv(output / "folds.csv", index=False)
        print("Fold", i, flush=True)

    table = pd.DataFrame(records)
    scores = table.groupby(["name", "variant"])[["macro_f1", "country_f1", "rb_f1",
             "country_precision", "country_recall", "rb_precision", "rb_recall"]].mean()
    totals = table.groupby(["name", "variant"])[["corrected", "lost"]].sum()
    scores = scores.join(totals)
    labels = {key: np.concatenate(chunks) for key, chunks in predictions.items()}
    np.savez_compressed(output / "predictions.npz", rows=order, **labels)
    for name in parents:
        paired = table[table.name == name].pivot(index="variant", columns="fold", values="macro_f1")
        changes = paired.subtract(paired.loc["original"], axis=1)
        for variant in paired.index:
            scores.loc[(name, variant), "delta"] = changes.loc[variant].mean()
            scores.loc[(name, variant), "wins"] = (changes.loc[variant] > 0).sum()
        best = scores.loc[name].drop("original").macro_f1.idxmax()
        base = labels[name + "_original"]
        pred = labels[name + "_" + best]
        interval = paired_interval(y[order], base, pred)
        report = metrics(y[order], np.eye(len(GENRES))[pred], base)
        save(output / (name + "_best.json"), dict(variant=best, exploratory_delta95=interval,
                                                   pooled=report))
        print(name, best, interval, flush=True)
    scores.sort_values("macro_f1", ascending=False).to_csv(output / "comparison.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Completed comparison run ID")
    parser.add_argument("--models", nargs="+", default=["M04", "M08", "M12", "M13"])
    parser.add_argument("--only", help="Evaluate just one predefined voting rule")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        compare(RESULTS / "experiments" / args.run, args.models, args.only)

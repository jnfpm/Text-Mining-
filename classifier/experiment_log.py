"""A separate run directory per dataset, settings and source snapshot."""

import json
import subprocess
import traceback
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import stack_de_svmss as models
from .evaluation import metrics

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def now():
    return datetime.now().isoformat(timespec="seconds")


def save(path, item):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(item, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(item):
    return sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:16]


class ExperimentLog:
    def __init__(self, settings, resume):
        source = {p.name: p.read_text(encoding="utf8") for p in sorted(HERE.glob("*.py"))
                  if not p.name.startswith("test_")}
        source["tools/lyric_cleaning.py"] = (HERE.parent / "tools/lyric_cleaning.py").read_text(encoding="utf8")
        settings["source"] = digest(source)
        settings["models"] = {name: getattr(models, name) for name in
                              ("VIEWS", "SVM", "NB", "TREES", "STRIP_HEADERS", "STACKS",
                               "SINGLES", "STACK_VIEWS", "VOTES", "SVM_OVERRIDES", "TREE_OVERRIDES", "DEDUPLICATE", "TEXT_GRID", "TREE_GRID", "SIZES")}
        key = digest(settings)
        root = RESULTS / "experiments"
        previous = sorted(root.glob("*_" + key))
        if resume and not previous:
            raise ValueError("No matching run. Use the same sample, group and source, or start a new run.")
        self.run = previous[-1] if resume else root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f_") + key)
        self.run.mkdir(parents=True, exist_ok=True)
        if not resume:
            try:
                revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                                   text=True, stderr=subprocess.DEVNULL).strip()
            except (OSError, subprocess.SubprocessError):
                revision = "unavailable"
            save(self.run / "run.json", dict(start=now(), revision=revision, settings=settings))
            save(self.run / "source.json", source)
        self.rows = []
        self.pending = None
        self.event("started", settings["note"])
        save(self.run / "status.json", dict(status="running", time=now()))
        print("Run", self.run, flush=True)

    def event(self, status, message):
        with (self.run / "events.jsonl").open("a", encoding="utf8") as file:
            print(json.dumps(dict(time=now(), status=status, message=message)), file=file)

    def record(self, stage, spec, predict, y, base, times):
        name, method, members, weights = spec
        code = stage + "_" + name + "_" + digest(spec)
        path = self.run / (code + ".json")
        predictions = path.with_suffix(".npy")
        if path.exists() and predictions.exists() and read(path)["status"] == "done":
            self.rows.append(read(path))
            return np.load(predictions)
        if path.exists():
            self.event("retry", read(path))
        start = perf_counter()
        offset = len(times)
        row = dict(id=code, stage=stage, name=name, method=method, members=members,
                   weights=weights, started=now(), status="running")
        self.pending = path, row
        save(path, row)
        self.event("running", code)
        p = predict()
        if p.shape != (len(y), len(models.GENRES)) or not np.isfinite(p).all():
            raise ValueError("Invalid prediction shape or non-finite score")
        if not np.allclose(p.sum(1), 1, atol=1e-5) or p.min() < 0:
            raise ValueError("Expected normalized probabilities or vote shares")
        np.save(predictions, p)
        if base is None:
            base = p
        row.update(metrics(y, p, base.argmax(1)))
        row["timings"] = times[offset:]
        for operation in ["fit", "predict"]:
            row[operation + "_seconds"] = sum(
                t["seconds"] for t in row["timings"] if t["stage"].startswith(operation))
        row.update(status="done", finished=now(), seconds=perf_counter() - start)
        save(path, row)
        self.rows.append(row)
        self.pending = None
        self.event("done", code)
        if method != "hard" and not weights:
            print(stage, name, round(row["macro_f1"], 5), flush=True)
        return p

    def finish(self, status):
        error = traceback.format_exc() if status != "done" else ""
        if self.pending:
            path, row = self.pending
            row.update(status=status, error=error, finished=now())
            save(path, row)
        self.event(status, error)
        save(self.run / "status.json", dict(status=status, time=now(), error=error))
        metadata = read(self.run / "run.json")["settings"]
        table = pd.DataFrame(self.rows)
        if len(table):
            reference = "M00" if "M00" in table.name.values else "E01"
            base = table[table.name == reference].set_index("stage").macro_f1
            table["delta"] = table.macro_f1 - table.stage.map(base)
            table["run"] = self.run.name
            table["sample"] = metadata["sample"]
            table.drop(columns=["timings", "confusion", "normalized", "one_vs_rest", "report"]).sort_values(
                ["stage", "macro_f1"], ascending=[True, False]).to_csv(
                    self.run / "scores.csv", index=False)
        files = sorted((RESULTS / "experiments").glob("*/scores.csv"))
        if files:
            pd.concat([pd.read_csv(f) for f in files], ignore_index=True).to_csv(
                RESULTS / "experiments.csv", index=False)
        with (RESULTS / "CHANGELOG.md").open("a", encoding="utf8") as file:
            print(f"- {now()} | {self.run.name} | {status} | {metadata['note']} | "
                  f"{len(table)} comparisons", file=file)

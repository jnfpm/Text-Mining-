"""Plots and a short defense report, generated from the same saved scores."""

import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.model_selection import LearningCurveDisplay

from .stack_de_svmss import GENRES, MODELS


def heatmap(ax, values, names, title, raw=False):
    limit = max(1, values.max()) if raw else 1
    ax.imshow(values, cmap="Blues", vmin=0, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, str(int(value)) if raw else f"{value:.1%}", ha="center",
                va="center", color="white" if value > limit * 0.55 else "#123047", fontsize=9)
    ax.set(xticks=range(len(GENRES)), yticks=range(len(names)), xticklabels=GENRES,
           yticklabels=names, title=title)


def plot_results(rows, folder):
    folder.mkdir(exist_ok=True, parents=True)
    selected = [r for r in rows if r["stage"] in ("oof", "holdout")]
    legacy = [r for r in rows if r["stage"] == "dev"]
    if legacy:
        selected.extend([legacy[0], max(legacy, key=lambda r: r["macro_f1"])])
    for row in selected:
        fig = Figure(figsize=(11, 5), layout="constrained")
        for ax, key in zip(fig.subplots(1, 2), ["confusion", "normalized"]):
            raw = key == "confusion"
            heatmap(ax, np.array(row[key]), GENRES, "Songs" if raw else "Within true genre", raw)
            ax.set(xlabel="Predicted genre", ylabel="True genre")
        name = MODELS.get(row["name"], row["name"])
        fig.suptitle(f"{row['stage'].upper()}    /    {name}    /    Macro F1 {row['macro_f1']:.4f}")
        fig.savefig(folder / (row["id"] + ".png"), dpi=120)


def dashboard(log, summary, y, folder):
    rows = pd.DataFrame(log.rows)
    folds = rows[rows.stage.str.startswith("fold")].pivot(index="name", columns="stage", values="macro_f1")
    pooled = rows[rows.stage == "oof"].set_index("name").loc[summary.index]
    names = [f"{i}   {MODELS[i]}" for i in summary.index]
    fig = Figure(figsize=(14, max(9, len(summary) * 0.88)), layout="constrained")
    (cv, genre), (speed, balance) = fig.subplots(2, 2)
    for i, name in enumerate(summary.index):
        cv.scatter(folds.loc[name], np.full(5, i), color="#569baf", alpha=0.6)
        cv.errorbar(summary.loc[name, "macro_f1"], i, xerr=summary.loc[name, "fold_sd"],
                    color="#142e49", marker="D", markersize=4, capsize=4)
    cv.set(yticks=range(len(names)), yticklabels=names, title="Five folds and mean ± SD", xlabel="Macro F1")
    cv.invert_yaxis()
    heatmap(genre, pooled[[g + "_f1" for g in GENRES]].to_numpy(dtype=float), summary.index,
            "Out-of-fold F1 by genre")
    bars = speed.barh(summary.index, summary.fit_seconds, color="#097b79")
    speed.bar_label(bars, fmt="%.3f", padding=4)
    speed.invert_yaxis()
    speed.set(xlabel="Mean seconds per fold", title="Classifier fit cost including inner models")
    speed.margins(x=0.16)
    bars = balance.bar(GENRES, np.bincount(y), color="#38728e")
    balance.bar_label(bars)
    balance.margins(y=0.18)
    balance.set(title="Development songs", ylabel="Count")
    fig.suptitle(f"Lyrics-only genre comparison   /   {len(y):,} development songs", fontsize=16)
    fig.savefig(folder / "comparison.png", dpi=130)

    diff = folds.subtract(folds.loc["M04"], axis=1).loc[summary.index].drop(["M00", "M04"])
    fig = Figure(figsize=(9, max(4.7, len(summary)*0.43)), layout="constrained")
    ax = fig.subplots()
    limit = max(0.001, abs(diff.to_numpy()).max())
    ax.imshow(diff, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(diff.to_numpy()):
        ax.text(j, i, f"{value:+.4f}", ha="center", va="center",
                color="white" if abs(value) > 0.6 * limit else "#142e49")
    ax.set(xticks=range(5), xticklabels=diff.columns, yticks=range(len(diff)),
           yticklabels=[MODELS[m] for m in diff.index],
           title="Macro F1 change against the raw character stack   /   Blue indicates improvement")
    fig.savefig(folder / "paired_folds.png", dpi=130)


def learning_plot(table, folder):
    groups = list(table.groupby("name"))
    fig = Figure(figsize=(6 * len(groups), 4.5), layout="constrained")
    for ax, (name, data) in zip(fig.subplots(1, len(groups), squeeze=False)[0], groups):
        def matrix(column):
            return data.pivot(index="fraction", columns="fold", values=column).to_numpy()
        display = LearningCurveDisplay(train_sizes=matrix("songs").mean(axis=1),
                                       train_scores=matrix("train"), test_scores=matrix("validation"),
                                       score_name="Macro F1")
        display.plot(ax=ax, std_display_style="fill_between")
        ax.legend(ax.lines[:2], ["Training", "Fold validation"])
        ax.set(title=MODELS[name], ylim=(0, 1.03), xlabel="Mean training songs per fold")
    fig.savefig(folder / "learning_curves.png", dpi=130)


def grid_plot(table, title, folder):
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    for part in ["train", "test"]:
        ax.errorbar(np.arange(len(table)), table["mean_" + part + "_f1_macro"],
                    yerr=table["std_" + part + "_f1_macro"], marker="o", capsize=4, linestyle="none",
                    label="Training" if part == "train" else "Validation")
    titles = {"M03_svm": "Raw character SVM", "M08_svm": "SVM after removing repeated lines",
              "M04_trees": "Raw character stack", "M06_vote": "Character and word stack vote"}
    ax.set(title=titles.get(title, title), ylabel="Macro F1 ± fold SD",
           xticks=np.arange(len(table)), xticklabels=table.setting)
    ax.tick_params(axis="x", labelrotation=25)
    ax.legend()
    fig.savefig(folder / (title + ".png"), dpi=120)


def report(log, summary, sample, n, hold_size):
    winner = summary.index[0]
    diagnostics = []
    for row in log.rows:
        if row["stage"] not in ("oof", "holdout"):
            continue
        for g, matrix in zip(GENRES, row["one_vs_rest"]):
            (tn, fp), (fn, tp) = matrix
            diagnostics.append(dict(stage=row["stage"], version=row["name"], genre=g,
                                    **row["report"][g], TN=tn, FP=fp, FN=fn, TP=tp))
    pd.DataFrame(diagnostics).to_csv(log.run / "genre_report.csv", index=False)
    lines = ["# Lyrics genre comparison", "",
             "**Sample run for testing only.**" if sample else "Full labelled dataset.",
             f"Development includes {n:,} songs. We reserved {hold_size:,} for evaluation after duplicate filtering.",
             "", "## Method", "",
             "Each song has one genre. Macro F1 gives each genre equal weight. "
             "Every version used the same five shuffled stratified folds. "
             "TF-IDF was fitted on each training partition. Stacks used three inner folds. "
             "Precision, recall, accuracy and computation time describe trade-offs.",
             "", "| Version | Mean F1 | Fold SD | Precision | Recall | Accuracy | Fit s | Predict s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in summary.iterrows():
        lines.append(f"| {name} {row.model} | {row.macro_f1:.4f} | {row.fold_sd:.4f} | "
                     f"{row.macro_precision:.4f} | {row.macro_recall:.4f} | {row.accuracy:.4f} | "
                     f"{row.fit_seconds:.3f} | {row.predict_seconds:.3f} |")
    folds = pd.read_csv(log.run / "fold_f1.csv", index_col=0)
    lines += ["", "## Same-song comparisons", "",
              "Each column scores the same validation songs for every model. The change is relative to M04.",
              "", "| Version | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean change | Folds won |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in summary.iterrows():
        values = " | ".join(f"{v:.4f}" for v in folds[name])
        lines.append(f"| {name} | {values} | {result.delta_vs_M04:+.4f} | {result.folds_won_vs_M04}/5 |")
    lines += ["", f"**{winner}** had the highest mean fold macro F1. "
              "The matrices pool out-of-fold predictions, so their F1 can differ from the fold mean.",
              "Fit times include inner fits and exclude text extraction. Reused fits retain their original timings.",
              "", "## Error analysis", ""]
    row = next(r for r in log.rows if r["name"] == winner and r["stage"] == "oof")
    lines += ["| Genre | Precision | Recall | F1 | Songs |", "|---|---:|---:|---:|---:|"]
    for g in GENRES:
        scores = row["report"][g]
        lines.append(f"| {g} | {scores['precision']:.3f} | {scores['recall']:.3f} | "
                     f"{scores['f1-score']:.3f} | {int(scores['support'])} |")
    lines += ["", "[All genre reports and one-versus-rest counts](genre_report.csv)", "",
              f"![Out-of-fold errors](../../figures/{log.run.name}/{row['id']}.png)", ""]
    for g in ["country", "rb"]:
        other = row[g + "_confused_with"]
        lines.append(f"- {g} received F1 {row[g + '_f1']:.4f} across {int(row[g + '_support'])} songs. "
                     + (f"The most common error was {other}." if other else "All were recognized."))
    lines += ["", f"![Paired fold differences](../../figures/{log.run.name}/paired_folds.png)"]
    for row in log.rows:
        if row["stage"] == "holdout":
            lines += ["", f"Final holdout macro F1 for {winner} was {row['macro_f1']:.4f}."]
    lines += ["", "## Limitations", "",
              "Fold SD describes variation. Folds share training songs. Selection can inflate the winning CV score. "
              "Artists may overlap across splits and previous experiments used this dataset. "
              "Local scores do not predict the Kaggle score exactly.",
              "", f"![Model comparison](../../figures/{log.run.name}/comparison.png)"]
    lines += ["", "## Text benchmark", "",
              "[Fold dimensions and timings](text_benchmark.csv) · [Top features by genre](top_features.csv)",
              "", "Top features use each linear SVM coefficient times mean training TF-IDF. "
              "They describe the text stage only. The count time is a shared one-time cost per view.",
              "", "![Benchmark](benchmark.png)"]
    if (log.run / "learning_curves.csv").exists():
        lines += ["", "## Learning curves", "",
                  "Bands show one standard deviation across folds. Training scores come from "
                  "the fitted models and validation scores come from the same held-out fold at each size.",
                  "", f"![Learning curves](../../figures/{log.run.name}/learning_curves.png)"]
    (log.run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def benchmark(features, summary, log):
    """Compare fit and prediction cost, plus training-only average feature effects."""
    records = [json.loads(p.read_text()) for p in sorted(log.run.glob("benchmark_*.json"))]
    table = pd.DataFrame(records)
    table.drop(columns="terms", errors="ignore").to_csv(log.run / "text_benchmark.csv", index=False)
    top = []
    for view, rows in table.groupby("view"):
        print(view, "mean features", int(rows.features.mean()), "folds", len(rows), flush=True)
        words = json.loads(features.vocabulary(view).read_text(encoding="utf8"))
        for row in rows.itertuples():
            if not isinstance(getattr(row, "terms", None), list):
                continue
            for genre, indices in zip(GENRES, row.terms):
                for rank, idx in enumerate(indices, 1):
                    top.append(dict(view=view, fold=row.fold, genre=genre, rank=rank,
                                    term=json.dumps(words[idx], ensure_ascii=False)))
        del words
    pd.DataFrame(top).to_csv(log.run / "top_features.csv", index=False)
    print(summary[["macro_f1", "accuracy", "fit_seconds", "predict_seconds"]].round(5), flush=True)
    fig = Figure(figsize=(13, 5), layout="constrained")
    data = summary.drop("M00")
    for ax, cost in zip(fig.subplots(1, 2), ["fit_seconds", "predict_seconds"]):
        for i, (name, row) in enumerate(data.iterrows()):
            ax.scatter(row[cost], row.macro_f1, color=f"C{i % 10}", marker="o" if i < 10 else "^",
                       s=60, label=name)
        ax.set(xlabel=cost.replace("_", " ").capitalize() + " per fold", ylabel="Mean macro F1")
        ax.grid(alpha=0.15)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.suptitle("Score and computation time   /   Five-fold means")
    fig.savefig(log.run / "benchmark.png", dpi=125)

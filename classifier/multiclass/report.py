"""Summarize paired validation results for the three classifier stages."""

import pandas as pd
from matplotlib.figure import Figure


def write_report(summary, oof, run):
    table = pd.read_csv(run / "fold_f1.csv")
    folds = [f"fold{i}" for i in range(1, 6)]
    fig = Figure(figsize=(12, 4), layout="constrained")
    axes = fig.subplots(1, 3)
    lines = ["# Multiclass comparison", "",
             "The same five development folds use the original M13 song IDs. "
             "Only the word SVM changes. The vote keeps 70% M08 and 30% word stack. "
             "The original word SVM already uses one-vs-rest. The explicit wrapper "
             "recalculates balanced class weights on each binary target.", "",
             "Each delta compares a strategy with the native model at the same stage. "
             "The mean and SD describe five fold scores. The paired 95% bootstrap interval "
             "uses pooled out-of-fold predictions, conditional on these fits. "
             "It does not account for model selection. No holdout or Kaggle labels are used.", "",
             "| Stage | Strategy | Mean macro F1 | SD | Delta | Wins | Pooled delta interval |",
             "|---|---|---:|---:|---:|---:|---:|"]
    bounds = {r["name"]: r["paired_interval"] for r in oof}
    for ax, level, title in zip(axes, ["word", "stack", "vote"], ["Word SVM", "Word stack", "70/30 vote"]):
        ax.set(title=title, xlabel="Validation fold", ylabel="Macro F1")
        for name in ["native", "OvR", "OvO", "ECOC"]:
            row = summary.loc[(level, name), :]
            low, high = bounds[level + "_" + name]
            lines.append(f"| {level} | {name} | {row.macro_f1:.5f} | {row.sd:.5f} | "
                         f"{row.delta:+.5f} | {int(row.wins)}/5 | [{low:+.5f}, {high:+.5f}] |")
            values = table[(table.level == level) & (table.strategy == name)][folds].iloc[0]
            ax.plot(range(1, 6), values, marker="o", label=name)
        ax.set_xticks(range(1, 6))
        ax.legend(fontsize=8)
    fig.savefig(run / "figures" / "folds.png", dpi=140)
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")

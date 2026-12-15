# Lyrics - compare the frozen predictions on the same held-out songs

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tools.song_structure import clean_roles

TEAL = "#057D78"
ORANGE = "#C15225"
INK = "#18384A"
COLORS = [TEAL, ORANGE, "#7861A6", "#B17A19", "#3773B0", "#BB497E"]


def save_figure(figure, path):
    """Use a common layout for all the figures in the report."""
    figure.set_facecolor("white")
    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9, colors=INK)
        axis.title.set_color(INK)
    figure.tight_layout(pad=1.6)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def matrix(axis, values, names, title):
    """Draw a labelled count matrix with text that stays legible on dark cells."""
    axis.imshow(values, cmap="GnBu")
    axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
    axis.set_yticks(range(len(names)), names)
    axis.set_title(title)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            color = "white" if value > values.max() * 0.6 else INK
            axis.text(j, i, f"{value:,}", ha="center", va="center", color=color)


def plot_training(root, train, classes):
    """Show training support and the consequences of single-label annotation."""
    counts = train.tag.value_counts().reindex(classes).to_numpy()
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    bars = axes[0].barh(classes, counts, color=TEAL)
    axes[0].bar_label(bars, padding=4)
    axes[0].set_xlim(0, counts.max() * 1.24)
    axes[0].set_title("Songs per genre")
    axes[0].set_xlabel("Training songs")
    matrix(axes[1], np.diag(counts), classes, "Co-occurrence with one label per song")
    save_figure(figure, root / "training.png")


def plot_coverage(root, holdout, coverage):
    """Report actual discarded tokens, including whole passages lost to chunk limits."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    lengths = holdout.lyrics.str.split().str.len()
    axes[0].hist(lengths, bins=50, color=TEAL)
    axes[0].set_title("Held-out lyrics")
    axes[0].set_xlabel("Words per song")
    axes[0].set_ylabel("Songs")
    for name, records in coverage.items():
        rate = 100 * records[:, 1].mean()
        bar = axes[1].barh([name], [rate], color=ORANGE)
        axes[1].bar_label(bar, fmt="%.1f%%", padding=4)
    axes[1].set_xlim(0, 115)
    axes[1].set_title("Songs truncated at each fitted limit")
    axes[1].set_xlabel("Share of held-out songs (%)")
    save_figure(figure, root / "lengths.png")


def plot_errors(root, name, metrics, reference):
    """Compare omissions and extra assignments against a common reference."""
    names = list(metrics["per_genre"])
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, key in zip(axes, ["missed", "extra"]):
        positions = np.arange(len(names))
        labels = []
        for label in names:
            count = metrics["per_genre"][label]["support"]
            labels.append(f"{label}  (n={count})")
        for i, (model, scores) in enumerate(reference.items()):
            values = [scores["per_genre"][label][key] for label in names]
            bars = axis.barh(positions + i * 0.35, values, 0.33, color=COLORS[i], label=model)
            axis.bar_label(bars, padding=2, fontsize=8)
        axis.set_yticks(positions + 0.15, labels)
        axis.set_title("Missed labels" if key == "missed" else "Extra labels")
        axis.set_xlabel("Held-out songs")
        axis.margins(x=0.2)
        axis.legend(frameon=False)
    save_figure(figure, root / f"errors_{name}.png")
    figure, axis = plt.subplots(figsize=(6, 5))
    matrix(axis, np.array(metrics["confusion"]), names, name)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Annotation")
    save_figure(figure, root / f"confusion_{name}.png")


def plot_cases(root, holdout, predictions):
    """Find a shared failure and disagreements and show the actual predictions."""
    truth = holdout.tag.to_numpy()
    errors = np.array(list(predictions.values())) != truth
    difficulty = errors.sum(0)
    rows = [int(difficulty.argmax())]
    for row in np.argsort(abs(difficulty - len(predictions) / 2)):
        if row not in rows:
            rows.append(int(row))
        if len(rows) == 3:
            break
    figure, axes = plt.subplots(1, 3, figsize=(14, 4 + len(predictions) * 0.36))
    for axis, row in zip(axes, rows):
        song = holdout.iloc[row]
        excerpt = " ".join(clean_roles(song.lyrics).split())[:115].replace("$", "")
        axis.set_axis_off()
        axis.text(0, 1, f"Song {song.id}    /    {song.tag}", color=INK, weight="bold")
        axis.text(0, 0.93, textwrap.fill(excerpt, 42), va="top", fontsize=9)
        for i, (name, labels) in enumerate(predictions.items()):
            height = 0.69 - 0.67 * i / len(predictions)
            message = f"Correct   {labels[row]}"
            color = TEAL
            if labels[row] != song.tag:
                message = f"Missed {song.tag}   +{labels[row]}"
                color = ORANGE
            axis.text(0, height, name, color=INK, fontsize=9)
            axis.text(0.43, height, message, color=color, fontsize=9)
    save_figure(figure, root / "cases.png")


def plot_results(root, holdout, predictions, reports, lock):
    """Compare per-label F1, counts and disagreements across all finalists."""
    names = list(predictions)
    classes = lock["classes"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 3 + 0.45 * len(names)))
    data = []
    for name in names:
        data.append([reports[name]["f1_per_genre"][label] for label in classes])
    axes[0].imshow(data, cmap="GnBu", vmin=0, vmax=1, aspect="auto")
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_xticks(range(len(classes)), classes)
    axes[0].set_title("Held-out F1 by genre")
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            color = "white" if value > 0.65 else INK
            axes[0].text(j, i, f"{value:.2f}", ha="center", color=color)
    validation = [lock["candidates"][name]["score"] for name in names]
    test = [reports[name]["f1_macro"] for name in names]
    positions = np.arange(len(names))
    axes[1].barh(positions, validation, 0.35, color=TEAL, label="Validation")
    bars = axes[1].barh(positions + 0.35, test, 0.35, color=ORANGE, label="Holdout")
    axes[1].bar_label(bars, fmt="%.3f", padding=2)
    axes[1].set_xlim(0, 1.12)
    axes[1].set_yticks(positions, names)
    axes[1].invert_yaxis()
    axes[1].set_title("Macro F1")
    axes[1].legend(frameon=False)
    save_figure(figure, root / "comparison.png")

    figure, axis = plt.subplots(figsize=(8, 4))
    for name, predicted in predictions.items():
        # A wrong tag still has the right count in a single-label task.
        difference = (predicted != "").astype(int) - holdout.tag.notna().astype(int)
        axis.plot([-1, 0, 1], [sum(difference == i) for i in (-1, 0, 1)], label=name)
    axis.set_title("All models assign exactly one genre per song")
    axis.set_xticks([-1, 0, 1])
    axis.set_xlabel("Predicted count minus annotated count")
    axis.set_ylabel("Songs")
    axis.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, fontsize=8)
    save_figure(figure, root / "label_counts.png")
    plot_cases(root, holdout, predictions)
    for name in names:
        reference = {name: reports[name]}
        if name != "roberta" and "roberta" in names:
            reference["roberta"] = reports["roberta"]
        elif len(names) > 1:
            others = [other for other in names if other != name and other in lock["families"]]
            if others:
                other = max(others, key=lambda key: lock["candidates"][key]["score"])
                reference[other] = reports[other]
        plot_errors(root, name, reports[name], reference)

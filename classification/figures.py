# Figures - model comparison, errors, confusion matrix and explainable AI plots

import math
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from umap import UMAP

from classification.classification_model import apply_bias, genre_numbers, predict_candidate
from classification.config import GENRES, SPLIT_SEED
from tools.lyric_cleaning import deduplicate_lines, remove_punctuation
from tools.song_structure import edit_words

# Pink palette: a dark and a light pink for pairs, six pinks for the genres
DARK_PINK = "#AD1457"
LIGHT_PINK = "#F48FB1"
INK = "#4A1030"            # dark plum for titles and labels
COLORS = ["#880E4F", "#D81B60", "#F06292", "#4A1030", "#C2185B", "#F8A5C2"]
SEQUENTIAL_PINKS = "RdPu"   # light to dark pink, for counts and scores
SIGNED_PINKS = "PiYG"       # pink for negative, green for positive effects
EDITS = ["explicit", "deduplicate", "slang", "places", "shuffle_lines", "shuffle_words",
         "punctuation", "headers", "romance", "substitute", "shorten"]


def finish_figure(figure, path):
    """Give every figure the same look, save it and show it in the notebook."""
    figure.set_facecolor("white")
    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9, colors=INK)
        axis.title.set_color(INK)
    figure.tight_layout(pad=1.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


def draw_count_matrix(axis, values, title):
    """Draw a confusion matrix with the count written in every cell."""
    axis.imshow(values, cmap=SEQUENTIAL_PINKS)
    axis.set_xticks(range(len(GENRES)), GENRES, rotation=35, ha="right")
    axis.set_yticks(range(len(GENRES)), GENRES)
    axis.set_title(title)
    for row in range(len(values)):
        for column in range(len(values)):
            value = values[row][column]
            color = INK
            if value > values.max() * 0.6:
                color = "white"
            axis.text(column, row, f"{value:,}", ha="center", va="center", color=color)


# --- Data and model comparison ---

def plot_genre_counts(frame, path):
    """Songs per genre in each part of the split: the classes are very unbalanced."""
    counts = pd.crosstab(frame["tag"], frame["split"]).reindex(GENRES)
    figure, axis = plt.subplots(figsize=(9, 4))
    positions = np.arange(len(GENRES))
    width = 0.8 / len(counts.columns)
    for i, split in enumerate(counts.columns):
        bars = axis.barh(positions + i * width, counts[split], width, color=COLORS[i], label=split)
        axis.bar_label(bars, padding=2, fontsize=7)
    axis.set_yticks(positions + width, GENRES)
    axis.set_xlabel("Songs")
    axis.set_title("Songs per genre in each split")
    axis.legend(frameon=False)
    finish_figure(figure, path)


def plot_comparison(results, path):
    """Held-out F1 of every genre and macro F1 on validation and holdout, one row per model."""
    names = list(results)
    figure, axes = plt.subplots(1, 2, figsize=(13, 3 + 0.45 * len(names)))

    scores = []
    for name in names:
        row = []
        for genre in GENRES:
            row.append(results[name]["holdout"]["per_genre"][genre]["f1"])
        scores.append(row)
    axes[0].imshow(scores, cmap=SEQUENTIAL_PINKS, vmin=0, vmax=1, aspect="auto")
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_xticks(range(len(GENRES)), GENRES)
    axes[0].set_title("Held-out F1 by genre")
    for row in range(len(names)):
        for column in range(len(GENRES)):
            value = scores[row][column]
            color = INK
            if value > 0.65:
                color = "white"
            axes[0].text(column, row, f"{value:.2f}", ha="center", color=color)

    validation = []
    holdout = []
    for name in names:
        validation.append(results[name]["validation_f1_macro"])
        holdout.append(results[name]["holdout"]["f1_macro"])
    positions = np.arange(len(names))
    axes[1].barh(positions, validation, 0.35, color=DARK_PINK, label="Validation")
    bars = axes[1].barh(positions + 0.35, holdout, 0.35, color=LIGHT_PINK, label="Holdout")
    axes[1].bar_label(bars, fmt="%.3f", padding=2)
    axes[1].set_xlim(0, 1.12)
    axes[1].set_yticks(positions, names)
    axes[1].invert_yaxis()
    axes[1].set_title("Macro F1")
    axes[1].legend(frameon=False)
    finish_figure(figure, path)


def plot_errors(results, path):
    """Missed songs (false negatives) and extra songs (false positives) of each genre."""
    names = list(results)
    first = results[names[0]]["holdout"]["per_genre"]
    labels = []
    for genre in GENRES:
        labels.append(f"{genre}  (n={first[genre]['support']})")

    width = 0.8 / len(names)
    positions = np.arange(len(GENRES))
    figure, axes = plt.subplots(1, 2, figsize=(12, 3 + 0.5 * len(GENRES)))
    for axis, key in zip(axes, ["missed", "extra"]):
        for i, name in enumerate(names):
            values = []
            for genre in GENRES:
                values.append(results[name]["holdout"]["per_genre"][genre][key])
            bars = axis.barh(positions + i * width, values, width * 0.95, color=COLORS[i], label=name)
            axis.bar_label(bars, padding=2, fontsize=8)
        axis.set_yticks(positions + (len(names) - 1) * width / 2, labels)
        axis.set_title("Missed labels" if key == "missed" else "Extra labels")
        axis.set_xlabel("Held-out songs")
        axis.margins(x=0.2)
        axis.legend(frameon=False)
    finish_figure(figure, path)


def plot_confusion(report, title, path):
    """Confusion matrix: rows are the real genres, columns the predicted genres."""
    figure, axis = plt.subplots(figsize=(6, 5))
    draw_count_matrix(axis, np.array(report["confusion"]), title)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Annotation")
    finish_figure(figure, path)


def plot_search_history(table, path):
    """Validation macro F1 of every Optuna trial and the best score so far."""
    finished = table[table["validation_f1_macro"].notna()]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.scatter(finished["number"], finished["validation_f1_macro"], color=DARK_PINK, label="Trial")
    axis.plot(finished["number"], finished["validation_f1_macro"].cummax(), color=LIGHT_PINK,
              label="Best so far")
    axis.set_xlabel("Trial")
    axis.set_ylabel("Validation macro F1")
    axis.set_title("Optuna TPE search")
    axis.legend(frameon=False)
    finish_figure(figure, path)


# --- Explainable AI ---

def edit_song(text, edit, random_generator):
    """Apply one controlled change to the lyrics of a song."""
    if edit == "deduplicate":
        return deduplicate_lines(text)
    if edit == "punctuation":
        return remove_punctuation(text)
    if edit == "headers":
        return re.sub(r"\[[^\]]*\]", "", text)
    if edit == "shuffle_lines":
        return "\n".join(random_generator.permutation(text.splitlines()))
    if edit == "shuffle_words":
        lines = []
        for line in text.splitlines():
            lines.append(" ".join(random_generator.permutation(line.split())))
        return "\n".join(lines)
    return edit_words(text, edit)


def plot_edits(candidate, sample, bias, path):
    """How many predictions change, and how much macro F1 changes, after each edit.

    A big change after removing explicit words means the model relies on them.
    """
    random_generator = np.random.default_rng(SPLIT_SEED)
    labels = genre_numbers(sample)
    before = apply_bias(predict_candidate(candidate, sample["lyrics"]), bias)
    baseline = f1_score(labels, before, average="macro")

    flip_percent = []
    macro_change = []
    for edit in EDITS:
        edited = []
        for text in sample["lyrics"]:
            edited.append(edit_song(text, edit, random_generator))
        after = apply_bias(predict_candidate(candidate, edited), bias)
        flip_percent.append(100 * np.mean(before != after))
        macro_change.append(f1_score(labels, after, average="macro") - baseline)

    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh(EDITS, flip_percent, color=DARK_PINK)
    axes[0].set_xlabel("Predictions changed (%)")
    axes[1].barh(EDITS, macro_change, color=LIGHT_PINK)
    axes[1].set_xlabel("Change in macro F1 on the sample")
    finish_figure(figure, path)


def remove_word(text, word):
    """Delete every whole-word copy of a word from the lyrics."""
    return re.sub(rf"\b{re.escape(word)}\b", "", text, flags=re.I)


def plot_word_shap(candidate, text, predicted, competitor, path):
    """Exact Shapley values of the first six distinct words of one song.

    Every one of the 2^6 = 64 combinations of the six words is scored. A word's
    Shapley value is its average effect on the log-probability over all combinations.
    A local ridge regression on the same 64 songs is shown next to it as a check.
    """
    body = re.sub(r"\[[^\]]*\]", "", text.lower())
    words = list(dict.fromkeys(re.findall(r"\b\w+\b", body)))[:6]
    size = len(words)

    masks = []
    texts = []
    for subset in range(2 ** size):
        present = []
        edited = text
        for i in range(size):
            keep = (subset >> i) & 1
            present.append(keep)
            if not keep:
                edited = remove_word(edited, words[i])
        masks.append(present)
        texts.append(edited)
    scores = np.log(predict_candidate(candidate, texts).clip(min=1e-12))

    effects = np.zeros((size, len(GENRES)))
    for subset in range(len(masks)):
        mask = masks[subset]
        for i in range(size):
            if not mask[i]:
                weight = 1 / (size * math.comb(size - 1, sum(mask)))
                effects[i] = effects[i] + weight * (scores[subset + 2 ** i] - scores[subset])

    margins = scores[:, predicted] - scores[:, competitor]
    distance = 1 - np.mean(masks, axis=1)
    surrogate = Ridge(alpha=0.1).fit(masks, margins, sample_weight=np.exp(-4 * distance ** 2))

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    limit = max(abs(effects).max(), 1e-8)
    axes[0].imshow(effects, cmap=SIGNED_PINKS, vmin=-limit, vmax=limit, aspect="auto")
    axes[0].set_xticks(range(len(GENRES)), GENRES)
    axes[0].set_yticks(range(size), words)
    axes[0].set_title("Deletion SHAP by genre")
    rows = np.arange(size)
    axes[1].barh(rows, effects[:, predicted] - effects[:, competitor], 0.36, label="SHAP", color=DARK_PINK)
    axes[1].barh(rows + 0.36, surrogate.coef_, 0.36, label="Local ridge", color=LIGHT_PINK)
    axes[1].set_yticks(rows, words)
    axes[1].set_title(f"Log probability margin   {GENRES[predicted]} vs {GENRES[competitor]}")
    axes[1].legend(frameon=False)
    finish_figure(figure, path)


def plot_word_heatmaps(candidate, sample, probabilities, correct, path):
    """Delete each of the 12 most common words and measure the drop of every genre.

    Songs predicted correctly and wrongly are shown apart, to see which words mislead the model.
    """
    word_counts = Counter()
    for text in sample["lyrics"]:
        word_counts.update(set(re.findall(r"\b[a-z]{4,}\b", text.lower())))
    words = []
    for word, total in word_counts.most_common(12):
        if total >= 2:
            words.append(word)

    records = []
    for word in words:
        pattern = rf"\b{word}\b"
        rows = np.flatnonzero(sample["lyrics"].str.contains(pattern, case=False))
        edited = sample["lyrics"].iloc[rows].str.replace(pattern, "", regex=True, case=False)
        changed = predict_candidate(candidate, edited.tolist())
        drop = np.log(probabilities[rows].clip(min=1e-12)) - np.log(changed.clip(min=1e-12))
        for i in range(len(rows)):
            records.append([word, bool(correct[rows[i]])] + list(drop[i]))
    table = pd.DataFrame(records, columns=["word", "correct"] + GENRES)

    right = table[table["correct"]].groupby("word")[GENRES].mean().reindex(words)
    wrong = table[~table["correct"]].groupby("word")[GENRES].mean().reindex(words)
    figure, axes = plt.subplots(1, 3, figsize=(14, 6))
    limit = max(1e-8, float(table[GENRES].abs().max().max()))
    palette = plt.get_cmap(SIGNED_PINKS).copy()
    palette.set_bad("#DDDDDD")
    panels = [(right, "Correct"), (wrong, "Incorrect"), (right - wrong, "Correct minus incorrect")]
    for axis, (values, title) in zip(axes, panels):
        axis.imshow(values, cmap=palette, vmin=-limit, vmax=limit, aspect="auto")
        axis.set_yticks(range(len(words)), words)
        axis.set_xticks(range(len(GENRES)), GENRES, rotation=35)
        axis.set_title(title)
    figure.suptitle("Log probability drop after deletion    /    Grey means no observations")
    finish_figure(figure, path)


def plot_song_map(song_vectors, sample, correct, path):
    """UMAP map of the song vectors, coloured by genre and by right or wrong prediction."""
    umap_model = UMAP(metric="cosine", random_state=SPLIT_SEED, n_neighbors=15, n_jobs=1,
                      compatibility_layout=True)
    points = umap_model.fit_transform(song_vectors)
    labels = sample["tag"].to_numpy()
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for i, genre in enumerate(GENRES):
        is_genre = labels == genre
        axes[0].scatter(points[is_genre, 0], points[is_genre, 1], s=12, color=COLORS[i],
                        label=genre, alpha=0.65)
    axes[0].set_title("UMAP colored by annotation")
    axes[1].scatter(points[correct, 0], points[correct, 1], s=12, color=LIGHT_PINK, label="Correct", alpha=0.65)
    axes[1].scatter(points[~correct, 0], points[~correct, 1], s=12, color=DARK_PINK, label="Wrong", alpha=0.65)
    axes[1].set_title("Same songs colored by decision")
    for axis in axes:
        axis.legend(frameon=False)
        axis.set_xticks([])
        axis.set_yticks([])
    finish_figure(figure, path)


def plot_attention(model, text, path):
    """Attention of the last layer (first head) between the first 24 tokens of one song.

    Attention shows where the model looks, not why it decides; the deletion plots check that.
    """
    reader = model["reader"]
    encoder = model["network"].text.encoder
    device = next(encoder.parameters()).device
    cleaned = model["cleaning"].clean_song(text)
    passage = reader.make_pieces(cleaned)[0]
    ids = torch.tensor([passage], device=device)

    # The fast attention kernels do not return the attention weights
    encoder.set_attn_implementation("eager")
    with torch.no_grad():
        output = encoder(input_ids=ids, attention_mask=torch.ones_like(ids), output_attentions=True)
    encoder.set_attn_implementation("sdpa")
    attention = output.attentions[-1][0, 0, :24, :24].float().cpu().numpy()
    tokens = reader.tokenizer.convert_ids_to_tokens(passage[:24])

    figure, axis = plt.subplots(figsize=(9, 8))
    axis.imshow(attention, cmap=SEQUENTIAL_PINKS)
    axis.set_xticks(range(len(tokens)), tokens, rotation=90)
    axis.set_yticks(range(len(tokens)), tokens)
    axis.set_title("Last layer, first head and passage    /    attention only")
    finish_figure(figure, path)

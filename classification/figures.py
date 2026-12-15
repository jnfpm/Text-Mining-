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
NO_DATA_GREY = "#DDDDDD"

EDITS = ["explicit", "deduplicate", "slang", "places", "shuffle_lines", "shuffle_words",
         "punctuation", "headers", "romance", "substitute", "shorten"]
SHAP_WORDS = 6             # 6 words give 2^6 = 64 combinations to score
HEATMAP_WORDS = 12


# --- Shared drawing helpers ---

def finish_figure(figure, path):
    """give every figure the same look, save it and show it in the notebook."""
    figure.set_facecolor("white")
    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9, colors=INK)
        axis.title.set_color(INK)
    figure.tight_layout(pad=1.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


def text_color(value, dark_from):
    """white text on dark cells, plum text on light cells."""
    if value > dark_from:
        return "white"
    return INK


def hide_axis_numbers(axis):
    """umap coordinates have no meaning, so their numbers are hidden."""
    axis.set_xticks([])
    axis.set_yticks([])


# --- Data and model comparison ---

def plot_genre_counts(frame, path):
    """songs per genre in each part of the split: the classes are very unbalanced."""
    counts = pd.crosstab(frame["tag"], frame["split"]).reindex(GENRES)
    splits = list(counts.columns)
    width = 0.8 / len(splits)
    positions = np.arange(len(GENRES))

    figure, axis = plt.subplots(figsize=(9, 4))
    for i in range(len(splits)):
        split = splits[i]
        bars = axis.barh(positions + i * width, counts[split], width, color=COLORS[i], label=split)
        axis.bar_label(bars, padding=2, fontsize=7)
    axis.set_yticks(positions + width, GENRES)
    axis.set_xlabel("Songs")
    axis.set_title("Songs per genre in each split")
    axis.legend(frameon=False)
    finish_figure(figure, path)


def draw_f1_heatmap(axis, results):
    """left panel: one row per model, one column per genre, the validation f1 in each cell."""
    names = list(results)
    scores = []
    for name in names:
        row = []
        for genre in GENRES:
            row.append(results[name]["validation"]["per_genre"][genre]["f1"])
        scores.append(row)

    axis.imshow(scores, cmap=SEQUENTIAL_PINKS, vmin=0, vmax=1, aspect="auto")
    for row in range(len(names)):
        for column in range(len(GENRES)):
            value = scores[row][column]
            axis.text(column, row, f"{value:.2f}", ha="center", color=text_color(value, 0.65))
    axis.set_yticks(range(len(names)), names)
    axis.set_xticks(range(len(GENRES)), GENRES)
    axis.set_title("Validation F1 by genre")


def draw_macro_bars(axis, results):
    """right panel: validation macro f1 of every model, without and with the genre bias."""
    names = list(results)
    without_bias = []
    with_bias = []
    for name in names:
        without_bias.append(results[name]["plain_f1_macro"])
        with_bias.append(results[name]["validation_f1_macro"])

    positions = np.arange(len(names))
    axis.barh(positions, without_bias, 0.35, color=DARK_PINK, label="Without genre bias")
    bars = axis.barh(positions + 0.35, with_bias, 0.35, color=LIGHT_PINK, label="With genre bias")
    axis.bar_label(bars, fmt="%.3f", padding=2)
    axis.set_xlim(0, 1.12)
    axis.set_yticks(positions, names)
    axis.invert_yaxis()
    axis.set_title("Validation macro F1")
    axis.legend(frameon=False)


def plot_comparison(results, path):
    """validation f1 of every genre and validation macro f1, one row per model."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 3 + 0.45 * len(results)))
    draw_f1_heatmap(axes[0], results)
    draw_macro_bars(axes[1], results)
    finish_figure(figure, path)


def draw_error_panel(axis, results, key, title):
    """bars of missed or extra songs per genre, one colour per model."""
    names = list(results)
    width = 0.8 / len(names)
    positions = np.arange(len(GENRES))
    for i in range(len(names)):
        name = names[i]
        values = []
        for genre in GENRES:
            values.append(results[name]["validation"]["per_genre"][genre][key])
        bars = axis.barh(positions + i * width, values, width * 0.95, color=COLORS[i], label=name)
        axis.bar_label(bars, padding=2, fontsize=8)

    first_model = results[names[0]]["validation"]["per_genre"]
    labels = []
    for genre in GENRES:
        labels.append(f"{genre}  (n={first_model[genre]['support']})")
    axis.set_yticks(positions + (len(names) - 1) * width / 2, labels)
    axis.set_title(title)
    axis.set_xlabel("Validation songs")
    axis.margins(x=0.2)
    axis.legend(frameon=False)


def plot_errors(results, path):
    """missed songs (false negatives) and extra songs (false positives) of each genre."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 3 + 0.5 * len(GENRES)))
    draw_error_panel(axes[0], results, "missed", "Missed labels")
    draw_error_panel(axes[1], results, "extra", "Extra labels")
    finish_figure(figure, path)


def plot_confusion(report, title, path):
    """confusion matrix: rows are the real genres, columns the predicted genres."""
    matrix = np.array(report["confusion"])
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.imshow(matrix, cmap=SEQUENTIAL_PINKS)
    for row in range(len(GENRES)):
        for column in range(len(GENRES)):
            value = matrix[row][column]
            color = text_color(value, matrix.max() * 0.6)
            axis.text(column, row, f"{value:,}", ha="center", va="center", color=color)
    axis.set_xticks(range(len(GENRES)), GENRES, rotation=35, ha="right")
    axis.set_yticks(range(len(GENRES)), GENRES)
    axis.set_title(title)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Annotation")
    finish_figure(figure, path)


def plot_search_history(table, path):
    """validation macro f1 of every optuna trial and the best score so far."""
    finished = table[table["validation_f1_macro"].notna()]
    best_so_far = finished["validation_f1_macro"].cummax()

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.scatter(finished["number"], finished["validation_f1_macro"], color=DARK_PINK, label="Trial")
    axis.plot(finished["number"], best_so_far, color=LIGHT_PINK, label="Best so far")
    axis.set_xlabel("Trial")
    axis.set_ylabel("Validation macro F1")
    axis.set_title("Optuna TPE search")
    axis.legend(frameon=False)
    finish_figure(figure, path)


def plot_training_curves(history, path):
    """training and validation loss per epoch (left) and validation macro f1 per epoch (right).

    overfitting shows up as a training loss that keeps falling while the validation loss rises.
    """
    table = pd.DataFrame(history)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(table["epoch"], table["train_loss"], marker="o", color=DARK_PINK,
                 label="Training loss")
    # Histories saved before the validation loss was recorded only have the training loss
    if "validation_loss" in table.columns:
        axes[0].plot(table["epoch"], table["validation_loss"], marker="o", color=LIGHT_PINK,
                     label="Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Genre-weighted cross-entropy")
    axes[0].set_title("Loss per epoch")
    axes[0].set_xticks(table["epoch"])
    axes[0].legend(frameon=False)

    axes[1].plot(table["epoch"], table["validation_f1_macro"], marker="o", color=DARK_PINK)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation macro F1")
    axes[1].set_title("Validation macro F1 per epoch")
    axes[1].set_xticks(table["epoch"])
    finish_figure(figure, path)


# --- Explainable AI: edits ---

def shuffle_words_in_lines(text, random_generator):
    """keep every line, but put its words in a random order."""
    lines = []
    for line in text.splitlines():
        words = list(random_generator.permutation(line.split()))
        lines.append(" ".join(words))
    return "\n".join(lines)


def edit_song(text, edit, random_generator):
    """apply one controlled change to the lyrics of a song."""
    if edit == "deduplicate":
        return deduplicate_lines(text)
    if edit == "punctuation":
        return remove_punctuation(text)
    if edit == "headers":
        return re.sub(r"\[[^\]]*\]", "", text)
    if edit == "shuffle_lines":
        lines = list(random_generator.permutation(text.splitlines()))
        return "\n".join(lines)
    if edit == "shuffle_words":
        return shuffle_words_in_lines(text, random_generator)
    return edit_words(text, edit)


def plot_edits(candidate, sample, bias, path):
    """how many predictions change, and how much macro f1 changes, after each edit.

    a big change after removing explicit words would mean the model relies on them.
    """
    random_generator = np.random.default_rng(SPLIT_SEED)
    labels = genre_numbers(sample)
    before = apply_bias(predict_candidate(candidate, sample["lyrics"]), bias)
    baseline = f1_score(labels, before, average="macro")

    percent_changed = []
    macro_change = []
    for edit in EDITS:
        edited_lyrics = []
        for text in sample["lyrics"]:
            edited_lyrics.append(edit_song(text, edit, random_generator))
        after = apply_bias(predict_candidate(candidate, edited_lyrics), bias)
        percent_changed.append(100 * np.mean(before != after))
        macro_change.append(f1_score(labels, after, average="macro") - baseline)

    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh(EDITS, percent_changed, color=DARK_PINK)
    axes[0].set_xlabel("Predictions changed (%)")
    axes[1].barh(EDITS, macro_change, color=LIGHT_PINK)
    axes[1].set_xlabel("Change in macro F1 on the sample")
    finish_figure(figure, path)


# --- Explainable AI: Shapley values of six words ---

def first_distinct_words(text, how_many):
    """the first words of the song (without the [section] headers), each word once."""
    body = re.sub(r"\[[^\]]*\]", "", text.lower())
    words = []
    for word in re.findall(r"\b\w+\b", body):
        if word not in words:
            words.append(word)
        if len(words) == how_many:
            break
    return words


def remove_word(text, word):
    """delete every whole-word copy of a word from the lyrics."""
    return re.sub(rf"\b{re.escape(word)}\b", "", text, flags=re.I)


def all_combinations(number_of_words):
    """every way to keep (1) or delete (0) each word: [0,0,..], [0,0,..,1], ..., [1,1,..]."""
    combinations = [[]]
    for word in range(number_of_words):
        longer_combinations = []
        for combination in combinations:
            longer_combinations.append(combination + [0])
            longer_combinations.append(combination + [1])
        combinations = longer_combinations
    return combinations


def song_without_words(text, words, combination):
    """the lyrics with every word whose place in the combination is 0 deleted."""
    for i in range(len(words)):
        if combination[i] == 0:
            text = remove_word(text, words[i])
    return text


def shapley_values(words, combinations, log_probabilities):
    """exact shapley value of each word for each genre.

    for every combination without word i, compare the score with and without the word.
    the average uses the shapley weight 1 / (n * c(n-1, k)), where k words are kept.
    """
    score_of = {}
    for i in range(len(combinations)):
        score_of[tuple(combinations[i])] = log_probabilities[i]

    number_of_words = len(words)
    values = np.zeros((number_of_words, len(GENRES)))
    for combination in combinations:
        kept = sum(combination)
        for i in range(number_of_words):
            if combination[i] == 1:
                continue
            with_word = list(combination)
            with_word[i] = 1
            weight = 1 / (number_of_words * math.comb(number_of_words - 1, kept))
            change = score_of[tuple(with_word)] - score_of[tuple(combination)]
            values[i] = values[i] + weight * change
    return values


def local_ridge(combinations, margins):
    """a linear model on the same 64 songs, as a check of the shapley values.

    combinations close to the full song (few words deleted) get a bigger weight.
    """
    deleted_share = []
    for combination in combinations:
        deleted_share.append(1 - sum(combination) / len(combination))
    weights = np.exp(-4 * np.array(deleted_share) ** 2)
    ridge = Ridge(alpha=0.1)
    ridge.fit(combinations, margins, sample_weight=weights)
    return ridge.coef_


def plot_word_shap(candidate, text, predicted, competitor, path):
    """shapley values of the first six distinct words of one song.

    every one of the 2^6 = 64 combinations of the six words is scored by the model.
    """
    words = first_distinct_words(text, SHAP_WORDS)
    combinations = all_combinations(len(words))
    edited_songs = []
    for combination in combinations:
        edited_songs.append(song_without_words(text, words, combination))
    log_probabilities = np.log(predict_candidate(candidate, edited_songs).clip(min=1e-12))

    values = shapley_values(words, combinations, log_probabilities)
    margins = log_probabilities[:, predicted] - log_probabilities[:, competitor]
    ridge_values = local_ridge(combinations, margins)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    limit = max(abs(values).max(), 1e-8)
    axes[0].imshow(values, cmap=SIGNED_PINKS, vmin=-limit, vmax=limit, aspect="auto")
    axes[0].set_xticks(range(len(GENRES)), GENRES)
    axes[0].set_yticks(range(len(words)), words)
    axes[0].set_title("Deletion SHAP by genre")

    rows = np.arange(len(words))
    margin_values = values[:, predicted] - values[:, competitor]
    axes[1].barh(rows, margin_values, 0.36, label="SHAP", color=DARK_PINK)
    axes[1].barh(rows + 0.36, ridge_values, 0.36, label="Local ridge", color=LIGHT_PINK)
    axes[1].set_yticks(rows, words)
    axes[1].set_title(f"Log probability margin   {GENRES[predicted]} vs {GENRES[competitor]}")
    axes[1].legend(frameon=False)
    finish_figure(figure, path)


# --- Explainable AI: word deletion heatmaps ---

def most_common_words(lyrics, how_many):
    """words of four or more letters found in the most songs (each song counts once)."""
    songs_with_word = Counter()
    for text in lyrics:
        words_in_song = set(re.findall(r"\b[a-z]{4,}\b", text.lower()))
        songs_with_word.update(words_in_song)
    words = []
    for word, songs in songs_with_word.most_common(how_many):
        if songs >= 2:
            words.append(word)
    return words


def deletion_table(candidate, sample, probabilities, correct, words):
    """one row per (word, song containing it): the drop of every genre's log-probability."""
    rows = []
    for word in words:
        positions = []
        edited_songs = []
        for position in range(len(sample)):
            text = sample["lyrics"].iloc[position]
            if re.search(rf"\b{word}\b", text, flags=re.I):
                positions.append(position)
                edited_songs.append(remove_word(text, word))
        new_probabilities = predict_candidate(candidate, edited_songs)

        for i in range(len(positions)):
            position = positions[i]
            row = {"word": word, "correct": bool(correct[position])}
            for genre in range(len(GENRES)):
                before = np.log(max(probabilities[position][genre], 1e-12))
                after = np.log(max(new_probabilities[i][genre], 1e-12))
                row[GENRES[genre]] = before - after
            rows.append(row)
    return pd.DataFrame(rows)


def draw_effect_heatmap(axis, values, words, title, limit):
    """one heatmap of words (rows) by genres (columns); grey cells have no songs."""
    palette = plt.get_cmap(SIGNED_PINKS).copy()
    palette.set_bad(NO_DATA_GREY)
    axis.imshow(values, cmap=palette, vmin=-limit, vmax=limit, aspect="auto")
    axis.set_yticks(range(len(words)), words)
    axis.set_xticks(range(len(GENRES)), GENRES, rotation=35)
    axis.set_title(title)


def plot_word_heatmaps(candidate, sample, probabilities, correct, path):
    """delete each of the 12 most common words and measure the drop of every genre.

    songs predicted correctly and wrongly are shown apart, to see which words mislead the model.
    """
    words = most_common_words(sample["lyrics"], HEATMAP_WORDS)
    table = deletion_table(candidate, sample, probabilities, correct, words)

    correct_songs = table[table["correct"] == True]
    wrong_songs = table[table["correct"] == False]
    correct_means = correct_songs.groupby("word")[GENRES].mean().reindex(words)
    wrong_means = wrong_songs.groupby("word")[GENRES].mean().reindex(words)
    difference = correct_means - wrong_means
    limit = max(1e-8, float(table[GENRES].abs().max().max()))

    figure, axes = plt.subplots(1, 3, figsize=(14, 6))
    draw_effect_heatmap(axes[0], correct_means, words, "Correct", limit)
    draw_effect_heatmap(axes[1], wrong_means, words, "Incorrect", limit)
    draw_effect_heatmap(axes[2], difference, words, "Correct minus incorrect", limit)
    figure.suptitle("Log probability drop after deletion    /    Grey means no observations")
    finish_figure(figure, path)


# --- Explainable AI: UMAP map and attention ---

def make_map_table(song_vectors, sample, correct):
    """squeeze the song vectors into two numbers per song with umap, in a table."""
    umap_model = UMAP(metric="cosine", n_neighbors=15, random_state=SPLIT_SEED,
                      n_jobs=1, compatibility_layout=True)
    points = umap_model.fit_transform(song_vectors)
    table = pd.DataFrame({
        "x": points[:, 0],
        "y": points[:, 1],
        "genre": sample["tag"].to_numpy(),
        "correct": correct,
    })
    return table


def plot_song_map(song_vectors, sample, correct, path):
    """umap map of the song vectors, coloured by genre and by right or wrong prediction."""
    table = make_map_table(song_vectors, sample, correct)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Left: one colour per real genre
    for i in range(len(GENRES)):
        songs = table[table["genre"] == GENRES[i]]
        axes[0].scatter(songs["x"], songs["y"], s=12, color=COLORS[i], label=GENRES[i], alpha=0.65)
    axes[0].set_title("UMAP colored by annotation")

    # Right: the same songs, light pink when right and dark pink when wrong
    right_songs = table[table["correct"] == True]
    wrong_songs = table[table["correct"] == False]
    axes[1].scatter(right_songs["x"], right_songs["y"], s=12, color=LIGHT_PINK, label="Correct", alpha=0.65)
    axes[1].scatter(wrong_songs["x"], wrong_songs["y"], s=12, color=DARK_PINK, label="Wrong", alpha=0.65)
    axes[1].set_title("Same songs colored by decision")

    for axis in axes:
        axis.legend(frameon=False)
        hide_axis_numbers(axis)
    finish_figure(figure, path)


def attention_of_first_tokens(model, text, how_many):
    """attention weights of the last layer (first head) between the first tokens of a song."""
    reader = model["reader"]
    encoder = model["network"].text.encoder
    device = next(encoder.parameters()).device
    passage = reader.make_pieces(model["cleaning"].clean_song(text))[0]
    ids = torch.tensor([passage], device=device)

    # The fast attention code of the GPU does not return the weights, the "eager" code does
    encoder.set_attn_implementation("eager")
    with torch.no_grad():
        output = encoder(input_ids=ids, attention_mask=torch.ones_like(ids), output_attentions=True)
    encoder.set_attn_implementation("sdpa")

    last_layer = output.attentions[-1]
    first_head = last_layer[0, 0]
    weights = first_head[:how_many, :how_many].float().cpu().numpy()
    tokens = reader.tokenizer.convert_ids_to_tokens(passage[:how_many])
    return weights, tokens


def plot_attention(model, text, path):
    """attention between the first 24 tokens of one song.

    attention shows where the model looks, not why it decides; the deletion plots check that.
    """
    weights, tokens = attention_of_first_tokens(model, text, 24)
    figure, axis = plt.subplots(figsize=(9, 8))
    axis.imshow(weights, cmap=SEQUENTIAL_PINKS)
    axis.set_xticks(range(len(tokens)), tokens, rotation=90)
    axis.set_yticks(range(len(tokens)), tokens)
    axis.set_title("Last layer, first head and passage    /    attention only")
    finish_figure(figure, path)

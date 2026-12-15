# Lyrics - explain real validation predictions with controlled edits

import gc
import math
import re
import time
import traceback
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

from experiments.attribution_checks import check_faithfulness
from experiments.genre_scores import decision_scores, save_json
from experiments.selection_figures import ORANGE, TEAL, save_figure
from experiments.train_songs import SavedModel
from tools.lyric_cleaning import deduplicate_lines, remove_punctuation
from tools.song_structure import edit_words


def edited_song(text, change, random):
    """Apply one change at a time to the original input."""
    if change == "deduplicate":
        return deduplicate_lines(text)
    if change == "punctuation":
        return remove_punctuation(text)
    if change == "headers":
        return re.sub(r"\[[^\]]*\]", "", text)
    if change == "shuffle_lines":
        return "\n".join(random.permutation(text.splitlines()))
    if change == "shuffle_words":
        lines = []
        for line in text.splitlines():
            lines.append(" ".join(random.permutation(line.split())))
        return "\n".join(lines)
    return edit_words(text, change)


def score_texts(model, texts, deadline):
    """Rescore using every fitted cleaning step and the complete chunk policy."""
    frame = pd.DataFrame({"lyrics": texts})
    probabilities, _, _ = model.predict(frame, deadline)
    return probabilities


def counterfactuals(model, sample, rule, classes, folder, deadline):
    """Measure changed decisions and per-genre score changes on identical rows."""
    edits = ["explicit", "deduplicate", "slang", "places", "shuffle_lines",
             "shuffle_words", "punctuation", "headers", "artist", "romance", "substitute", "shorten"]
    random = np.random.default_rng(39)
    original = score_texts(model, sample.lyrics.tolist(), deadline)
    before = classes[decision_scores(original, rule).argmax(1)]
    baseline = f1_score(sample.tag, before, labels=classes, average=None, zero_division=0)
    results = {}
    for edit in edits:
        if edit == "artist":
            # Use metadata only to remove exact names during this leakage check.
            texts = []
            for song in sample.itertuples():
                artist = str(getattr(song, "artist", "")).strip()
                text = song.lyrics
                if artist:
                    text = re.sub(rf"\b{re.escape(artist)}\b", "", text, flags=re.I)
                texts.append(text)
        else:
            texts = [edited_song(text, edit, random) for text in sample.lyrics]
        probabilities = score_texts(model, texts, deadline)
        after = classes[decision_scores(probabilities, rule).argmax(1)]
        scores = f1_score(sample.tag, after, labels=classes, average=None, zero_division=0)
        results[edit] = {
            "flip_percent": float(100 * np.mean(before != after)),
            "macro_change": float(scores.mean() - baseline.mean()),
            "genre_change": (scores - baseline).tolist(),
            "probability_change": (probabilities - original).mean(0).tolist(),
        }
    save_json(folder / "edits.json", {"classes": classes.tolist(), "edits": results})
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh(edits, [results[key]["flip_percent"] for key in edits], color=TEAL)
    axes[0].set_xlabel("Predictions changed (%)")
    axes[1].barh(edits, [results[key]["macro_change"] for key in edits], color=ORANGE)
    axes[1].set_xlabel("Change in macro F1 on diagnostic sample")
    save_figure(figure, folder / "edits.png")


def explain_words(model, text, choice, other, classes, folder, deadline):
    """Compute exact deletion SHAP and a local linear surrogate for six word groups."""
    # Keep words from the lyrics rather than performer names in raw section labels.
    body = re.sub(r"\[[^\]]*\]", "", text.lower())
    words = list(dict.fromkeys(re.findall(r"\b\w+\b", body)))[:6]
    size = len(words)
    if size < 2:
        return
    masks = []
    texts = []
    for subset in range(2 ** size):
        present = [(subset >> i) & 1 for i in range(size)]
        masks.append(present)
        edited = text
        for word, keep in zip(words, present):
            if not keep:
                edited = re.sub(rf"\b{re.escape(word)}\b", "", edited, flags=re.I)
        texts.append(edited)
    scores = np.log(score_texts(model, texts, deadline).clip(min=1e-12))
    effects = np.zeros((size, len(classes)))
    for subset, mask in enumerate(masks):
        for i, keep in enumerate(mask):
            if not keep:
                weight = 1 / (size * math.comb(size - 1, sum(mask)))
                effects[i] += weight * (scores[subset + 2 ** i] - scores[subset])
    margins = scores[:, choice] - scores[:, other]
    distance = 1 - np.mean(masks, axis=1)
    surrogate = Ridge(alpha=0.1).fit(masks, margins, sample_weight=np.exp(-4 * distance**2))
    save_json(folder / "word_effects.json", {"words": words, "classes": classes.tolist(),
              "shap": effects.tolist(), "local_linear_margin": surrogate.coef_.tolist()})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    limit = max(abs(effects).max(), 1e-8)
    axes[0].imshow(effects, cmap="BrBG_r", vmin=-limit, vmax=limit, aspect="auto")
    axes[0].set_xticks(range(len(classes)), classes)
    axes[0].set_yticks(range(size), words)
    axes[0].set_title("Deletion SHAP by genre")
    axes[1].barh(np.arange(size), effects[:, choice] - effects[:, other],
                 0.36, label="SHAP", color=TEAL)
    axes[1].barh(np.arange(size) + 0.36, surrogate.coef_, 0.36, label="Local ridge", color=ORANGE)
    axes[1].set_yticks(range(size), words)
    axes[1].set_title(f"Log probability margin   {classes[choice]} vs {classes[other]}")
    axes[1].legend(frameon=False)
    save_figure(figure, folder / "shap.png")


def explain_lines(model, text, choice, other, classes, folder, deadline):
    """Delete each line alone and then all its repeats and measure the margin drop."""
    lines = text.splitlines()
    positions = [i for i, line in enumerate(lines) if line.strip()][:24]
    if not positions:
        return
    variants = [text]
    labels = []
    for i in positions:
        labels.append(f"{i + 1}  {lines[i][:34]}".replace("$", ""))
        variants.append("\n".join(lines[:i] + lines[i + 1:]))
        variants.append("\n".join([line for line in lines if line != lines[i]]))
    scores = np.log(score_texts(model, variants, deadline).clip(min=1e-12))
    margins = scores[:, choice] - scores[:, other]
    effects = margins[0] - margins[1:]
    figure, axis = plt.subplots(figsize=(11, 3 + len(labels) * 0.38))
    rows = np.arange(len(labels))
    axis.barh(rows, effects[::2], 0.35, label="One line", color=TEAL)
    axis.barh(rows + 0.35, effects[1::2], 0.35, label="All repeats", color=ORANGE)
    axis.set_yticks(rows, labels)
    axis.invert_yaxis()
    axis.axvline(0, color="grey", linewidth=0.8)
    axis.set_title(f"Drop in log probability margin   {classes[choice]} vs {classes[other]}")
    axis.legend(frameon=False)
    save_figure(figure, folder / "lines.png")


def word_heatmap(model, sample, probabilities, correct, classes, folder, deadline):
    """Average signed word deletions once per song and separate errors from hits."""
    frequencies = Counter()
    for text in sample.lyrics:
        frequencies.update(set(re.findall(r"\b[a-z]{4,}\b", text.lower())))
    words = [word for word, total in frequencies.most_common(12) if total >= 2]
    records = []
    for word in words:
        pattern = rf"\b{word}\b"
        rows = np.flatnonzero(sample.lyrics.str.contains(pattern, case=False))
        edits = sample.lyrics.iloc[rows].str.replace(pattern, "", regex=True, case=False)
        changed = score_texts(model, edits.tolist(), deadline)
        effect = np.log(probabilities[rows].clip(min=1e-12)) - np.log(changed.clip(min=1e-12))
        for i, row in enumerate(rows):
            records.append([word, bool(correct[row]), *effect[i]])
    if not records:
        return
    table = pd.DataFrame(records, columns=["word", "correct", *classes])
    grouped = table.groupby("word")[list(classes)]
    details = grouped.agg(["mean", "std", "size"])
    details["error_share"] = 1 - table.groupby("word").correct.mean()
    for name in classes:
        details[name, "mean_abs"] = table[name].abs().groupby(table.word).mean()
    details.to_csv(folder / "word_summary.csv", encoding="utf-8")
    right = table[table.correct].groupby("word")[list(classes)].mean().reindex(words)
    wrong = table[~table.correct].groupby("word")[list(classes)].mean().reindex(words)
    figure, axes = plt.subplots(1, 3, figsize=(14, 6))
    limit = max(1e-8, float(table[list(classes)].abs().max().max()))
    palette = plt.get_cmap("BrBG_r").copy()
    palette.set_bad("#DDDDDD")
    for axis, values, title in zip(axes, [right, wrong, right - wrong],
                                   ["Correct", "Incorrect", "Correct minus incorrect"]):
        axis.imshow(values, cmap=palette, vmin=-limit, vmax=limit, aspect="auto")
        axis.set_yticks(range(len(words)), words)
        axis.set_xticks(range(len(classes)), classes, rotation=35)
        axis.set_title(title)
    figure.suptitle("Log probability drop after deletion    /    Grey means no observations")
    save_figure(figure, folder / "word_heatmaps.png")


def project_songs(features, sample, correct, classes, folder, quick):
    """Recolor one embedding projection and measure purity in the original space."""
    from sklearn.decomposition import TruncatedSVD

    neighbors = min(10, len(sample) - 1)
    search = NearestNeighbors(n_neighbors=neighbors, metric="cosine").fit(features)
    nearest = search.kneighbors(return_distance=False)
    labels = sample.tag.to_numpy()
    purity = (labels[nearest] == labels[:, None]).mean(1)
    if quick:
        points = TruncatedSVD(2, random_state=39).fit_transform(features)
        title = "SVD"
    else:
        from umap import UMAP

        points = UMAP(metric="cosine", random_state=39, n_neighbors=15).fit_transform(features)
        title = "UMAP"
    result = sample[["id", "tag"]].copy()
    result["correct"] = correct
    result["neighbor_purity"] = purity
    result["x"], result["y"] = points.T
    result.to_csv(folder / "map.csv", index=False, encoding="utf-8")
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for label in classes:
        axes[0].scatter(*points[labels == label].T, s=12, label=label, alpha=0.65)
    axes[0].set_title(f"{title} colored by annotation")
    for mask, label, color in [(correct, "Correct", TEAL), (~correct, "Wrong", ORANGE)]:
        axes[1].scatter(*points[mask].T, s=12, c=color, label=label, alpha=0.65)
    axes[1].set_title("Same songs colored by decision")
    for axis in axes:
        axis.legend(frameon=False)
        axis.set_xticks([])
        axis.set_yticks([])
    save_figure(figure, folder / "map.png")


def plot_attention(model, inputs, folder):
    """Show learned line weights or a token attention matrix, separate from attribution."""
    text = model.network.text
    if hasattr(text, "lines") and hasattr(text.lines, "weights"):
        weights = text.lines.weights[0].cpu().numpy()
        important = np.argsort(-weights)[:5]
        word_weights = text.words.weights.cpu().numpy()
        important = important[important < len(word_weights)]
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.imshow(word_weights[important], cmap="GnBu", aspect="auto")
        labels = [f"Line {i + 1}   {weights[i]:.3f}" for i in important]
        axis.set_yticks(range(len(labels)), labels)
        axis.set_title("Top lines and attention within each line")
        axis.set_xlabel("Word position")
    elif hasattr(text, "encoder"):
        encoder = text.encoder
        ids = inputs["ids"][0, 0].long()
        ids = ids[ids != model.reader.pad].unsqueeze(0)
        if hasattr(encoder, "set_attn_implementation"):
            encoder.set_attn_implementation("eager")
        with torch.no_grad():
            output = encoder(input_ids=ids, attention_mask=torch.ones_like(ids),
                             output_attentions=True, return_dict=True)
        if not output.attentions or output.attentions[-1] is None:
            return
        attention = output.attentions[-1][0, 0, :24, :24].float().cpu().numpy()
        tokens = model.reader.tokenizer.convert_ids_to_tokens(ids[0, :24].tolist())
        figure, axis = plt.subplots(figsize=(9, 8))
        axis.imshow(attention, cmap="inferno")
        axis.set_xticks(range(len(tokens)), tokens, rotation=90)
        axis.set_yticks(range(len(tokens)), tokens)
        axis.set_title("Last layer, first head and passage    /    attention only")
    else:
        return
    save_figure(figure, folder / "attention.png")


def explain_embeddings(model, song, choice, other, folder, steps):
    """Integrate gradients along the embedding path from masked tokens to real lyrics."""
    inputs, _ = model.prepare(song)
    network = model.network
    device = next(network.parameters()).device
    for key in inputs:
        inputs[key] = torch.as_tensor(inputs[key], device=device)
    text = network.text
    if hasattr(text, "encoder"):
        layer = text.encoder.get_input_embeddings()
    else:
        layer = text.embedding

    # Keep padding, special tokens, counts and numeric features fixed.
    def interpolate(module, arguments, value):
        """Replace only the embedding activations for the current integration step."""
        ids = arguments[0]
        if model.reader.tokenizer is None:
            reference = torch.zeros_like(value)
        else:
            mask_id = model.reader.tokenizer.mask_token_id
            special = (ids == model.reader.start) | (ids == model.reader.end)
            special = special | (ids == model.reader.pad)
            reference = torch.where(special.unsqueeze(-1), value, layer.weight[mask_id])
        path["difference"] = (value - reference).detach()
        path["ids"] = ids.detach()
        point = reference.detach() + fraction * path["difference"]
        path["point"] = point.requires_grad_()
        return point

    path = {}
    handle = layer.register_forward_hook(interpolate)
    total = 0
    margins = []
    try:
        # cuDNN recurrent layers do not support backward in evaluation mode.
        with torch.backends.cudnn.flags(enabled=False):
            for i in range(steps + 1):
                fraction = i / steps
                output = network(**inputs)[0]
                margin = output[choice] - output[other]
                margins.append(float(margin.detach()))
                gradient = torch.autograd.grad(margin, path["point"])[0]
                weight = 0.5 if i in (0, steps) else 1.0
                total = total + weight * gradient
    finally:
        handle.remove()
    values = (total * path["difference"] / steps).sum(-1).cpu().numpy()
    ids = path["ids"].cpu().numpy()
    reverse = {value: word for word, value in model.reader.vocabulary.items()}
    words, scores = [], []
    for token, score in zip(ids.ravel(), values.ravel()):
        if token == model.reader.pad:
            continue
        if model.reader.tokenizer is None:
            word = reverse.get(token, "<unk>")
        else:
            word = model.reader.tokenizer.convert_ids_to_tokens(int(token))
        words.append(word)
        scores.append(float(score))
    save_json(folder / "integrated_gradients.json", {
        "tokens": words, "attribution": scores, "steps": steps,
        "convergence_delta": margins[-1] - margins[0] - sum(scores)})
    top = np.argsort(-np.abs(scores))[:20]
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.barh(range(len(top)), np.array(scores)[top],
              color=[TEAL if scores[i] > 0 else ORANGE for i in top])
    axis.set_yticks(range(len(top)), [f"{i + 1}   {words[i]}" for i in top])
    axis.invert_yaxis()
    axis.set_title("Integrated gradients    /    predicted vs competing genre")
    save_figure(figure, folder / "integrated_gradients.png")
    plot_attention(model, inputs, folder)


def project_before_fine_tuning(model, sample, correct, classes, folder, deadline):
    """Reuse the same passages to show how the original encoder groups songs."""
    from transformers import AutoModel
    from experiments.train_songs import predict_network

    before = folder / "pretrained"
    before.mkdir(exist_ok=True)
    inputs, _ = model.prepare(sample)
    network = model.network
    device = next(network.parameters()).device
    # This is the last analysis for the model. Release its fine-tuned encoder.
    network.text.encoder.cpu()
    original = AutoModel.from_pretrained(model.settings["checkpoint"],
                                         local_files_only=True, dtype=torch.float32)
    network.text.encoder = original.to(device)
    _, vectors = predict_network(network, inputs, model.settings["batch"], deadline, True)
    project_songs(vectors, sample, correct, classes, before, False)


def explain_one(model, sample, rule, classes, folder, deadline, quick):
    """Use one real error for local explanations and the same sample across models."""
    probabilities, _, features = model.predict(sample, deadline, collect=True)
    predicted = decision_scores(probabilities, rule).argmax(1)
    actual = np.searchsorted(classes, sample.tag.to_numpy())
    correct = predicted == actual
    errors = np.flatnonzero(~correct)
    row = 0
    if len(errors):
        row = errors[probabilities[errors].max(1).argmax()]
    choice, other = predicted[row], actual[row]
    if choice == other:
        other = np.argsort(decision_scores(probabilities, rule)[row])[-2]
    text = sample.lyrics.iloc[row]
    save_json(folder / "case.json", {"id": int(sample.id.iloc[row]),
              "prediction": classes[choice], "competitor": classes[other],
              "annotation": classes[actual[row]], "sample_size": len(sample)})
    explain_lines(model, text, choice, other, classes, folder, deadline)
    explain_words(model, text, choice, other, classes, folder, deadline)
    check_faithfulness(model, text, choice, other, folder, deadline)
    counterfactuals(model, sample, rule, classes, folder, deadline)
    word_heatmap(model, sample, probabilities, correct, classes, folder, deadline)
    project_songs(features, sample, correct, classes, folder, quick)
    if model.network is not None:
        steps = 4 if quick else 50
        explain_embeddings(model, sample.iloc[[row]], choice, other, folder, steps)
        if not quick and model.settings["model"] == "roberta":
            project_before_fine_tuning(model, sample, correct, classes, folder, deadline)


def explain_finalists(root, valid, lock, device, deadline):
    """Spend the remaining budget on the selected model and individual families."""
    from experiments.genre_scores import load_json

    quick = load_json(root / "session.json")["quick"]
    classes = np.array(lock["classes"])
    count = 2 if quick else 32
    sample = valid.groupby("tag").sample(n=count, random_state=39)
    families = lock["families"].copy()
    winner = lock["winner"]
    if winner not in families and "trial" in lock["candidates"][winner]:
        families.insert(0, winner)
    for i, name in enumerate(families):
        remaining = deadline - time.monotonic()
        if remaining <= 1:
            break
        limit = time.monotonic() + remaining / (len(families) - i)
        candidate = lock["candidates"][name]
        folder = root / "explanations" / name
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Explaining {name}", flush=True)
        try:
            model = SavedModel(root / candidate["trial"], device)
            explain_one(model, sample, candidate["rule"], classes, folder, limit, quick)
            del model
        except Exception:
            save_json(folder / "failure.json", {"traceback": traceback.format_exc()})
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()

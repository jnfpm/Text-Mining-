# Lyrics - compare influential words with random deletions of the same size

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.genre_scores import save_json
from experiments.selection_figures import ORANGE, TEAL, save_figure


def remove_positions(text, tokens, positions):
    """Erase selected word positions while keeping the other lines and punctuation."""
    edited = text
    for i in sorted(positions, reverse=True):
        token = tokens[i]
        edited = edited[:token.start()] + edited[token.end():]
    return edited


def margin(probabilities, choice, other):
    """Take a log probability ratio before applying decision adjustments."""
    logs = np.log(probabilities.clip(min=1e-12))
    return logs[:, choice] - logs[:, other]


def check_faithfulness(model, text, choice, other, folder, deadline):
    """Compare top word occlusion effects to five random deletions per percentage."""
    tokens = list(re.finditer(r"\b\w+\b", text))
    if len(tokens) < 5:
        return
    # Limit the diagnostic to evenly spaced words, but always score the complete song.
    positions = np.linspace(0, len(tokens) - 1, min(len(tokens), 100), dtype=int)
    variants = [text]
    for i in positions:
        variants.append(remove_positions(text, tokens, [i]))
    scores, _, _ = model.predict(pd.DataFrame({"lyrics": variants}), deadline)
    before = margin(scores, choice, other)
    effects = before[0] - before[1:]
    ranked = positions[np.argsort(-effects)]
    random = np.random.default_rng(39)
    results = {}
    for rate in (5, 10, 20):
        count = max(1, round(len(positions) * rate / 100))
        edits = [remove_positions(text, tokens, ranked[:count])]
        for _ in range(5):
            sample = random.choice(positions, size=count, replace=False)
            edits.append(remove_positions(text, tokens, sample))
        scores, _, _ = model.predict(pd.DataFrame({"lyrics": edits}), deadline)
        drops = before[0] - margin(scores, choice, other)
        results[f"{rate}%"] = {"words": count, "top": float(drops[0]),
                              "random": float(drops[1:].mean()),
                              "random_std": float(drops[1:].std())}
    save_json(folder / "faithfulness.json", results)
    figure, axis = plt.subplots(figsize=(7, 4))
    x = np.arange(len(results))
    axis.bar(x, [row["top"] for row in results.values()], 0.35,
             color=TEAL, label="Largest measured effects")
    axis.bar(x + 0.35, [row["random"] for row in results.values()], 0.35,
             yerr=[row["random_std"] for row in results.values()],
             color=ORANGE, label="Random words")
    axis.set_xticks(x + 0.175, list(results))
    axis.set_ylabel("Drop in log probability margin")
    axis.set_xlabel(f"Share of {len(positions)} sampled word positions removed")
    axis.legend(frameon=False)
    save_figure(figure, folder / "faithfulness.png")

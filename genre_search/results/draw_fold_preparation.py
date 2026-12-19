# Fold preparation diagram - draws how the SVM scores for the trees are prepared
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUTPUT_FILE = Path(__file__).resolve().parent / "fold_preparation.png"
FIT_COLOUR = "#4166c4"        # songs the SVM learns from
SCORE_COLOUR = "#f2a541"      # songs the SVM only scores
HELD_COLOUR = "#9babc7"       # songs kept aside at this level
TEXT_COLOUR = "#222222"


def draw_box(ax, x, y, width, height, colour, label="", text_colour="white"):
    """draws one rectangle with a label in its middle"""
    ax.add_patch(Rectangle((x, y), width, height, facecolor=colour, edgecolor="white",
                           linewidth=2))
    if label:
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
                fontsize=9, color=text_colour)


def draw_arrow(ax, start, end):
    """draws an arrow from start to end"""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                 color=TEXT_COLOUR, linewidth=1.2))


def draw_three_part_rotation(ax, left, top, width, row_height, title):
    """draws the three rounds of cross_val_predict: fit on two parts, score the third"""
    part = width / 3
    ax.text(left, top + 0.75, title, fontsize=10, fontweight="bold", color=TEXT_COLOUR)
    for round_number in range(3):
        y = top - round_number * (row_height + 0.15)
        for part_number in range(3):
            x = left + part_number * part
            if part_number == round_number:
                draw_box(ax, x, y, part, row_height, SCORE_COLOUR, "score", TEXT_COLOUR)
            else:
                draw_box(ax, x, y, part, row_height, FIT_COLOUR, "fit SVM")
        ax.text(left - 0.1, y + row_height / 2, f"round {round_number + 1}", ha="right",
                va="center", fontsize=9, color=TEXT_COLOUR)
    return top - 2 * (row_height + 0.15)


fig, (top_ax, bottom_ax) = plt.subplots(2, 1, figsize=(13, 13),
                                        gridspec_kw={"height_ratios": [1, 1.35]})
for ax in [top_ax, bottom_ax]:
    ax.set_xlim(0, 13)
    ax.axis("off")

# --- Panel 1: what the final model does when it is trained ---
top_ax.set_ylim(0, 7)
top_ax.set_title("1. Training the final model: out-of-fold SVM scores (cross_val_predict)",
                 fontsize=13, loc="left", color=TEXT_COLOUR)
draw_box(top_ax, 1.2, 6.0, 6.0, 0.45, FIT_COLOUR, "all training songs (107,746)")
draw_box(top_ax, 7.6, 6.0, 2.2, 0.45, HELD_COLOUR, "validation / test", TEXT_COLOUR)
bottom_row = draw_three_part_rotation(top_ax, 1.2, 4.8, 6.0, 0.45,
                                      "Step A - three stratified folds, StratifiedKFold(3)")
top_ax.text(1.2, bottom_row - 0.55,
            "every training song gets 6 SVM scores from an SVM that never saw it",
            fontsize=9, color=TEXT_COLOUR, style="italic")

draw_box(top_ax, 1.2, 1.2, 6.0, 0.45, FIT_COLOUR, "Step B - fit one SVM on all training songs")
draw_arrow(top_ax, (7.2, 1.42), (7.6, 1.42))
draw_box(top_ax, 7.6, 1.2, 2.2, 0.45, SCORE_COLOUR, "score", TEXT_COLOUR)

draw_box(top_ax, 10.4, 3.4, 2.4, 1.2, "#2e7d32",
         "Step C - boosted trees\nlearn from out-of-fold\nscores + 8 layout numbers")
draw_arrow(top_ax, (7.3, 3.9), (10.35, 3.9))
draw_arrow(top_ax, (9.85, 1.42), (11.6, 3.35))
top_ax.text(10.4, 2.3, "trees predict\nvalidation / test", fontsize=9, color=TEXT_COLOUR)

# --- Panel 2: the nested search wraps panel 1 inside outer folds ---
bottom_ax.set_ylim(0, 9.5)
bottom_ax.set_title("2. Nested search (final_search.py): panel 1 repeated inside each outer fold",
                    fontsize=13, loc="left", color=TEXT_COLOUR)
for outer_number in range(3):
    y = 8.2 - outer_number * 2.9
    bottom_ax.text(0.1, y + 0.2, f"outer fold {outer_number + 1}", fontsize=10,
                   fontweight="bold", color=TEXT_COLOUR)
    outer_parts = [0, 1, 2]
    held_part = outer_number
    x = 1.6
    for part_number in outer_parts:
        if part_number == held_part:
            draw_box(bottom_ax, x, y - 0.1, 2.4, 0.45, HELD_COLOUR,
                     "held-out third: scores the trees", TEXT_COLOUR)
        else:
            draw_box(bottom_ax, x, y - 0.1, 2.4, 0.45, FIT_COLOUR, "outer training")
        x = x + 2.5

    # inner rotation inside the outer training part (the two blue thirds above)
    inner_left = 1.6
    bottom_ax.text(inner_left, y - 0.33, "inside the outer training songs only:",
                   fontsize=8.5, color=TEXT_COLOUR, style="italic")
    for round_number in range(3):
        inner_y = y - 0.85 - round_number * 0.42
        for part_number in range(3):
            colour = FIT_COLOUR
            if part_number == round_number:
                colour = SCORE_COLOUR
            draw_box(bottom_ax, inner_left + part_number * 1.0, inner_y, 1.0, 0.34, colour)
    bottom_ax.text(4.75, y - 1.05,
                   "inner folds: 3 SVM fits give out-of-fold\nscores for the outer training "
                   "songs\n+ 1 SVM on all outer training songs\nscores the held-out third",
                   fontsize=8.5, color=TEXT_COLOUR, va="center")
    bottom_ax.text(9.3, y - 0.95,
                   "216 tree settings train on the inner\nout-of-fold scores and are scored on "
                   "the\nheld-out third (the same saved SVM scores\nare reused for every "
                   "setting)", fontsize=8.5, color=TEXT_COLOUR, va="center")

bottom_ax.text(0.1, 0.15, "12 SVM fits in total (3 outer folds x 4), saved once in fold.npz; "
               "the validation songs are never used by the search.",
               fontsize=9.5, color=TEXT_COLOUR, style="italic")

legend_boxes = [
    Rectangle((0, 0), 1, 1, facecolor=FIT_COLOUR),
    Rectangle((0, 0), 1, 1, facecolor=SCORE_COLOUR),
    Rectangle((0, 0), 1, 1, facecolor=HELD_COLOUR),
]
fig.legend(legend_boxes, ["SVM learns from these songs", "SVM only scores these songs",
                          "kept aside at this level"],
           loc="upper right", ncol=3, frameon=False, fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUTPUT_FILE, dpi=130, bbox_inches="tight")
print(f"Saved {OUTPUT_FILE}")

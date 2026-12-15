# Classification - settings shared by the notebook and the scripts

from pathlib import Path

# --- Folders ---
# Every path is built from the project folder, so the code runs from anywhere
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
DATA_FOLDER = PROJECT_FOLDER / "data"
MODEL_FOLDER = DATA_FOLDER / "final_model"
FIGURE_FOLDER = MODEL_FOLDER / "figures"
SUBMISSION_FILE = DATA_FOLDER / "submission.csv"
EXCLUDED_IDS_FILE = DATA_FOLDER / "excluded_ids.txt"

# --- Random seeds ---
# 39 is the seed of the split, 73 the seed of the models (also of our final RoBERTa)
SPLIT_SEED = 39
# The genre bias is fitted on four parts of the validation songs and scored on the fifth
BIAS_FOLDS = 5
MODEL_SEED = 73

# --- The six genres, in alphabetical order (the order of every probability column) ---
GENRES = ["country", "misc", "pop", "rap", "rb", "rock"]

# --- Pretrained checkpoints from the Hugging Face hub ---
CHECKPOINTS = {
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-v3-base",
    "xlmr": "FacebookAI/xlm-roberta-base",
    "modernbert": "answerdotai/ModernBERT-base",
}

# --- Starting settings: the best run of the 24-hour model selection ---
# (past_models/, reports/selection_2026-12-14_01-04-07/063_repeat_modernbert)
# That ModernBERT run had validation macro F1 0.623 and Kaggle 0.637. The notebook compares RoBERTa and
# ModernBERT with these settings; RoBERTa won and is our final model (validation 0.622, Kaggle 0.6305)
WINNER_SETTINGS = {
    "model": "modernbert",
    "checkpoint": CHECKPOINTS["modernbert"],
    "cleaning": {
        "section_roles": True,
        "remove_section_headers": False,
        "remove_repeated_lines": False,
        "remove_sung_brackets": False,
        "remove_unknown_markers": True,
        "shorten_elongations": False,
        "remove_snippet_notice": True,
        "lowercase": False,
    },
    "seed": MODEL_SEED,
    "objective": "weighted",     # cross-entropy with bigger weights for the small genres
    "optimizer": "adamw",
    "lr": 1.35e-05,
    "weight_decay": 0.01,        # the pytorch default of adamw, used in the 24-hour run
    "lr_schedule": "linear",     # warm-up, then the learning rate falls in a straight line to zero
    "epochs": 2,
    "dropout": 0.2,
    "token_pool": "cls",         # the first token of each passage represents the passage
    "reading": "overlap",        # overlapping windows of 256 tokens
    "length": 256,
    "pieces": 4,
    "batch": 4,
}

# --- Optuna search space (preprocessing + model) ---
# Only natural-text options: transformers were pretrained on real sentences,
# so stopword removal, stemming and punctuation stripping are not offered.
CLEANING_OPTIONS = [
    "section_roles",            # [Verse 1: Drake] -> [verse]
    "remove_section_headers",   # drop the [verse] / [chorus] markers completely
    "remove_repeated_lines",    # keep each repeated chorus line only once
    "remove_sung_brackets",     # drop backing vocals written in brackets
    "remove_unknown_markers",   # drop [?] and [inaudible]
    "shorten_elongations",      # "ooooooh" -> "ooh"
    "remove_snippet_notice",    # drop the "Lyrics from Snippet" website note
    "lowercase",
]
LEARNING_RATE_RANGE = [8e-6, 4e-5]
DROPOUT_CHOICES = [0.1, 0.2]
TOKEN_POOL_CHOICES = ["cls", "mean"]
READING_CHOICES = ["overlap", "chunks", "head_tail"]
HEAD_TAIL_LENGTHS = [256, 512]
EPOCH_CHOICES = [2, 3]
OBJECTIVE_CHOICES = ["ce", "weighted"]
OPTIMIZER_CHOICES = ["adamw", "rmsprop"]
WEIGHT_DECAY_CHOICES = [0.0, 0.01, 0.1]
LR_SCHEDULE_CHOICES = ["linear", "cosine", "constant"]   # how the learning rate decays after the warm-up

# --- Time budgets of the notebook (hours of GPU time) ---
# 1.5 + 4.5 + 4.5 hours, plus about 0.5 hours of predictions and figures: 11 hours in total
SELECTION_HOURS = 1.5
SEARCH_HOURS = 4.5
FINAL_TRAINING_HOURS = 4.5

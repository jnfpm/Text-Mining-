# Classification - settings shared by the notebook and the scripts

from pathlib import Path

# --- Folders ---
# Every path is built from the project folder, so the code runs from anywhere
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
DATA_FOLDER = PROJECT_FOLDER / "data"
MODEL_FOLDER = DATA_FOLDER / "final_model"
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
    "modernbert": "answerdotai/ModernBERT-base",
}

# --- Starting settings: pilot preset inspired by the earlier study ---
# (past_models/, reports/selection_2026-12-14_01-04-07/063_repeat_modernbert)
# Earlier ModernBERT reached 0.6235 validation and 0.6368 Kaggle. The new pilot compared RoBERTa and
# ModernBERT with the preset below. The final RoBERTa settings are in final_settings.json.
HISTORICAL_PILOT_SETTINGS = {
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

OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"
ANNOTATIONS = ["drop", "generic_role", "anonymized_header"]

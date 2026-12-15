# Main - train the final model with the tuned settings and write the Kaggle submission
#
# Run from the project folder:
#   python -m classification.main               (train, evaluate on validation, predict test)
#   python -m classification.main --no-training (reuse the model saved in data/final_model)
# The notebook Notebooks/classification_model.ipynb does the same steps with figures.

import argparse

import numpy as np
import torch

from classification.classification_model import (
    apply_bias,
    load_candidate,
    load_json,
    predict_candidate,
    save_candidate,
    save_json,
    train_candidate,
)
from classification.hyperparameter_search import summarize_candidate
from classification.preprocessing_pipeline import drop_non_english
from classification.config import (
    DATA_FOLDER,
    EXCLUDED_IDS_FILE,
    FINAL_TRAINING_HOURS,
    GENRES,
    MODEL_FOLDER,
    SPLIT_SEED,
    SUBMISSION_FILE,
    WINNER_SETTINGS,
)
from tools.datasets import build_submission, load_datasets, load_excluded_ids, load_split


def read_arguments():
    """read the command line options."""
    parser = argparse.ArgumentParser(description="Train the final genre classifier")
    parser.add_argument("--hours", type=float, default=FINAL_TRAINING_HOURS,
                        help="time budget of the training")
    parser.add_argument("--no-training", action="store_true",
                        help="load the saved model instead of training")
    return parser.parse_args()


def load_final_choice():
    """the winner and settings chosen in the notebook, or the 24-hour starting settings if there are none."""
    winner = "modernbert"
    settings = WINNER_SETTINGS
    if (MODEL_FOLDER / "best_settings.json").exists():
        settings = load_json(MODEL_FOLDER / "best_settings.json")
    if (MODEL_FOLDER / "winner.json").exists():
        winner = load_json(MODEL_FOLDER / "winner.json")["winner"]
    print(f"Final model: {winner}")
    return winner, settings


def main():
    """train (or load) the final model, score the validation songs and write the submission."""
    arguments = read_arguments()
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    print(f"Using device: {device}")

    # Step 1: english lyrics only and the grouped 80 / 20 split (the excluded ids leave training only)
    train, test, template = load_datasets(DATA_FOLDER)
    split_file = MODEL_FOLDER / "splits.csv"
    if not split_file.exists():
        # The saved split only has english songs, so the language is detected once
        train = drop_non_english(train)
    songs = load_split(train, split_file, SPLIT_SEED, DATA_FOLDER)
    is_excluded = songs["id"].isin(load_excluded_ids(EXCLUDED_IDS_FILE))
    training_songs = songs[(songs["split"] == "train") & ~is_excluded]
    validation_songs = songs[songs["split"] == "validation"]

    # Step 2: train (or load) the final model
    winner, settings = load_final_choice()
    if arguments.no_training:
        final = load_candidate(winner, MODEL_FOLDER, device)
    else:
        final = train_candidate(winner, settings, training_songs, validation_songs,
                                device, arguments.hours)
        save_candidate(final, MODEL_FOLDER)

    # Step 3: per-genre bias, fitted on four parts of the validation songs and scored on the fifth
    summary = summarize_candidate(final, validation_songs)
    bias = summary["bias"]

    # Step 4: predict the test songs and write the submission
    test_probabilities = predict_candidate(final, test["lyrics"])
    predicted = []
    for genre_number in apply_bias(test_probabilities, bias):
        predicted.append(GENRES[genre_number])
    submission = build_submission(test["id"], predicted, template)
    submission.to_csv(SUBMISSION_FILE, index=False, encoding="utf-8")

    np.save(MODEL_FOLDER / "test_probabilities.npy", test_probabilities)
    save_json({"winner": winner, "validation": summary}, MODEL_FOLDER / "scores.json")
    print(f"Submission saved to {SUBMISSION_FILE}")


if __name__ == "__main__":
    main()

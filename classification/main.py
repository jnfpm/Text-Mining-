# Main - train the final model with the tuned settings and write the Kaggle submission
#
# Run from the project folder:
#   python -m classification.main               (train, evaluate on the holdout, predict test)
#   python -m classification.main --no-training (reuse the model saved in data/final_model)
# The notebook Notebooks/classification_model.ipynb does the same steps with figures.

import argparse

import numpy as np
import torch

from classification.classification_model import (
    apply_bias,
    cross_fit_bias,
    describe_predictions,
    genre_numbers,
    load_candidate,
    load_json,
    predict_candidate,
    save_candidate,
    save_json,
    train_candidate,
)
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
    """the winner and settings chosen in the notebook, or the 24-hour winner if there are none."""
    winner = "modernbert"
    settings = WINNER_SETTINGS
    if (MODEL_FOLDER / "best_settings.json").exists():
        settings = load_json(MODEL_FOLDER / "best_settings.json")
    if (MODEL_FOLDER / "winner.json").exists():
        winner = load_json(MODEL_FOLDER / "winner.json")["winner"]
    print(f"Final model: {winner}")
    return winner, settings


def main():
    """train (or load) the final model, score the holdout and write the submission."""
    arguments = read_arguments()
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    print(f"Using device: {device}")

    # Step 1: data and the grouped split (the excluded ids leave the training songs only)
    train, test, template = load_datasets(DATA_FOLDER)
    songs = load_split(train, MODEL_FOLDER / "splits.csv", SPLIT_SEED, DATA_FOLDER)
    is_excluded = songs["id"].isin(load_excluded_ids(EXCLUDED_IDS_FILE))
    training_songs = songs[(songs["split"] == "train") & ~is_excluded]
    validation_songs = songs[songs["split"] == "validation"]
    holdout_songs = songs[songs["split"] == "holdout"]

    # Step 2: train (or load) the final model
    winner, settings = load_final_choice()
    if arguments.no_training:
        final = load_candidate(winner, MODEL_FOLDER, device)
    else:
        final = train_candidate(winner, settings, training_songs, validation_songs,
                                device, arguments.hours)
        save_candidate(final, MODEL_FOLDER)

    # Step 3: per-genre bias fitted on validation, then one honest score on the holdout
    validation_score, bias = cross_fit_bias(final["valid_probabilities"],
                                            genre_numbers(validation_songs),
                                            validation_songs["fold"].to_numpy())
    holdout_probabilities = predict_candidate(final, holdout_songs["lyrics"])
    report = describe_predictions(genre_numbers(holdout_songs), apply_bias(holdout_probabilities, bias))
    print(f"Validation macro F1 {validation_score:.4f}   holdout macro F1 {report['f1_macro']:.4f}")

    # Step 4: predict the test songs and write the submission
    test_probabilities = predict_candidate(final, test["lyrics"])
    predicted = []
    for genre_number in apply_bias(test_probabilities, bias):
        predicted.append(GENRES[genre_number])
    submission = build_submission(test["id"], predicted, template)
    submission.to_csv(SUBMISSION_FILE, index=False, encoding="utf-8")

    np.save(MODEL_FOLDER / "holdout_probabilities.npy", holdout_probabilities)
    np.save(MODEL_FOLDER / "test_probabilities.npy", test_probabilities)
    save_json({"winner": winner, "validation_f1_macro": validation_score,
               "bias": bias.tolist(), "holdout": report}, MODEL_FOLDER / "scores.json")
    print(f"Submission saved to {SUBMISSION_FILE}")


if __name__ == "__main__":
    main()

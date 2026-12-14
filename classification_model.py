# Classification model - trains a genre classifier on the song lyrics
#
# How to run (from the project folder):
#     python main.py --model roberta                 (Hyperband search, the default)
#     python main.py --model mlp --search tpe
#     python main.py --model stack --search none     (one run, no search)
#     python main.py --model tfidf --search none --sample-size 5000
#
# Without a search: load the songs -> split into training/validation -> clean the lyrics
# -> train -> score on validation -> retrain on every labelled song -> predict the test
# songs and save the submission, the probabilities and a report.
# With a search (hyperband or tpe): see hyperparameter_search.py.

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

from models import get_model
from preprocessing_pipeline import NUMBER_PREFIX, PreprocessingPipeline, select_model_columns
from tools.datasets import (
    build_submission,
    load_datasets,
    split_training_data,
    training_keep_mask,
)

# Files the submission must never overwrite
INPUT_FILES = ["train.csv", "test.csv", "sample_submission.csv"]

# Reviewed non-songs (adverts, articles...) found with experiments/find_mislabels.py
EXCLUDED_IDS_FILE = "excluded_ids.txt"


def load_excluded_ids(data_dir):
    """Reads the ids of the training songs to leave out (the first word of each line).

    Lines that are empty or start with # are skipped. Returns a set of ids.
    """
    excluded_file = Path(data_dir) / EXCLUDED_IDS_FILE
    excluded_ids = set()
    if not excluded_file.exists():
        return excluded_ids
    with open(excluded_file, encoding="utf-8") as text_file:
        for line in text_file:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue
            excluded_ids.add(int(line.split()[0]))
    return excluded_ids


def compute_metrics(y_true, y_pred):
    """Returns accuracy, F1 scores, balanced accuracy and the F1 of each genre in a dictionary.

    f1_macro treats every genre the same (good for small genres like country),
    f1_weighted gives big genres like pop more weight.
    balanced_accuracy is the average of the recall of each genre.
    """
    metrics = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["f1_micro"] = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    genres = np.unique(y_true)
    genre_scores = f1_score(y_true, y_pred, labels=genres, average=None, zero_division=0)
    metrics["f1_per_genre"] = {}
    for genre, genre_score in zip(genres, genre_scores):
        metrics["f1_per_genre"][str(genre)] = float(genre_score)
    return metrics


class TrainingPipeline(Pipeline):
    """A normal sklearn Pipeline that can also drop repeated songs before training.

    Duplicates are only removed from the rows used for training, never from
    the validation or test songs.
    """

    # Same arguments as sklearn's Pipeline (the ones after * must be named),
    # plus remove_duplicates
    def __init__(self, steps, *, remove_duplicates=False, memory=None, verbose=False):
        self.remove_duplicates = remove_duplicates
        super().__init__(steps, memory=memory, verbose=verbose)

    def fit(self, X, y=None, **params):
        if self.remove_duplicates:
            # Clean the lyrics first, so two copies of a song with small
            # differences (like "[Chorus]") are recognised as the same song
            preprocessing = self.named_steps["preprocessing"]
            prepared = preprocessing.fit_transform(X, y)
            prepared["lyrics_processed"] = prepared[preprocessing.output_column]

            keep = training_keep_mask(prepared, y)   # True for the first copy of each song
            X = X[keep]
            y = np.asarray(y)[keep]

        self.training_rows_ = len(X)
        return super().fit(X, y, **params)


class ClassificationModel:
    """Puts the cleaning and a model together, then trains, scores and predicts."""

    def __init__(self, model, preprocessing=None, remove_duplicates=False,
                 validation_size=0.2, random_state=39):
        self.model = model
        if preprocessing is None:
            preprocessing = PreprocessingPipeline()
        self.preprocessing = preprocessing
        self.remove_duplicates = remove_duplicates
        self.validation_size = validation_size
        self.random_state = random_state

    def build_features(self):
        """Returns the step that turns the cleaned table into what the classifier needs.

        RoBERTa and the stack read the table themselves (cleaned lyrics + number columns).
        The other models get one matrix: their word features next to the number columns
        scaled to 0-1 (0-1 because Naive Bayes cannot use negative numbers).
        """
        text_column = self.preprocessing.output_column
        if getattr(self.model, "reads_table", False):
            return FunctionTransformer(select_model_columns, validate=False,
                                       kw_args={"text_column": text_column})
        number_columns = make_column_selector(pattern=f"^{NUMBER_PREFIX}")
        return ColumnTransformer([
            ("text", self.model.build_features(), text_column),
            ("numbers", MinMaxScaler(), number_columns),   # skipped when there are no numbers
        ])

    def build_pipeline(self):
        """Returns the three steps: clean (+ numbers) -> features -> classifier."""
        steps = [
            ("preprocessing", clone(self.preprocessing)),
            ("features", self.build_features()),
            ("classifier", self.model.build_classifier()),
        ]
        return TrainingPipeline(steps, remove_duplicates=self.remove_duplicates)

    def prepare_songs(self, training, validation):
        """Fit cleaning on training songs and return lyric-only tables for skorch."""
        train = self.preprocessing.fit_transform(training[["lyrics"]], training["tag"])
        valid = self.preprocessing.transform(validation[["lyrics"]])
        return select_model_columns(train), select_model_columns(valid)

    def load_data(self, data_dir, sample_size=None):
        """Loads the csv files and splits the labelled songs into training and validation.

        sample_size: use only this many songs (for quick tests), or None for all.
        """
        train, test, template = load_datasets(data_dir)

        if sample_size and sample_size < len(train):
            # stratify keeps the same share of each genre in the smaller sample
            train, _ = train_test_split(train, train_size=sample_size,
                                        stratify=train["tag"],
                                        random_state=self.random_state)
        train = train.reset_index(drop=True)

        # Copies of the same lyrics always stay on the same side of the split
        training, validation = split_training_data(
            train, validation_size=self.validation_size, random_state=self.random_state)

        # Leave the reviewed non-songs out of training. Validation is not touched,
        # otherwise the validation score would look better than it really is.
        excluded_ids = load_excluded_ids(data_dir)
        is_excluded = training["id"].isin(excluded_ids)
        training = training[~is_excluded]
        # The final model is retrained on all labelled songs: leave them out there too
        train = train[~train["id"].isin(excluded_ids)]
        print(f"Left out {is_excluded.sum()} reviewed non-songs from training ({EXCLUDED_IDS_FILE})")
        print(f"Training: {len(training):,}; validation: {len(validation):,}; test: {len(test):,}")
        return train, training, validation, test, template

    def run(self, data_dir="data", output_path="data/predictions.csv",
            sample_size=None, report_dir="reports/runs", save_model_path=None):
        """Trains, scores on validation, retrains on all songs and saves the submission.

        save_model_path: also save the fitted pipeline trained on the training songs
        (it never saw the validation songs, so its validation mistakes can be explained).
        """
        # --- Step 1: Load and split the data ---
        train, training, validation, test, template = self.load_data(data_dir, sample_size)
        X_train = training.drop(columns="tag")
        y_train = training["tag"]
        X_valid = validation.drop(columns="tag")
        y_valid = validation["tag"]

        # --- Step 2: Train ---
        pipeline = self.build_pipeline()
        pipeline.fit(X_train, y_train)
        if save_model_path is not None:
            save_fitted_pipeline(pipeline, save_model_path)

        # --- Step 3: Score on the validation songs ---
        prediction = pipeline.predict(X_valid)
        metrics = compute_metrics(y_valid, prediction)
        print(json.dumps(metrics, indent=2))

        # --- Step 4: Retrain on every labelled song and predict the test set ---
        final_model = clone(pipeline)
        final_model.fit(train.drop(columns="tag"), train["tag"])
        submission = save_submission(final_model, test, template, output_path, data_dir)

        # --- Step 5: Save a report of the run ---
        report = {
            "model": type(self.model).__name__,
            "model_parameters": vars(self.model),
            "metrics": metrics,
            "classification_report": classification_report(
                y_valid, prediction, output_dict=True, zero_division=0),
            "seed": self.random_state,
            "preprocessing": pipeline.named_steps["preprocessing"].get_params(),
            "features": pipeline.named_steps["features"].get_params(),
            "classifier": pipeline.named_steps["classifier"].get_params(),
            "remove_duplicates": pipeline.remove_duplicates,
            "fitted_training_rows": pipeline.training_rows_,
            "validation_rows": len(validation),
            "final_training_rows": final_model.training_rows_,
        }
        file_name = Path(output_path).stem
        write_report(report, report_dir, file_name)

        # Probabilities per genre (validation + test), for comparing or combining models later
        if hasattr(pipeline, "predict_proba"):
            np.savez_compressed(Path(report_dir) / f"{file_name}.npz",
                                classes=pipeline.classes_,
                                validation_ids=validation["id"].to_numpy(),
                                validation_probabilities=pipeline.predict_proba(X_valid),
                                test_ids=test["id"].to_numpy(),
                                test_probabilities=final_model.predict_proba(test))

        return {"model": final_model, "validation_model": pipeline,
                "metrics": metrics, "submission": submission, "report": report}


def save_submission(model, test, template, output_path, data_dir):
    """Predicts the test songs and writes the submission csv."""
    output_path = Path(output_path)

    # Never overwrite one of the original data files by mistake
    for file_name in INPUT_FILES:
        input_path = Path(data_dir) / file_name
        if output_path.resolve() == input_path.resolve():
            raise ValueError("Output must not overwrite an input dataset.")

    submission = build_submission(test["id"], model.predict(test), template)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(f"Saved {len(submission):,} predictions to {output_path}")
    return submission


def save_fitted_pipeline(pipeline, model_path):
    """Saves the whole fitted pipeline (cleaning + model) in one file, loaded with joblib.load."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Saved the fitted pipeline to {model_path}")


def write_report(report, report_dir, file_name):
    """Saves the report dictionary as <report_dir>/<file_name>.json."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{file_name}.json"
    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, default=str)


def read_arguments(argv, model_names, search_settings, run_settings, default_model):
    """Reads the command line options (python classification_model.py --help lists them)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=model_names, default=default_model)
    parser.add_argument("--search", choices=["hyperband", "tpe", "none"],
                        default=search_settings["method"],
                        help="hyperband (default), tpe, or none for one run with config settings.")
    parser.add_argument("--trials", type=int, default=search_settings["trials"])
    parser.add_argument("--timeout-hours", type=float, default=search_settings["timeout_hours"])
    parser.add_argument("--data-dir", default=run_settings["data_dir"])
    parser.add_argument("--output")
    parser.add_argument("--sample-size", type=int, default=run_settings["sample_size"])
    parser.add_argument("--remove-duplicates", action=argparse.BooleanOptionalAction,
                        default=run_settings["remove_duplicates"])
    return parser.parse_args(argv)


def main(argv=None):
    from config import MODEL, MODEL_PARAMETERS, PREPROCESSING, RUN, SEARCH, SEARCH_SPACES

    args = read_arguments(argv, list(MODEL_PARAMETERS), SEARCH, RUN, MODEL)

    model = get_model(args.model, **MODEL_PARAMETERS[args.model])
    experiment = ClassificationModel(
        model=model,
        preprocessing=PreprocessingPipeline(**PREPROCESSING),
        remove_duplicates=args.remove_duplicates,
        validation_size=RUN["validation_size"],
        random_state=RUN["random_state"],
    )

    # The stack uses the winners of experiments/stack_experiments.py, so it is not searched again
    search = args.search
    if search != "none" and args.model not in SEARCH_SPACES:
        print(f"No search space for '{args.model}' in config.py: running it once instead.")
        search = "none"

    if search == "none":
        output = args.output
        if output is None:
            output = f"data/submissions/submission_{args.model}.csv"
        # RoBERTa takes hours to train, so its fitted pipeline is kept for explaining it later
        save_model_path = None
        if args.model == "roberta":
            save_model_path = Path("saved_models") / f"{Path(output).stem}_validation.joblib"
        experiment.run(args.data_dir, output, args.sample_size, RUN["report_dir"], save_model_path)
    else:
        from hyperparameter_search import run_search
        run_search(experiment, args.model, search, SEARCH_SPACES[args.model], args.data_dir,
                   args.trials, args.timeout_hours, args.sample_size)


if __name__ == "__main__":
    main()

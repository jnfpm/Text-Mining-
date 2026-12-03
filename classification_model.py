# Classification model - trains a genre classifier on the song lyrics
#
# How to run (from the project folder):
#     python classification_model.py --model tfidf
#     python classification_model.py --model complement_nb --grid-search
#
# Steps: load the songs -> split into training/validation -> clean the lyrics
# -> train the model -> score it on validation -> retrain on every labelled
# song -> predict the test songs and save the submission + a report.

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    StratifiedGroupKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from models import get_model
from preprocessing_pipeline import PreprocessingPipeline, select_processed_text
from tools.datasets import (
    build_submission,
    duplicate_keys,
    load_datasets,
    split_training_data,
    training_keep_mask,
)

# Files the submission must never overwrite
INPUT_FILES = ["train.csv", "test.csv", "sample_submission.csv"]


def compute_metrics(y_true, y_pred):
    """Returns accuracy and two kinds of F1 score in a dictionary.

    f1_macro treats every genre the same (good for small genres like country),
    f1_weighted gives big genres like pop more weight.
    """
    metrics = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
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
                 validation_size=0.2, cv_folds=3, random_state=39,
                 n_jobs=1, parameter_grid=None):
        self.model = model
        if preprocessing is None:
            preprocessing = PreprocessingPipeline()
        self.preprocessing = preprocessing
        self.remove_duplicates = remove_duplicates
        self.validation_size = validation_size
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.parameter_grid = parameter_grid

    def build_pipeline(self):
        """Returns the four steps: clean -> take the text -> features -> classifier."""
        take_text = FunctionTransformer(
            select_processed_text,
            kw_args={"column": self.preprocessing.output_column},
            validate=False,
        )
        steps = [
            ("preprocessing", clone(self.preprocessing)),
            ("text", take_text),
            ("features", self.model.build_features()),
            ("classifier", self.model.build_classifier()),
        ]
        return TrainingPipeline(steps, remove_duplicates=self.remove_duplicates)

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
        print(f"Training: {len(training):,}; validation: {len(validation):,}; test: {len(test):,}")
        return train, training, validation, test, template

    def run_grid_search(self, pipeline, X_train, y_train, training):
        """Tries every combination of settings with cross-validation.

        Returns the best pipeline, its settings and the search object.
        """
        parameters = self.model.parameter_grid()
        if self.parameter_grid is not None:
            parameters.update(self.parameter_grid)
        print(f"Grid: {len(ParameterGrid(parameters))} combinations x {self.cv_folds} folds")

        # Grouped folds: copies of the same song never end up in two folds
        folds = StratifiedGroupKFold(n_splits=self.cv_folds, shuffle=True,
                                     random_state=self.random_state)
        search = GridSearchCV(pipeline, parameters, scoring="f1_macro", refit=True,
                              n_jobs=self.n_jobs, error_score="raise", cv=folds)
        search.fit(X_train, y_train, groups=duplicate_keys(training))
        return search.best_estimator_, search.best_params_, search

    def run(self, data_dir="data", output_path="data/predictions.csv",
            grid_search=False, sample_size=None, report_dir="reports/runs"):
        """Trains, scores on validation, retrains on all songs and saves the submission."""
        # --- Step 1: Load and split the data ---
        train, training, validation, test, template = self.load_data(data_dir, sample_size)
        X_train = training.drop(columns="tag")
        y_train = training["tag"]
        X_valid = validation.drop(columns="tag")
        y_valid = validation["tag"]

        # --- Step 2: Train (with or without a grid search) ---
        pipeline = self.build_pipeline()
        best_parameters = {}
        search = None
        if grid_search:
            pipeline, best_parameters, search = self.run_grid_search(
                pipeline, X_train, y_train, training)
        else:
            pipeline.fit(X_train, y_train)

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
            "best_parameters": best_parameters,
            "preprocessing": pipeline.named_steps["preprocessing"].get_params(),
            "remove_duplicates": pipeline.remove_duplicates,
            "fitted_training_rows": pipeline.training_rows_,
            "validation_rows": len(validation),
            "final_training_rows": final_model.training_rows_,
        }
        file_name = Path(output_path).stem
        write_report(report, report_dir, file_name)
        if search is not None:
            grid_results = pd.DataFrame(search.cv_results_)
            grid_results.to_csv(Path(report_dir) / f"{file_name}_grid.csv", index=False)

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


def write_report(report, report_dir, file_name):
    """Saves the report dictionary as <report_dir>/<file_name>.json."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{file_name}.json"
    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, default=str)


def run_halving_search(experiment, data_dir, output_path, search_space,
                       n_candidates, factor, scoring, report_dir, sample_size=None):
    """Successive-halving search over cleaning + neural network settings.

    Round 1 trains many candidates on few songs, then only the best third
    go to the next round with 3x more songs, and so on. Every round uses the
    same train/validation split, then the winner is retrained on all songs.
    """
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401 (switches the class on)
    from sklearn.model_selection import HalvingRandomSearchCV

    started = time.time()
    train, training, validation, test, template = experiment.load_data(data_dir, sample_size)

    # Names of every setting that is being searched (to save them in the log)
    searched_names = set()
    for space in search_space:
        for name in space:
            searched_names.add(name)

    file_name = Path(output_path).stem
    log_path = Path(report_dir) / f"{file_name}_candidates.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    # The halving search can only rank by one metric, so we give it our own
    # scoring function: it computes all three metrics, saves them to the log
    # file and returns the one used for ranking.
    def scorer(estimator, X, y):
        metrics = compute_metrics(y, estimator.predict(X))
        parameters = {}
        for name, value in estimator.get_params().items():
            if name in searched_names:
                parameters[name] = value
        record = {
            "elapsed_hours": round((time.time() - started) / 3600, 3),
            "fitted_rows": estimator.training_rows_,
            "metrics": metrics,
            "parameters": parameters,
        }
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record, default=str) + "\n")
        print(f"[search] rows {estimator.training_rows_} | accuracy {metrics['accuracy']:.4f} | "
              f"f1_macro {metrics['f1_macro']:.4f} | f1_weighted {metrics['f1_weighted']:.4f}",
              flush=True)
        return metrics[scoring]

    # One fixed train/validation split instead of k folds (each fit takes long)
    one_split = [(training.index.to_numpy(), validation.index.to_numpy())]
    search = HalvingRandomSearchCV(
        experiment.build_pipeline(), search_space, n_candidates=n_candidates,
        factor=factor, resource="n_samples", min_resources="exhaust",
        cv=one_split, scoring=scorer, refit=True, error_score=np.nan,
        return_train_score=False,    # True would score every candidate twice
        random_state=experiment.random_state, verbose=2,
    )
    search.fit(train.drop(columns="tag"), train["tag"].to_numpy())

    # Save the submission, every candidate's results and a short report
    save_submission(search.best_estimator_, test, template, output_path, data_dir)
    all_candidates = pd.DataFrame(search.cv_results_)
    all_candidates.to_csv(Path(report_dir) / f"{file_name}_halving.csv", index=False)

    candidates_per_round = []
    for number in search.n_candidates_:
        candidates_per_round.append(int(number))
    songs_per_round = []
    for number in search.n_resources_:
        songs_per_round.append(int(number))

    report = {
        "scoring": scoring,
        "best_score": search.best_score_,
        "best_parameters": search.best_params_,
        "n_candidates_per_round": candidates_per_round,
        "n_resources_per_round": songs_per_round,
        "final_training_rows": search.best_estimator_.training_rows_,
        "final_history": search.best_estimator_.named_steps["classifier"].history_,
        "elapsed_hours": round((time.time() - started) / 3600, 3),
    }
    write_report(report, report_dir, file_name)
    print(json.dumps(report, indent=2, default=str))
    return {"search": search, "report": report}


def read_arguments(argv, model_names, run_settings, default_model):
    """Reads the command line options (python classification_model.py --help lists them)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=model_names, default=default_model)
    parser.add_argument("--data-dir", default=run_settings["data_dir"])
    parser.add_argument("--output")
    parser.add_argument("--sample-size", type=int, default=run_settings["sample_size"])
    parser.add_argument("--grid-search", action="store_true",
                        default=run_settings["grid_search"])
    parser.add_argument("--halving-search", action="store_true",
                        help="Neural model only: search settings from config.NEURAL_SEARCH_SPACE.")
    parser.add_argument("--remove-duplicates", action=argparse.BooleanOptionalAction,
                        default=run_settings["remove_duplicates"])
    args = parser.parse_args(argv)
    if args.halving_search and args.model != "neural_network":
        parser.error("--halving-search needs --model neural_network.")
    return args


def main(argv=None):
    from config import (MODEL, MODEL_PARAMETERS, NEURAL_SEARCH, NEURAL_SEARCH_SPACE,
                        PREPROCESSING, RUN, SEARCH_GRID)

    args = read_arguments(argv, list(MODEL_PARAMETERS), RUN, MODEL)

    model = get_model(args.model, **MODEL_PARAMETERS[args.model])
    experiment = ClassificationModel(
        model=model,
        preprocessing=PreprocessingPipeline(**PREPROCESSING),
        remove_duplicates=args.remove_duplicates,
        validation_size=RUN["validation_size"],
        cv_folds=RUN["cv_folds"],
        random_state=RUN["random_state"],
        n_jobs=RUN["n_jobs"],
        parameter_grid=SEARCH_GRID,
    )

    if args.halving_search:
        output = args.output
        if output is None:
            output = NEURAL_SEARCH["output_path"]
        run_halving_search(
            experiment, args.data_dir, output,
            NEURAL_SEARCH_SPACE, NEURAL_SEARCH["n_candidates"], NEURAL_SEARCH["factor"],
            NEURAL_SEARCH["scoring"], RUN["report_dir"], args.sample_size,
        )
    else:
        output = args.output
        if output is None:
            output = RUN["output_path"]
        experiment.run(args.data_dir, output, args.grid_search, args.sample_size,
                       RUN["report_dir"])


if __name__ == "__main__":
    main()

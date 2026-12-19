# Classifier benchmark - which scikit-learn classifier works best on our character TF-IDF?
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER))

from tools.lyric_cleaning import clean_brackets

DATA_FOLDER = PROJECT_FOLDER / "data" / "processed"
OUTPUT_FILE = PROJECT_FOLDER / "data" / "final_classifier" / "classifier_benchmark.csv"
SEED = 42
GENRES = ["country", "misc", "pop", "rap", "rb", "rock"]


def clean_song(text):
    """removes performer names and production credits, as in the final notebook"""
    return clean_brackets(
        text,
        remove_section_headers=False,
        remove_performer_names=True,
        remove_production_credits=True,
        remove_unknown_markers=False,
        remove_bracket_symbols=False,
        remove_sung_brackets=False,
    )


def load_songs(file_name):
    """reads one processed file and returns the cleaned lyrics and the genres"""
    songs = pd.read_csv(DATA_FOLDER / file_name, usecols=["lyrics", "tag"], encoding="utf-8")
    lyrics = songs["lyrics"].fillna("")
    cleaned = []
    for song in lyrics:
        cleaned.append(clean_song(song))
    return cleaned, songs["tag"].to_numpy()


def make_classifiers():
    """the classifiers to compare, each with the settings a student would start from"""
    return {
        "LinearSVC (ours, C=0.1)": LinearSVC(C=0.1, class_weight="balanced", random_state=SEED),
        "LogisticRegression": LogisticRegression(
            C=10, class_weight="balanced", max_iter=300, random_state=SEED
        ),
        "SGDClassifier (hinge)": SGDClassifier(
            class_weight="balanced", random_state=SEED, n_jobs=3
        ),
        "RidgeClassifier": RidgeClassifier(class_weight="balanced", solver="sparse_cg"),
        "ComplementNB": ComplementNB(alpha=0.1),
    }


def main():
    start = time.perf_counter()
    train_texts, train_labels = load_songs("clean_train.csv")
    validation_texts, validation_labels = load_songs("clean_val.csv")
    print(f"Training songs: {len(train_texts):,}, validation songs: {len(validation_texts):,}")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        lowercase=False,
        sublinear_tf=True,
        min_df=5,
        max_df=0.9,
        max_features=1_500_000,
        dtype=np.float32,
    )
    train_matrix = vectorizer.fit_transform(train_texts)
    validation_matrix = vectorizer.transform(validation_texts)
    tfidf_minutes = (time.perf_counter() - start) / 60
    print(f"TF-IDF matrix {train_matrix.shape} built in {tfidf_minutes:.1f} minutes", flush=True)

    rows = []
    for name, classifier in make_classifiers().items():
        fit_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            classifier.fit(train_matrix, train_labels)
        seconds = time.perf_counter() - fit_start
        converged = True
        for warning in caught:
            if issubclass(warning.category, ConvergenceWarning):
                converged = False

        predicted = classifier.predict(validation_matrix)
        genre_f1 = f1_score(validation_labels, predicted, labels=GENRES, average=None)
        row = {
            "classifier": name,
            "macro F1": f1_score(validation_labels, predicted, average="macro"),
            "accuracy": accuracy_score(validation_labels, predicted),
            "fit seconds": round(seconds, 1),
            "converged": converged,
        }
        for genre, score in zip(GENRES, genre_f1):
            row[f"F1 {genre}"] = score
        rows.append(row)
        print(f"{name}: macro F1 {row['macro F1']:.4f} in {seconds:.0f} s", flush=True)

        table = pd.DataFrame(rows).sort_values("macro F1", ascending=False)
        table.round(4).to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(table.round(4).to_string(index=False))
    print(f"Total minutes: {(time.perf_counter() - start) / 60:.1f}")


if __name__ == "__main__":
    main()

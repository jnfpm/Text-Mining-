# Vocabulary size test - does the SVM need all ~870,000 character n-grams?
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER))

from tools.lyric_cleaning import clean_brackets, clean_unbracketed_headers
from tools.text_quality import normalize_lyrics

DATA_FOLDER = PROJECT_FOLDER / "data"
OUTPUT_FILE = PROJECT_FOLDER / "data" / "final_classifier" / "vocabulary_size.csv"
SEED = 42
VOCABULARY_SIZES = [25_000, 100_000, 300_000, 600_000, None]


def clean_song(text):
    """normalizes one song and removes performer names and production credits, as in notebook 4"""
    text = normalize_lyrics(text)
    text = clean_brackets(
        text,
        remove_section_headers=False,
        remove_performer_names=True,
        remove_production_credits=True,
        remove_unknown_markers=False,
        remove_bracket_symbols=False,
        remove_sung_brackets=False,
    )
    return clean_unbracketed_headers(
        text, remove_section_headers=False, remove_production_credits=True
    )


def load_songs(file_name):
    """reads one file from notebook 2 and returns the cleaned lyrics and the genres"""
    songs = pd.read_csv(DATA_FOLDER / file_name, usecols=["lyrics", "tag"], encoding="utf-8")
    cleaned = []
    for song in songs["lyrics"].fillna(""):
        cleaned.append(clean_song(song))
    return cleaned, songs["tag"].to_numpy()


def keep_most_frequent(train_counts, validation_counts, size):
    """keeps the given number of most frequent n-grams, like max_features does"""
    if size is None:
        return train_counts, validation_counts
    totals = np.asarray(train_counts.sum(axis=0)).ravel()
    kept_columns = np.sort(np.argsort(-totals, kind="stable")[:size])
    return train_counts[:, kept_columns], validation_counts[:, kept_columns]


def main():
    start = time.perf_counter()
    train_texts, train_labels = load_songs("clean_train.csv")
    validation_texts, validation_labels = load_songs("clean_val.csv")
    print(f"Training songs: {len(train_texts):,}, validation songs: {len(validation_texts):,}")

    counter = CountVectorizer(
        analyzer="char", ngram_range=(2, 5), lowercase=False, min_df=5, max_df=0.9,
        dtype=np.float32,
    )
    train_counts = counter.fit_transform(train_texts)
    validation_counts = counter.transform(validation_texts)
    total_ngrams = train_counts.shape[1]
    print(f"n-grams passing min_df and max_df: {total_ngrams:,} "
          f"({(time.perf_counter() - start) / 60:.1f} minutes)", flush=True)

    rows = []
    for size in VOCABULARY_SIZES:
        fit_start = time.perf_counter()
        train_part, validation_part = keep_most_frequent(train_counts, validation_counts, size)
        weighting = TfidfTransformer(sublinear_tf=True)
        train_matrix = weighting.fit_transform(train_part)
        validation_matrix = weighting.transform(validation_part)

        svm = LinearSVC(C=0.1, class_weight="balanced", random_state=SEED)
        svm.fit(train_matrix, train_labels)
        predicted = svm.predict(validation_matrix)

        kept = train_matrix.shape[1]
        row = {
            "max_features": "unlimited" if size is None else size,
            "n-grams kept": kept,
            "share of all n-grams": kept / total_ngrams,
            "average n-grams per song": train_matrix.nnz / train_matrix.shape[0],
            "macro F1": f1_score(validation_labels, predicted, average="macro"),
            "accuracy": accuracy_score(validation_labels, predicted),
            "seconds": round(time.perf_counter() - fit_start, 1),
        }
        rows.append(row)
        print(f"{kept:>9,} n-grams: macro F1 {row['macro F1']:.4f} in {row['seconds']:.0f} s",
              flush=True)

        table = pd.DataFrame(rows)
        table.round(4).to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(table.round(4).to_string(index=False))
    print(f"Total minutes: {(time.perf_counter() - start) / 60:.1f}")


if __name__ == "__main__":
    main()
